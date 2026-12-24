from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from findpaper.config import AppConfig, AppPaths, SearchConfig
from findpaper.db import Database, DocumentSectionInput
from findpaper.search import HybridSearcher, rrf_fuse
from findpaper.vector_store import FaissVectorStore


class _KeywordEmbedder:
    """Deterministic 4-dim embedder for offline hybrid search tests."""

    dim = 4

    def _encode_one(self, text: str) -> np.ndarray:
        low = text.lower()
        vec = np.array(
            [
                1.0 if any(w in low for w in ("transformer", "attention", "bien ap")) else 0.05,
                1.0 if any(w in low for w in ("diffusion", "image", "anh")) else 0.05,
                1.0 if any(w in low for w in ("database", "sqlite", "index")) else 0.05,
                1.0 if any(w in low for w in ("biology", "protein", "dna")) else 0.05,
            ],
            dtype=np.float32,
        )
        return vec / np.linalg.norm(vec)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)


class _SpyEmbedder(_KeywordEmbedder):
    def __init__(self) -> None:
        self.calls = 0

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        return super().encode_queries(texts)


class _FixedReranker:
    def __init__(self, score_map: dict[str, float]) -> None:
        self.score_map = score_map
        self.calls = 0

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        self.calls += 1
        scores: list[float] = []
        for passage in passages:
            matched = 0.1
            for key, val in self.score_map.items():
                if key in passage:
                    matched = val
                    break
            scores.append(matched)
        return scores


def _build_config(tmp_path: Path, *, threshold: float = 0.35) -> AppConfig:
    return AppConfig(
        search=SearchConfig(score_threshold=threshold, rerank_top_k=30),
        paths=AppPaths(
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            cache_dir=tmp_path / "cache",
        ),
    )


def _add_doc(
    db: Database,
    folder_id: int,
    file_path: Path,
    *,
    title: str,
    abstract: str,
    conclusion: str = "",
) -> int:
    doc = db.insert_document(
        folder_id=folder_id,
        file_path=file_path,
        mtime=1.0,
        file_size=100,
    )
    sections = [
        DocumentSectionInput("title_meta", f"Title: {title}"),
        DocumentSectionInput("abstract", abstract),
    ]
    if conclusion:
        sections.append(DocumentSectionInput("conclusion", conclusion))
    db.save_extraction_result(
        doc.id,
        total_pages=8,
        title=title,
        authors="Test Author",
        year=2025,
        abstract=abstract,
        conclusion=conclusion or None,
        sections=sections,
    )
    return doc.id


def test_rrf_fuse_combines_ranks() -> None:
    fused = rrf_fuse([1, 2, 3], [2, 4, 1], k=60, top_k=3)
    # 2 has ranks (2,1), 1 has ranks (1,3), 4 has rank (2) > 3 rank (3) -> [2, 1, 4]
    assert [doc_id for doc_id, _ in fused] == [2, 1, 4]
    assert fused[0][1] > fused[1][1] > fused[2][1]


def test_hybrid_search_name_dedup_rerank_and_threshold(tmp_path: Path) -> None:
    cfg = _build_config(tmp_path, threshold=0.50)
    f1_dir = tmp_path / "f1"
    f2_dir = tmp_path / "f2"
    f1_dir.mkdir()
    f2_dir.mkdir()

    embedder = _SpyEmbedder()
    reranker = _FixedReranker(
        {
            "Transformer Guide": 0.91,
            "Protein Folding": 0.25,
            "Diffusion Models": 0.62,
        }
    )

    with Database(cfg.paths.db_path) as db:
        f1 = db.add_folder(f1_dir).folder.id
        f2 = db.add_folder(f2_dir).folder.id

        id_exact = _add_doc(
            db,
            f1,
            f1_dir / "attention.pdf",
            title="Attention Mechanism",
            abstract="Transformer attention architecture for NLP.",
        )
        id_sem_high = _add_doc(
            db,
            f1,
            f1_dir / "2305.0001.pdf",
            title="Transformer Guide",
            abstract="Deep transformer attention layers for translation.",
        )
        id_sem_mid = _add_doc(
            db,
            f2,
            f2_dir / "2305.0002.pdf",
            title="Diffusion Models",
            abstract="Image generation with attention diffusion blocks.",
        )
        id_sem_low = _add_doc(
            db,
            f1,
            f1_dir / "2305.0003.pdf",
            title="Protein Folding",
            abstract="Biology protein folding using attention heads.",
        )

        store = FaissVectorStore.load_or_create(cfg.paths.faiss_path, dim=4)
        store.sync_with_db(db, embedder)

        searcher = HybridSearcher(
            db,
            cfg,
            vector_store=store,
            embedder=embedder,
            reranker=reranker,
        )

        # name_only never invokes embedder or reranker
        name_res = searcher.search("attention", name_only=True)
        assert [h.document.id for h in name_res.name_matches] == [id_exact]
        assert name_res.semantic_matches == ()
        assert embedder.calls == 0
        assert reranker.calls == 0

        # Full hybrid search deduplicates id_exact from semantic_matches & filters low score
        res = searcher.search("attention")
        assert [h.document.id for h in res.name_matches] == [id_exact]
        assert [h.document.id for h in res.semantic_matches] == [id_sem_high, id_sem_mid]
        assert res.semantic_matches[0].score == 0.91
        assert res.filtered_out_count == 1  # id_sem_low filtered out (< 0.50)

        # --no-threshold keeps low-scoring candidate
        res_all = searcher.search("attention", use_threshold=False)
        assert [h.document.id for h in res_all.semantic_matches] == [
            id_sem_high,
            id_sem_mid,
            id_sem_low,
        ]
        assert res_all.filtered_out_count == 0

        # Folder filter isolates results to f2 only
        res_f2 = searcher.search("attention", folder_id=f2)
        assert res_f2.name_matches == ()
        assert [h.document.id for h in res_f2.semantic_matches] == [id_sem_mid]


def test_name_match_ranking_tiers(tmp_path: Path) -> None:
    cfg = _build_config(tmp_path)
    papers = tmp_path / "papers"
    papers.mkdir()

    with Database(cfg.paths.db_path) as db:
        fid = db.add_folder(papers).folder.id
        id_tok = _add_doc(
            db,
            fid,
            papers / "misc.pdf",
            title="Survey of Search and Neural Hybrid",
            abstract="Text.",
        )
        id_sub = _add_doc(
            db,
            fid,
            papers / "my_hybrid_search_notes.pdf",
            title="Notes",
            abstract="Text.",
        )
        id_prefix = _add_doc(
            db,
            fid,
            papers / "hybrid_search_2025.pdf",
            title="Paper",
            abstract="Text.",
        )
        id_exact = _add_doc(
            db,
            fid,
            papers / "other.pdf",
            title="Hybrid Search",
            abstract="Text.",
        )

        searcher = HybridSearcher(db, cfg)
        res = searcher.search("hybrid search", name_only=True)
        assert [h.document.id for h in res.name_matches] == [
            id_exact,
            id_prefix,
            id_sub,
            id_tok,
        ]


def test_find_similar_uses_faiss_without_models_and_filters_folder(tmp_path: Path) -> None:
    cfg = _build_config(tmp_path, threshold=0.95)  # High threshold must not hide similar hits
    f1_dir = tmp_path / "f1"
    f2_dir = tmp_path / "f2"
    f1_dir.mkdir()
    f2_dir.mkdir()

    with Database(cfg.paths.db_path) as db:
        f1 = db.add_folder(f1_dir).folder.id
        f2 = db.add_folder(f2_dir).folder.id

        id_src = _add_doc(
            db,
            f1,
            f1_dir / "src_transformer.pdf",
            title="Transformer Architecture",
            abstract="Self-attention layers for sequence modeling.",
        )
        id_peer_f1 = _add_doc(
            db,
            f1,
            f1_dir / "peer_attention.pdf",
            title="Efficient Attention",
            abstract="Sparse transformer attention speedup.",
        )
        id_peer_f2 = _add_doc(
            db,
            f2,
            f2_dir / "cross_lang_bien_ap.pdf",
            title="Mo hinh ngon ngu",
            abstract="Kien truc bien ap transformer da ngon ngu.",
        )
        id_other = _add_doc(
            db,
            f1,
            f1_dir / "protein.pdf",
            title="Protein Folding",
            abstract="Biology and DNA structure analysis.",
        )

        store = FaissVectorStore.load_or_create(cfg.paths.faiss_path, dim=4)
        store.sync_with_db(db, _KeywordEmbedder())

        spy = _SpyEmbedder()
        reranker = _FixedReranker({})
        searcher = HybridSearcher(
            db,
            cfg,
            vector_store=store,
            embedder=spy,
            reranker=reranker,
        )

        resp = searcher.find_similar(id_src, top_k=10)
        assert resp.source_doc_id == id_src
        assert resp.source_label == "Transformer Architecture"
        assert spy.calls == 0
        assert reranker.calls == 0
        hit_ids = [h.document.id for h in resp.matches]
        assert id_src not in hit_ids
        assert set(hit_ids[:2]) == {id_peer_f1, id_peer_f2}
        assert hit_ids[-1] == id_other
        assert resp.matches[0].score > resp.matches[-1].score

        resp_f2 = searcher.find_similar(id_src, folder_id=f2, top_k=10)
        assert [h.document.id for h in resp_f2.matches] == [id_peer_f2]


def test_find_similar_to_pdf_indexed_and_external(tmp_path: Path) -> None:
    import pymupdf

    cfg = _build_config(tmp_path)
    papers = tmp_path / "papers"
    papers.mkdir()
    indexed_pdf = papers / "indexed_db.pdf"
    indexed_pdf.write_bytes(b"%PDF-1.4")

    ext_pdf = tmp_path / "external_query.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 100),
        "External Diffusion Study\nAbstract: Diffusion image synthesis and denoising models.",
    )
    doc.save(ext_pdf)
    doc.close()

    with Database(cfg.paths.db_path) as db:
        fid = db.add_folder(papers).folder.id
        id_db = _add_doc(
            db,
            fid,
            indexed_pdf,
            title="SQLite Indexing",
            abstract="Database indexing with sqlite and FTS5.",
        )
        id_db2 = _add_doc(
            db,
            fid,
            papers / "db_tuning.pdf",
            title="Database Tuning",
            abstract="SQLite index performance optimization.",
        )
        id_diff = _add_doc(
            db,
            fid,
            papers / "diffusion_model.pdf",
            title="Image Diffusion",
            abstract="Diffusion models for image generation.",
        )

        store = FaissVectorStore.load_or_create(cfg.paths.faiss_path, dim=4)
        store.sync_with_db(db, _KeywordEmbedder())

        searcher = HybridSearcher(
            db,
            cfg,
            vector_store=store,
            embedder=_KeywordEmbedder(),
        )

        # Indexed PDF takes the fast path and excludes itself
        res_indexed = searcher.find_similar_to_pdf(indexed_pdf, top_k=5)
        assert res_indexed.source_doc_id == id_db
        assert id_db not in [h.document.id for h in res_indexed.matches]
        assert res_indexed.matches[0].document.id == id_db2

        # External PDF extracts + encodes and ranks diffusion doc first
        res_ext = searcher.find_similar_to_pdf(ext_pdf, top_k=5)
        assert res_ext.source_doc_id is None
        assert res_ext.matches[0].document.id == id_diff


def test_fuzzy_search_expands_typos_below_bm25_and_reranks(tmp_path: Path) -> None:
    cfg = AppConfig(
        search=SearchConfig(
            score_threshold=0.40,
            rerank_top_k=30,
            fuzzy_enabled=True,
            fuzzy_max_edits=1,
            fuzzy_min_score=75,
        ),
        paths=AppPaths(
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            cache_dir=tmp_path / "cache",
        ),
    )
    papers = tmp_path / "papers"
    papers.mkdir()

    embedder = _KeywordEmbedder()
    reranker = _FixedReranker(
        {
            "Transformer Guide": 0.90,
            "Attention Study": 0.72,
            "Noise Paper": 0.15,
        }
    )

    with Database(cfg.paths.db_path) as db:
        fid = db.add_folder(papers).folder.id
        id_transformer = _add_doc(
            db,
            fid,
            papers / "paper_a.pdf",
            title="Transformer Guide",
            abstract="Deep transformer architecture for sequence modeling.",
        )
        id_attention = _add_doc(
            db,
            fid,
            papers / "paper_b.pdf",
            title="Attention Study",
            abstract="Self attention improves machine translation quality.",
        )
        _add_doc(
            db,
            fid,
            papers / "paper_c.pdf",
            title="Noise Paper",
            abstract="Unrelated cooking notes about pasta.",
        )

        store = FaissVectorStore.load_or_create(cfg.paths.faiss_path, dim=4)
        store.sync_with_db(db, embedder)

        searcher = HybridSearcher(
            db,
            cfg,
            vector_store=store,
            embedder=embedder,
            reranker=reranker,
        )

        # Typo in name_only finds the paper with score below exact tier (0.75)
        name_hits = searcher.search("transfromer", name_only=True)
        assert [h.document.id for h in name_hits.name_matches] == [id_transformer]
        assert 0.45 <= name_hits.name_matches[0].score <= 0.70

        # Full pipeline expands typo via fts5vocab and reranks through Cross-Encoder
        res = searcher.search("transfromer attenton")
        assert [h.document.id for h in res.semantic_matches] == [id_transformer, id_attention]
        assert res.semantic_matches[0].score == 0.90
        assert reranker.calls >= 1

        # fuzzy_max_edits=2 catches 2-edit typo that max_edits=1 misses in name_only
        name_2_miss = searcher.search("trnsfrmer", name_only=True)
        assert name_2_miss.name_matches == ()

        cfg_edits2 = cfg.model_copy(
            update={
                "search": cfg.search.model_copy(
                    update={"fuzzy_max_edits": 2, "fuzzy_min_score": 70}
                )
            }
        )
        searcher_edits2 = HybridSearcher(
            db,
            cfg_edits2,
            vector_store=store,
            embedder=embedder,
            reranker=reranker,
        )
        name_2_hit = searcher_edits2.search("trnsfrmer", name_only=True)
        assert [h.document.id for h in name_2_hit.name_matches] == [id_transformer]

        # Disabling fuzzy disables typo fallback in both name_only and BM25 expansion
        cfg_off = cfg.model_copy(
            update={"search": cfg.search.model_copy(update={"fuzzy_enabled": False})}
        )
        searcher_off = HybridSearcher(
            db,
            cfg_off,
            vector_store=store,
            embedder=embedder,
            reranker=reranker,
        )
        assert searcher_off.search("transfromer", name_only=True).name_matches == ()
        # No exact BM25 hit for "transfromer" when fuzzy is disabled
        assert db.search_sections_bm25("transfromer") == []


def test_fuzzy_candidates_are_placed_below_bm25_before_rrf(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = AppConfig(
        search=SearchConfig(score_threshold=0.0, rerank_top_k=10, fuzzy_enabled=True),
        paths=AppPaths(
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            cache_dir=tmp_path / "cache",
        ),
    )
    papers = tmp_path / "papers"
    papers.mkdir()
    captured_lexical: list[int] = []

    import findpaper.search as search_mod

    orig_rrf = search_mod.rrf_fuse

    def _spy_rrf(bm25_ids, dense_ids, **kwargs):
        captured_lexical.clear()
        captured_lexical.extend(bm25_ids)
        return orig_rrf(bm25_ids, dense_ids, **kwargs)

    monkeypatch.setattr(search_mod, "rrf_fuse", _spy_rrf)

    reranker = _FixedReranker({"Exact Paper": 0.80, "Fuzzy Paper": 0.60})
    with Database(cfg.paths.db_path) as db:
        fid = db.add_folder(papers).folder.id
        id_exact = _add_doc(
            db,
            fid,
            papers / "exact.pdf",
            title="Exact Paper",
            abstract="This study evaluates neural networks.",
        )
        id_fuzzy = _add_doc(
            db,
            fid,
            papers / "fuzzy.pdf",
            title="Fuzzy Paper",
            abstract="This study uses transformer encoders.",
        )
        # No FAISS vectors so ordering is purely lexical (BM25 -> Fuzzy)
        store = FaissVectorStore.load_or_create(cfg.paths.faiss_path, dim=4)
        searcher = HybridSearcher(
            db,
            cfg,
            vector_store=store,
            embedder=_KeywordEmbedder(),
            reranker=reranker,
        )
        # "neural" hits id_exact via BM25; "transfromer" hits id_fuzzy via fuzzy expansion
        searcher.search("neural transfromer")
        assert captured_lexical == [id_exact, id_fuzzy]
