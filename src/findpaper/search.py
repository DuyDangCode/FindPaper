"""Two-stage hybrid search pipeline (Name/Title -> BM25 + FAISS + RRF + Cross-Encoder)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from findpaper.config import AppConfig
from findpaper.db import _FTS_TOKEN_RE, Database, DocumentRecord, DocumentSectionRecord
from findpaper.extractor import extract_pdf
from findpaper.fuzzy import expand_vocab_terms, fold_text
from findpaper.llm_reranker import LLMReranker
from findpaper.models import EmbeddingModel, ModelManager, RerankerModel
from findpaper.vector_store import FaissVectorStore

MatchSource = Literal["name", "semantic"]

DEFAULT_MAX_RERANK_PASSAGE_CHARS = 1600

_SIMILAR_SECTION_WEIGHTS: dict[str, float] = {
    "abstract": 1.5,
    "llm_enrichment": 1.3,
    "fallback_head": 1.2,
    "title_meta": 1.0,
    "conclusion": 1.0,
    "fallback_tail": 0.8,
}


@dataclass(frozen=True, slots=True)
class SearchHit:
    document: DocumentRecord
    score: float
    match_source: MatchSource
    matched_section_type: str | None = None


@dataclass(frozen=True, slots=True)
class SearchResponse:
    query: str
    name_matches: tuple[SearchHit, ...]
    semantic_matches: tuple[SearchHit, ...]
    filtered_out_count: int = 0
    threshold: float | None = None
    elapsed_ms: float = 0.0
    llm_reranked: bool = False
    llm_fallback_reason: str | None = None

    @property
    def is_empty(self) -> bool:
        return not self.name_matches and not self.semantic_matches


@dataclass(frozen=True, slots=True)
class SimilarResponse:
    source_label: str
    source_doc_id: int | None
    matches: tuple[SearchHit, ...]
    elapsed_ms: float = 0.0

    @property
    def is_empty(self) -> bool:
        return not self.matches


def _combine_weighted_vectors(
    vectors: Sequence[np.ndarray],
    weights: Sequence[float],
) -> np.ndarray:
    """Compute the L2-normalized weighted sum of float32 embedding vectors."""
    combined = np.zeros_like(np.asarray(vectors[0], dtype=np.float32))
    for vec, weight in zip(vectors, weights, strict=True):
        combined += np.asarray(vec, dtype=np.float32) * float(weight)
    norm = float(np.linalg.norm(combined))
    if norm > 1e-12:
        combined = combined / norm
    return np.ascontiguousarray(combined, dtype=np.float32)


def rrf_fuse(
    bm25_doc_ids: Sequence[int],
    dense_doc_ids: Sequence[int],
    *,
    k: int = 60,
    top_k: int = 30,
) -> list[tuple[int, float]]:
    """Fuse ranked document ID lists via Reciprocal Rank Fusion (1-indexed ranks)."""
    if top_k <= 0:
        return []
    scores: dict[int, float] = {}
    for rank, doc_id in enumerate(bm25_doc_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    for rank, doc_id in enumerate(dense_doc_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:top_k]


def _truncate_clean(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    sliced = text[:max_chars]
    last_space = sliced.rfind(" ")
    if last_space > max_chars // 2:
        return sliced[:last_space].rstrip()
    return sliced.rstrip()


def build_rerank_passage(
    doc: DocumentRecord,
    sections: Sequence[DocumentSectionRecord],
    *,
    max_chars: int = DEFAULT_MAX_RERANK_PASSAGE_CHARS,
) -> str:
    """Build a compact high-signal text snippet for Cross-Encoder reranking."""
    by_type: dict[str, str] = {}
    for sec in sections:
        if sec.content.strip():
            by_type[sec.section_type] = sec.content.strip()

    parts: list[str] = []
    title = doc.title.strip() if doc.title else ""
    if title:
        parts.append(f"Title: {title}")
    elif doc.file_name:
        parts.append(f"File: {doc.file_name}")

    abstract = by_type.get("abstract") or (doc.abstract.strip() if doc.abstract else "")
    if abstract:
        parts.append(f"Abstract: {abstract}")
    elif "fallback_head" in by_type:
        parts.append(by_type["fallback_head"])

    conclusion = by_type.get("conclusion") or (doc.conclusion.strip() if doc.conclusion else "")
    if conclusion:
        parts.append(f"Conclusion: {conclusion}")
    elif "fallback_tail" in by_type:
        parts.append(by_type["fallback_tail"])

    if "llm_enrichment" in by_type:
        parts.append(by_type["llm_enrichment"])

    combined = "\n".join(parts).strip()
    if not combined:
        combined = doc.file_name
    return _truncate_clean(combined, max_chars)


class HybridSearcher:
    """Runs two-stage retrieval: fast name/title match followed by hybrid semantic + rerank."""

    def __init__(
        self,
        db: Database,
        config: AppConfig,
        *,
        vector_store: FaissVectorStore | None = None,
        embedder: EmbeddingModel | None = None,
        reranker: RerankerModel | None = None,
        model_manager: ModelManager | None = None,
        llm_reranker: LLMReranker | None = None,
    ) -> None:
        self.db = db
        self.config = config
        self._vector_store = vector_store
        self._embedder = embedder
        self._reranker = reranker
        self._model_manager = model_manager
        self._llm_reranker = llm_reranker

    def _get_vector_store(self) -> FaissVectorStore:
        if self._vector_store is None:
            self._vector_store = FaissVectorStore.load_or_create(self.config.paths.faiss_path)
        return self._vector_store

    def _get_embedder(self) -> EmbeddingModel:
        if self._embedder is None:
            if self._model_manager is None:
                self._model_manager = ModelManager(self.config)
            self._embedder = self._model_manager.get_embedder()
        return self._embedder

    def _get_reranker(self) -> RerankerModel:
        if self._reranker is None:
            if self._model_manager is None:
                self._model_manager = ModelManager(self.config)
            self._reranker = self._model_manager.get_reranker()
        return self._reranker

    def search(
        self,
        query: str,
        *,
        folder_id: int | None = None,
        top_k: int = 10,
        use_threshold: bool = True,
        name_only: bool = False,
        use_llm_rerank: bool = True,
    ) -> SearchResponse:
        start = time.perf_counter()
        cleaned = query.strip()
        threshold = self.config.search.score_threshold if use_threshold else None
        if not cleaned or top_k <= 0:
            return SearchResponse(
                query=cleaned,
                name_matches=(),
                semantic_matches=(),
                filtered_out_count=0,
                threshold=threshold,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )

        search_cfg = self.config.search

        # Stage 1: Fast file_name / title match (< 10ms)
        if name_only:
            raw_name_matches = self.db.search_documents_by_name(
                cleaned,
                folder_id=folder_id,
                limit=top_k,
                fuzzy=search_cfg.fuzzy_enabled,
                fuzzy_max_edits=search_cfg.fuzzy_max_edits,
                fuzzy_min_score=search_cfg.fuzzy_min_score,
            )
            name_matches = tuple(
                SearchHit(document=m.document, score=m.score, match_source="name")
                for m in raw_name_matches
            )
            return SearchResponse(
                query=cleaned,
                name_matches=name_matches,
                semantic_matches=(),
                filtered_out_count=0,
                threshold=threshold,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )

        raw_name_matches = self.db.search_documents_by_name(
            cleaned,
            folder_id=folder_id,
            limit=top_k,
            fuzzy=False,
        )
        name_matches = tuple(
            SearchHit(document=m.document, score=m.score, match_source="name")
            for m in raw_name_matches
        )

        retrieval_k = search_cfg.retrieval_top_k
        best_section_by_doc: dict[int, str] = {}

        # Stage 2a: BM25 via SQLite FTS5 (+ Fuzzy placed below BM25 before RRF)
        bm25_hits = self.db.search_sections_bm25(
            cleaned,
            folder_id=folder_id,
            limit=retrieval_k * 2,
        )
        bm25_best: dict[int, float] = {}
        for hit in bm25_hits:
            prev = bm25_best.get(hit.document_id)
            if prev is None or hit.score > prev:
                bm25_best[hit.document_id] = hit.score
                best_section_by_doc[hit.document_id] = hit.section_type
        bm25_doc_ids = [
            doc_id
            for doc_id, _ in sorted(bm25_best.items(), key=lambda item: (-item[1], item[0]))
        ][:retrieval_k]

        if search_cfg.fuzzy_enabled:
            fuzzy_doc_ids: list[int] = []
            seen_fuzzy: set[int] = set()
            query_tokens = _FTS_TOKEN_RE.findall(fold_text(cleaned))
            expanded_terms = expand_vocab_terms(
                query_tokens,
                self.db.list_fts_vocab(),
                max_edits=search_cfg.fuzzy_max_edits,
                min_term_length=search_cfg.fuzzy_min_term_length,
            )
            if expanded_terms:
                fuzzy_hits = self.db.search_sections_bm25_terms(
                    expanded_terms,
                    folder_id=folder_id,
                    limit=retrieval_k * 2,
                )
                fuzzy_best: dict[int, float] = {}
                for hit in fuzzy_hits:
                    prev = fuzzy_best.get(hit.document_id)
                    if prev is None or hit.score > prev:
                        fuzzy_best[hit.document_id] = hit.score
                        best_section_by_doc.setdefault(hit.document_id, hit.section_type)
                for doc_id, _ in sorted(fuzzy_best.items(), key=lambda item: (-item[1], item[0])):
                    if doc_id not in seen_fuzzy:
                        seen_fuzzy.add(doc_id)
                        fuzzy_doc_ids.append(doc_id)

            fuzzy_name_hits = self.db.search_documents_by_name(
                cleaned,
                folder_id=folder_id,
                limit=retrieval_k,
                fuzzy=True,
                fuzzy_max_edits=search_cfg.fuzzy_max_edits,
                fuzzy_min_score=search_cfg.fuzzy_min_score,
            )
            for nm in fuzzy_name_hits:
                if nm.document.id not in seen_fuzzy:
                    seen_fuzzy.add(nm.document.id)
                    fuzzy_doc_ids.append(nm.document.id)

            bm25_set = set(bm25_doc_ids)
            lexical_doc_ids = [
                *bm25_doc_ids,
                *(doc_id for doc_id in fuzzy_doc_ids if doc_id not in bm25_set),
            ][:retrieval_k]
        else:
            lexical_doc_ids = bm25_doc_ids

        # Stage 2b: Dense Vector Search via FAISS
        dense_doc_ids: list[int] = []
        vector_store = self._get_vector_store()
        if vector_store.ntotal > 0:
            allowed_ids: set[int] | None = None
            if folder_id is not None:
                allowed_ids = set(self.db.list_section_ids_by_folder(folder_id))
            if allowed_ids is None or allowed_ids:
                query_vec = self._get_embedder().encode_queries([cleaned])[0]
                vec_hits = vector_store.search(
                    query_vec,
                    top_k=retrieval_k * 2,
                    allowed_ids=allowed_ids,
                )
                if vec_hits:
                    sec_map = self.db.get_sections_by_ids([vh.section_id for vh in vec_hits])
                    dense_best: dict[int, float] = {}
                    for vh in vec_hits:
                        sec = sec_map.get(vh.section_id)
                        if sec is None:
                            continue
                        prev = dense_best.get(sec.document_id)
                        if prev is None or vh.score > prev:
                            dense_best[sec.document_id] = vh.score
                            best_section_by_doc.setdefault(sec.document_id, sec.section_type)
                    dense_doc_ids = [
                        doc_id
                        for doc_id, _ in sorted(
                            dense_best.items(), key=lambda item: (-item[1], item[0])
                        )
                    ][:retrieval_k]

        # Stage 2c: RRF Fusion + deduplicate Stage 1 matches
        fused = rrf_fuse(
            lexical_doc_ids,
            dense_doc_ids,
            k=self.config.search.rrf_k,
            top_k=self.config.search.rerank_top_k + len(name_matches),
        )
        name_doc_ids = {hit.document.id for hit in name_matches}
        candidate_ids = [
            doc_id for doc_id, _ in fused if doc_id not in name_doc_ids
        ][: self.config.search.rerank_top_k]

        semantic_matches: list[SearchHit] = []
        filtered_out_count = 0
        llm_reranked = False
        llm_fallback_reason: str | None = None

        if candidate_ids:
            docs_by_id = self.db.get_documents_by_ids(candidate_ids)
            sections_by_doc = self.db.get_sections_by_document_ids(candidate_ids)
            valid_docs: list[DocumentRecord] = []
            passages: list[str] = []
            for doc_id in candidate_ids:
                doc = docs_by_id.get(doc_id)
                if doc is None or doc.index_status != "indexed":
                    continue
                valid_docs.append(doc)
                passages.append(build_rerank_passage(doc, sections_by_doc.get(doc_id, ())))

            if valid_docs:
                rerank_scores = self._get_reranker().score_pairs(cleaned, passages)
                scored_pairs = sorted(
                    zip(valid_docs, rerank_scores, strict=True),
                    key=lambda item: (-item[1], item[0].file_name.lower()),
                )
                if use_llm_rerank and (
                    self._llm_reranker is not None
                    or (self.config.llm.is_enabled and self.config.llm.rerank_enabled)
                ):
                    llm_reranker = self._llm_reranker or LLMReranker(self.config.llm)
                    outcome = llm_reranker.rerank(cleaned, scored_pairs)
                    scored_pairs = list(outcome.scored_docs)
                    llm_reranked = outcome.used_llm
                    llm_fallback_reason = outcome.fallback_reason

                for doc, score in scored_pairs:
                    if threshold is not None and score < threshold:
                        filtered_out_count += 1
                        continue
                    semantic_matches.append(
                        SearchHit(
                            document=doc,
                            score=float(score),
                            match_source="semantic",
                            matched_section_type=best_section_by_doc.get(doc.id),
                        )
                    )

        return SearchResponse(
            query=cleaned,
            name_matches=name_matches,
            semantic_matches=tuple(semantic_matches[:top_k]),
            filtered_out_count=filtered_out_count,
            threshold=threshold,
            elapsed_ms=(time.perf_counter() - start) * 1000.0,
            llm_reranked=llm_reranked,
            llm_fallback_reason=llm_fallback_reason,
        )

    def _search_similar_by_vector(
        self,
        query_vec: np.ndarray,
        *,
        exclude_doc_id: int | None,
        folder_id: int | None,
        top_k: int,
    ) -> tuple[SearchHit, ...]:
        vector_store = self._get_vector_store()
        if vector_store.ntotal == 0 or top_k <= 0:
            return ()

        allowed_ids: set[int] | None = None
        if folder_id is not None:
            allowed_ids = set(self.db.list_section_ids_by_folder(folder_id))
            if not allowed_ids:
                return ()

        fetch_k = min(vector_store.ntotal, max(top_k * 6, 60))
        vec_hits = vector_store.search(query_vec, top_k=fetch_k, allowed_ids=allowed_ids)
        if not vec_hits:
            return ()

        sec_map = self.db.get_sections_by_ids([vh.section_id for vh in vec_hits])
        best_by_doc: dict[int, tuple[float, str]] = {}
        for vh in vec_hits:
            sec = sec_map.get(vh.section_id)
            if sec is None:
                continue
            if exclude_doc_id is not None and sec.document_id == exclude_doc_id:
                continue
            prev = best_by_doc.get(sec.document_id)
            if prev is None or vh.score > prev[0]:
                best_by_doc[sec.document_id] = (float(vh.score), sec.section_type)

        if not best_by_doc:
            return ()

        docs_by_id = self.db.get_documents_by_ids(list(best_by_doc))
        ranked: list[SearchHit] = []
        for doc_id, (score, section_type) in best_by_doc.items():
            doc = docs_by_id.get(doc_id)
            if doc is None or doc.index_status != "indexed":
                continue
            ranked.append(
                SearchHit(
                    document=doc,
                    score=score,
                    match_source="semantic",
                    matched_section_type=section_type,
                )
            )
        ranked.sort(key=lambda hit: (-hit.score, hit.document.file_name.lower()))
        return tuple(ranked[:top_k])

    def find_similar(
        self,
        doc_id: int,
        *,
        folder_id: int | None = None,
        top_k: int = 10,
    ) -> SimilarResponse:
        """Find papers most similar to an indexed document using stored FAISS vectors."""
        start = time.perf_counter()
        doc = self.db.get_document_by_id(doc_id)
        if doc is None:
            raise ValueError(f"Document not found: {doc_id}")

        source_label = doc.title or doc.file_name
        vector_store = self._get_vector_store()
        if vector_store.ntotal == 0 or top_k <= 0:
            return SimilarResponse(
                source_label=source_label,
                source_doc_id=doc_id,
                matches=(),
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )

        sections = self.db.get_document_sections(doc_id)
        vec_map = vector_store.get_vectors([s.id for s in sections])
        vectors: list[np.ndarray] = []
        weights: list[float] = []
        for sec in sections:
            vec = vec_map.get(sec.id)
            if vec is not None:
                vectors.append(vec)
                weights.append(_SIMILAR_SECTION_WEIGHTS.get(sec.section_type, 1.0))

        if not vectors:
            indexable = [
                s for s in sections if s.section_type != "middle_filtered" and s.content.strip()
            ]
            if not indexable:
                return SimilarResponse(
                    source_label=source_label,
                    source_doc_id=doc_id,
                    matches=(),
                    elapsed_ms=(time.perf_counter() - start) * 1000.0,
                )
            encoded = self._get_embedder().encode_passages([s.content for s in indexable])
            vectors = [encoded[i] for i in range(len(indexable))]
            weights = [
                _SIMILAR_SECTION_WEIGHTS.get(s.section_type, 1.0) for s in indexable
            ]

        query_vec = _combine_weighted_vectors(vectors, weights)
        matches = self._search_similar_by_vector(
            query_vec,
            exclude_doc_id=doc_id,
            folder_id=folder_id,
            top_k=top_k,
        )
        return SimilarResponse(
            source_label=source_label,
            source_doc_id=doc_id,
            matches=matches,
            elapsed_ms=(time.perf_counter() - start) * 1000.0,
        )

    def find_similar_to_pdf(
        self,
        pdf_path: Path,
        *,
        folder_id: int | None = None,
        top_k: int = 10,
    ) -> SimilarResponse:
        """Find indexed papers similar to a given PDF file path (indexed or external)."""
        start = time.perf_counter()
        resolved = pdf_path.expanduser().resolve()
        existing = self.db.get_document_by_path(resolved)
        if existing is not None and existing.index_status == "indexed":
            return self.find_similar(existing.id, folder_id=folder_id, top_k=top_k)

        result = extract_pdf(
            resolved,
            max_pages=self.config.indexing.max_pages,
            max_file_size_mb=self.config.indexing.max_file_size_mb,
        )
        if result.status != "ok":
            raise ValueError(
                result.error_message
                or result.skip_reason
                or result.error_reason
                or f"Failed to extract PDF: {resolved}"
            )

        indexable = [
            s for s in result.sections if s.section_type != "middle_filtered" and s.content.strip()
        ]
        if not indexable:
            raise ValueError(f"No extractable text sections in PDF: {resolved}")

        encoded = self._get_embedder().encode_passages([s.content for s in indexable])
        vectors = [encoded[i] for i in range(len(indexable))]
        weights = [_SIMILAR_SECTION_WEIGHTS.get(s.section_type, 1.0) for s in indexable]
        query_vec = _combine_weighted_vectors(vectors, weights)
        matches = self._search_similar_by_vector(
            query_vec,
            exclude_doc_id=None,
            folder_id=folder_id,
            top_k=top_k,
        )
        return SimilarResponse(
            source_label=result.title or resolved.name,
            source_doc_id=None,
            matches=matches,
            elapsed_ms=(time.perf_counter() - start) * 1000.0,
        )
