from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np

from findpaper.config import AppConfig, AppPaths, LLMConfig
from findpaper.db import Database, DocumentSectionInput
from findpaper.enricher import enrich_pending_documents
from findpaper.llm_client import OpenAICompatibleLLMClient
from findpaper.vector_store import FaissVectorStore


class _FakeEmbedder:
    def encode_passages(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), 384), dtype=np.float32)
        for i, _ in enumerate(texts):
            vecs[i, i % 384] = 1.0
        return vecs


def _make_config(tmp_path: Path, *, enabled: bool = True) -> AppConfig:
    paths = AppPaths(
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
    )
    paths.ensure_dirs()
    llm = (
        LLMConfig(provider="ollama", model="qwen2.5:7b")
        if enabled
        else LLMConfig(provider="none")
    )
    return AppConfig(paths=paths, llm=llm)


def _seed_doc(db: Database, folder_id: int, pdf_path: Path, body: str) -> int:
    pdf_path.write_bytes(b"%PDF-1.4\n")
    doc = db.insert_document(
        folder_id=folder_id,
        file_path=pdf_path,
        mtime=1.0,
        file_size=10,
        content_hash=f"hash-{pdf_path.name}",
    )
    db.save_extraction_result(
        doc.id,
        total_pages=5,
        title=f"Title {pdf_path.stem}",
        authors="Author A",
        year=2025,
        abstract="Abstract text.",
        conclusion="Conclusion text.",
        sections=[
            DocumentSectionInput(section_type="abstract", content="Abstract text."),
            DocumentSectionInput(section_type="middle_filtered", content=body),
        ],
    )
    return doc.id


def test_enrich_disabled_short_circuits(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, enabled=False)
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    with Database(cfg.paths.db_path) as db:
        folder = db.add_folder(pdf_dir).folder
        _seed_doc(db, folder.id, pdf_dir / "a.pdf", "Body")
        report = enrich_pending_documents(db, cfg)

    assert report.stopped_reason == "llm_disabled"
    assert report.enriched == 0
    assert report.remaining_pending == 1


def test_enrich_resumable_on_rate_limit_and_updates_fts_faiss(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, enabled=True)
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()

    with Database(cfg.paths.db_path) as db:
        folder = db.add_folder(pdf_dir).folder
        id1 = _seed_doc(db, folder.id, pdf_dir / "p1.pdf", "Quantum attention mechanism")
        id2 = _seed_doc(db, folder.id, pdf_dir / "p2.pdf", "Graph neural networks")

        calls = 0

        def handler(_: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 2:
                return httpx.Response(429, json={"error": "rate limit"})
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "summary": f"Summary for call {calls}",
                                        "keywords": ["sparse-attention", "vit"],
                                    }
                                )
                            }
                        }
                    ]
                },
            )

        with OpenAICompatibleLLMClient(cfg.llm, transport=httpx.MockTransport(handler)) as client:
            first_report = enrich_pending_documents(
                db,
                cfg,
                client=client,
                embedder_factory=_FakeEmbedder,
            )
            assert first_report.enriched == 1
            assert first_report.stopped_reason == "rate_limited"
            assert first_report.remaining_pending == 1
            assert first_report.reindexed_vectors > 0

            second_report = enrich_pending_documents(
                db,
                cfg,
                client=client,
                embedder_factory=_FakeEmbedder,
            )
            assert second_report.enriched == 1
            assert second_report.stopped_reason is None
            assert second_report.remaining_pending == 0

        doc1 = db.get_document_by_id(id1)
        doc2 = db.get_document_by_id(id2)
        assert doc1 is not None and doc1.enrichment_status == "done"
        assert doc2 is not None and doc2.enrichment_status == "done"

        bm25_hits = db.search_sections_bm25("sparse-attention")
        assert {h.document_id for h in bm25_hits} == {id1, id2}

    store = FaissVectorStore.load_or_create(cfg.paths.faiss_path)
    assert store.ntotal == 4
