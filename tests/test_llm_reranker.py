from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np

from findpaper.config import AppConfig, AppPaths, LLMConfig
from findpaper.db import Database, DocumentRecord, DocumentSectionInput
from findpaper.llm_client import OpenAICompatibleLLMClient
from findpaper.llm_reranker import LLMReranker
from findpaper.search import HybridSearcher
from findpaper.vector_store import FaissVectorStore


def _make_doc(doc_id: int, name: str) -> DocumentRecord:
    return DocumentRecord(
        id=doc_id,
        folder_id=1,
        file_path=Path(f"/tmp/{name}"),
        file_name=name,
        mtime=1.0,
        file_size=100,
        content_hash="abc",
        total_pages=5,
        title=f"Title {name}",
        authors="Author",
        year=2025,
        abstract="Some abstract",
        conclusion=None,
        llm_summary=None,
        keywords=None,
        index_status="indexed",
        skip_reason=None,
        enrichment_status="pending",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )


def test_llm_reranker_reorders_and_preserves_tail() -> None:
    d1, d2, d3 = _make_doc(1, "a.pdf"), _make_doc(2, "b.pdf"), _make_doc(3, "c.pdf")
    cfg = LLMConfig(provider="ollama", model="qwen2.5:7b", rerank_top_k=2)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "results": [
                                        {"doc_id": 2, "score": 0.95},
                                        {"doc_id": 1, "score": 0.4},
                                    ]
                                }
                            )
                        }
                    }
                ]
            },
        )

    with OpenAICompatibleLLMClient(cfg, transport=httpx.MockTransport(handler)) as client:
        outcome = LLMReranker(cfg, client=client).rerank(
            "query",
            [(d1, 0.8), (d2, 0.7), (d3, 0.2)],
        )

    assert outcome.used_llm is True
    assert [doc.id for doc, _ in outcome.scored_docs] == [2, 1, 3]


def test_llm_reranker_fallback_on_timeout() -> None:
    d1, d2 = _make_doc(1, "a.pdf"), _make_doc(2, "b.pdf")
    cfg = LLMConfig(provider="ollama", model="qwen2.5:7b", timeout_seconds=0.5)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=request)

    with OpenAICompatibleLLMClient(cfg, transport=httpx.MockTransport(handler)) as client:
        outcome = LLMReranker(cfg, client=client).rerank("query", [(d1, 0.8), (d2, 0.7)])

    assert outcome.used_llm is False
    assert outcome.fallback_reason is not None
    assert [doc.id for doc, _ in outcome.scored_docs] == [1, 2]


class _FakeEmbedder:
    def encode_queries(self, queries: list[str]) -> np.ndarray:
        vec = np.zeros((len(queries), 384), dtype=np.float32)
        vec[:, 0] = 1.0
        return vec


class _FakeReranker:
    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        return [0.6 for _ in passages]


def test_hybrid_searcher_respects_use_llm_rerank_flag(tmp_path: Path) -> None:
    paths = AppPaths(config_dir=tmp_path / "c", data_dir=tmp_path / "d", cache_dir=tmp_path / "k")
    paths.ensure_dirs()
    cfg = AppConfig(paths=paths, llm=LLMConfig(provider="ollama", model="qwen2.5:7b"))
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()

    with Database(paths.db_path) as db:
        folder = db.add_folder(pdf_dir).folder
        ids: list[int] = []
        for name in ("first.pdf", "second.pdf"):
            p = pdf_dir / name
            p.write_bytes(b"%PDF-1.4\n")
            doc = db.insert_document(folder_id=folder.id, file_path=p, mtime=1.0, file_size=10)
            db.save_extraction_result(
                doc.id,
                total_pages=2,
                title=f"Paper {name}",
                authors="A",
                year=2025,
                abstract="transformer retrieval",
                conclusion=None,
                sections=[
                    DocumentSectionInput(
                        section_type="abstract",
                        content="transformer retrieval",
                    )
                ],
            )
            ids.append(doc.id)

        store = FaissVectorStore.load_or_create(paths.faiss_path)
        sec_ids = db.list_section_ids_by_documents(ids)
        vecs = np.zeros((len(sec_ids), 384), dtype=np.float32)
        vecs[:, 0] = 1.0
        store.upsert_sections(sec_ids, vecs)
        store.save()

        def handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "results": [
                                            {"doc_id": ids[1], "score": 0.99},
                                            {"doc_id": ids[0], "score": 0.50},
                                        ]
                                    }
                                )
                            }
                        }
                    ]
                },
            )

        with OpenAICompatibleLLMClient(cfg.llm, transport=httpx.MockTransport(handler)) as client:
            searcher = HybridSearcher(
                db,
                cfg,
                embedder=_FakeEmbedder(),
                reranker=_FakeReranker(),
                llm_reranker=LLMReranker(cfg.llm, client=client),
            )
            resp_llm = searcher.search("transformer", use_llm_rerank=True)
            resp_local = searcher.search("transformer", use_llm_rerank=False)

    assert resp_llm.llm_reranked is True
    assert resp_llm.semantic_matches[0].document.id == ids[1]
    assert resp_local.llm_reranked is False
    assert resp_local.semantic_matches[0].document.file_name == "first.pdf"
