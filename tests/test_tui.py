from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from textual.widgets import Input, ListView, Static

from findpaper.config import AppConfig, AppPaths, SearchConfig
from findpaper.db import Database, DocumentSectionInput
from findpaper.opener import OpenPdfError
from findpaper.tui import FindPaperApp, ResultItem
from findpaper.vector_store import FaissVectorStore


class _FakeEmbedder:
    dim = 384

    def _vec(self, text: str) -> np.ndarray:
        low = text.lower()
        v = np.full(self.dim, 0.01, dtype=np.float32)
        if "transformer" in low or "attention" in low:
            v[0] = 1.0
        if "graph" in low:
            v[1] = 1.0
        return v / np.linalg.norm(v)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)


class _FakeReranker:
    def __init__(self, score: float = 0.85) -> None:
        self.score = score
        self.calls = 0

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        self.calls += 1
        return [self.score for _ in passages]


def _setup_workspace(tmp_path: Path) -> tuple[AppConfig, Path, Path]:
    cfg = AppConfig(
        search=SearchConfig(score_threshold=0.50, rerank_top_k=30),
        paths=AppPaths(
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            cache_dir=tmp_path / "cache",
        ),
    )
    f1_dir = tmp_path / "folder1"
    f2_dir = tmp_path / "folder2"
    f1_dir.mkdir()
    f2_dir.mkdir()
    p1 = f1_dir / "attention_paper.pdf"
    p2 = f1_dir / "2401.0001.pdf"
    p3 = f2_dir / "graph_theory.pdf"
    for p in (p1, p2, p3):
        p.write_bytes(b"%PDF-1.4")

    embedder = _FakeEmbedder()
    with Database(cfg.paths.db_path) as db:
        f1 = db.add_folder(f1_dir).folder.id
        f2 = db.add_folder(f2_dir).folder.id

        d1 = db.insert_document(folder_id=f1, file_path=p1, mtime=1.0, file_size=10)
        db.save_extraction_result(
            d1.id,
            total_pages=10,
            title="Attention [1] Mechanism",
            authors="Author A",
            year=2024,
            abstract="Transformer attention [2, 3] for NLP.",
            conclusion="Strong results.",
            sections=[
                DocumentSectionInput("title_meta", "Title: Attention [1] Mechanism"),
                DocumentSectionInput("abstract", "Transformer attention [2, 3] for NLP."),
            ],
        )

        d2 = db.insert_document(folder_id=f1, file_path=p2, mtime=1.0, file_size=10)
        db.save_extraction_result(
            d2.id,
            total_pages=8,
            title="Neural Architecture",
            authors="Author B",
            year=2025,
            abstract="Deep transformer layers for sequence modeling.",
            conclusion=None,
            sections=[
                DocumentSectionInput("title_meta", "Title: Neural Architecture"),
                DocumentSectionInput("abstract", "Deep transformer layers for sequence modeling."),
            ],
        )

        d3 = db.insert_document(folder_id=f2, file_path=p3, mtime=1.0, file_size=10)
        db.save_extraction_result(
            d3.id,
            total_pages=12,
            title="Graph Neural Networks",
            authors="Author C",
            year=2025,
            abstract="Spectral graph clustering.",
            conclusion=None,
            sections=[
                DocumentSectionInput("title_meta", "Title: Graph Neural Networks"),
                DocumentSectionInput("abstract", "Spectral graph clustering."),
            ],
        )

        store = FaissVectorStore.load_or_create(cfg.paths.faiss_path, dim=384)
        store.sync_with_db(db, embedder)

    return cfg, p1, p3


def test_tui_browse_live_filter_semantic_open_and_quit(tmp_path: Path) -> None:
    cfg, p1, _ = _setup_workspace(tmp_path)
    embedder = _FakeEmbedder()
    reranker = _FakeReranker(score=0.88)
    opened: list[Path] = []

    app = FindPaperApp(
        cfg,
        embedder=embedder,
        reranker=reranker,
        opener=opened.append,
        enable_background_sync=False,
        preload_models=False,
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await pilot.pause()
            list_view = app.query_one("#results-list", ListView)
            assert len(list_view.children) == 3

            # Live name filter does not invoke reranker
            search_input = app.query_one("#search-input", Input)
            search_input.value = "attention"
            await pilot.pause()
            assert len(list_view.children) == 1
            assert reranker.calls == 0

            # Enter triggers semantic search (returns Group 1 + Group 2)
            await pilot.press("enter")
            await pilot.pause(0.1)
            assert reranker.calls >= 1
            assert len(list_view.children) >= 2

            # Pressing Enter on selected item opens PDF and keeps TUI running
            await pilot.press("enter")
            await pilot.pause()
            assert opened == [p1]
            assert app.is_running

            # Pressing q quits cleanly
            await pilot.press("q")
            await pilot.pause()

    asyncio.run(_run())


def test_tui_threshold_toggle_folder_cycle_and_opener_error(tmp_path: Path) -> None:
    cfg, _, _ = _setup_workspace(tmp_path)
    embedder = _FakeEmbedder()
    reranker = _FakeReranker(score=0.20)  # Below 0.50 threshold

    def _failing_opener(_path: Path) -> None:
        raise OpenPdfError("File đã bị xóa")

    app = FindPaperApp(
        cfg,
        embedder=embedder,
        reranker=reranker,
        opener=_failing_opener,
        enable_background_sync=False,
        preload_models=False,
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await pilot.pause()
            search_input = app.query_one("#search-input", Input)
            search_input.value = "transformer"
            await pilot.press("enter")
            await pilot.pause(0.1)

            list_view = app.query_one("#results-list", ListView)
            assert len(list_view.children) == 0

            # Move focus out of Input, then press 't' to disable threshold
            list_view.focus()
            await pilot.press("t")
            await pilot.pause(0.1)
            assert len(list_view.children) >= 1
            assert isinstance(list_view.children[0], ResultItem)

            # Pressing Enter triggers opener error without crashing
            await pilot.press("enter")
            await pilot.pause()
            status_text = str(app.query_one("#status-bar", Static).content)
            assert "File đã bị xóa" in status_text
            assert app.is_running

            # Pressing 'f' cycles folder filter (folder1 -> folder2 -> All)
            await pilot.press("f")
            await pilot.pause(0.1)
            assert app.active_folder is not None

    asyncio.run(_run())
