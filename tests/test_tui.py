from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from textual.containers import Vertical, VerticalScroll
from textual.widgets import Input, ListView, Select, Static, Switch

from findpaper.config import AppConfig, AppPaths, SearchConfig, load_config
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


def test_tui_settings_modal_saves_and_updates_config(tmp_path: Path) -> None:
    cfg, _, _ = _setup_workspace(tmp_path)
    app = FindPaperApp(
        cfg,
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        enable_background_sync=False,
        preload_models=False,
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await pilot.pause()
            app.query_one("#results-list", ListView).focus()
            await pilot.press("s")
            await pilot.pause(0.1)

            screen = app.screen
            screen.query_one("#ui-language", Select).value = "vi"
            screen.query_one("#search-threshold", Input).value = "0.62"
            screen.query_one("#indexing-max-pages", Input).value = "45"
            await pilot.click("#btn-save")
            await pilot.pause(0.1)

            assert app.config.ui.language == "vi"
            assert app.config.search.score_threshold == 0.62
            assert app.config.indexing.max_pages == 45
            reloaded = load_config(cfg.paths.config_path)
            assert reloaded.ui.language == "vi"
            assert reloaded.search.score_threshold == 0.62
            assert reloaded.indexing.max_pages == 45

    asyncio.run(_run())


def test_tui_vim_navigation_pane_switch_and_preview_scroll(tmp_path: Path) -> None:
    cfg, _, _ = _setup_workspace(tmp_path)
    long_abstract = "\n".join(f"Line {i}: Transformer attention details." for i in range(60))
    with Database(cfg.paths.db_path) as db:
        first_doc = db.list_documents()[0]
        db.save_extraction_result(
            first_doc.id,
            total_pages=10,
            title=first_doc.title,
            authors=first_doc.authors,
            year=first_doc.year,
            abstract=long_abstract,
            conclusion="End of paper.",
            sections=[DocumentSectionInput("abstract", long_abstract)],
        )

    app = FindPaperApp(
        cfg,
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        enable_background_sync=False,
        preload_models=False,
    )

    async def _run() -> None:
        async with app.run_test(size=(100, 24)) as pilot:
            await pilot.pause()

            # Typing j/k in search input still works normally
            search_input = app.query_one("#search-input", Input)
            await pilot.press("j", "k")
            await pilot.pause()
            assert search_input.value == "jk"

            # Clear input and move to results list
            search_input.value = ""
            await pilot.pause()
            list_view = app.query_one("#results-list", ListView)
            right_pane = app.query_one("#right-pane", VerticalScroll)
            list_view.focus()
            await pilot.pause()

            assert list_view.index == 0
            await pilot.press("j")
            await pilot.pause()
            assert list_view.index == 1
            await pilot.press("k")
            await pilot.pause()
            assert list_view.index == 0

            # Switch to right pane with 'l', scroll with 'j'/'k'/'g'
            await pilot.press("l")
            await pilot.pause()
            assert right_pane.has_focus

            await pilot.press("j", "j", "j")
            await pilot.pause()
            assert right_pane.scroll_y > 0

            await pilot.press("g")
            await pilot.pause()
            assert right_pane.scroll_y == 0

            # Switch back to left pane with 'h', then test Vim directional pane nav and titles
            await pilot.press("h")
            await pilot.pause()
            assert list_view.has_focus

            left_pane = app.query_one("#left-pane", Vertical)
            assert left_pane.border_title is None
            assert "Ctrl+H/J" in str(list_view.border_title)
            assert "Ctrl+L" in str(right_pane.border_title)

            # From results list: ctrl+k -> search input; ctrl+j -> results list
            await pilot.press("ctrl+k")
            await pilot.pause()
            assert search_input.has_focus

            await pilot.press("ctrl+j")
            await pilot.pause()
            assert list_view.has_focus

            # From results list: ctrl+l -> right pane; ctrl+h -> results list
            await pilot.press("ctrl+l")
            await pilot.pause()
            assert right_pane.has_focus

            await pilot.press("ctrl+h")
            await pilot.pause()
            assert list_view.has_focus

            # From search input: ctrl+l -> right pane; backspace (terminal Ctrl+H) -> results list
            search_input.focus()
            await pilot.pause()
            await pilot.press("ctrl+l")
            await pilot.pause()
            assert right_pane.has_focus

            await pilot.press("backspace")
            await pilot.pause()
            assert list_view.has_focus

    asyncio.run(_run())


def test_tui_find_similar_excludes_source_filters_folder_and_exits_on_type(tmp_path: Path) -> None:
    cfg, _, _ = _setup_workspace(tmp_path)
    app = FindPaperApp(
        cfg,
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        enable_background_sync=False,
        preload_models=False,
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await pilot.pause()

            # Typing 'm' in search input inserts the letter normally
            search_input = app.query_one("#search-input", Input)
            await pilot.press("m")
            await pilot.pause()
            assert search_input.value == "m"

            # Clear input, select first doc (attention_paper.pdf), press 'm'
            search_input.value = ""
            await pilot.pause()
            list_view = app.query_one("#results-list", ListView)
            list_view.focus()
            await pilot.pause()
            source_item = list_view.highlighted_child
            assert isinstance(source_item, ResultItem)
            source_id = source_item.doc.id

            await pilot.press("m")
            await pilot.pause(0.2)

            items = [child for child in list_view.children if isinstance(child, ResultItem)]
            assert items
            assert source_id not in [it.doc.id for it in items]
            assert "Similar to" in str(app.query_one("#results-meta", Static).render())

            # Press 'f' twice to filter to folder2 (only graph_theory.pdf)
            await pilot.press("f")
            await pilot.pause(0.2)
            await pilot.press("f")
            await pilot.pause(0.2)
            items_f2 = [child for child in list_view.children if isinstance(child, ResultItem)]
            assert [it.doc.file_name for it in items_f2] == ["graph_theory.pdf"]

            # Typing into search input exits similar mode
            search_input.focus()
            await pilot.press("a")
            await pilot.pause(0.1)
            assert app._similar_doc_id is None

    asyncio.run(_run())


def test_tui_spam_folder_cycle_does_not_crash(tmp_path: Path) -> None:
    cfg, _, _ = _setup_workspace(tmp_path)
    app = FindPaperApp(
        cfg,
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        enable_background_sync=False,
        preload_models=False,
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await pilot.pause()
            list_view = app.query_one("#results-list", ListView)
            list_view.focus()
            await pilot.pause()

            await pilot.press(*(["f"] * 25))
            await pilot.pause(0.25)

            assert app.is_running
            assert len(list_view.children) > 0

    asyncio.run(_run())


def test_tui_settings_modal_keyboard_only_navigation_and_save(tmp_path: Path) -> None:
    cfg, _, _ = _setup_workspace(tmp_path)
    app = FindPaperApp(
        cfg,
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        enable_background_sync=False,
        preload_models=False,
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await pilot.pause()
            app.query_one("#results-list", ListView).focus()
            await pilot.press("s")
            await pilot.pause(0.1)

            screen = app.screen
            lang_select = screen.query_one("#ui-language", Select)
            provider_select = screen.query_one("#llm-provider", Select)
            assert lang_select.has_focus

            # Pressing down on collapsed Select moves to next field without opening dropdown
            await pilot.press("down")
            await pilot.pause()
            assert not lang_select.expanded
            assert lang_select.value == "en"
            assert provider_select.has_focus

            # Pressing up returns to ui-language; Enter opens dropdown to choose vi
            await pilot.press("up")
            await pilot.pause()
            assert lang_select.has_focus
            await pilot.press("enter", "down", "enter")
            await pilot.pause()
            assert lang_select.value == "vi"

            # Move to provider with down, open with Enter, select gemini
            await pilot.press("down")
            await pilot.pause()
            await pilot.press("enter", "down", "enter")
            await pilot.pause()
            assert provider_select.value == "gemini"

            # Ctrl+J twice -> llm-model -> llm-rerank Switch, toggle off with Space
            await pilot.press("ctrl+j")
            await pilot.pause()
            await pilot.press("ctrl+j")
            await pilot.pause()
            await pilot.press("space")
            await pilot.pause()

            # Save via Ctrl+S without touching mouse
            await pilot.press("ctrl+s")
            await pilot.pause(0.1)

            assert app.config.ui.language == "vi"
            assert app.config.llm.provider == "gemini"
            assert app.config.llm.rerank_enabled is False
            reloaded = load_config(cfg.paths.config_path)
            assert reloaded.ui.language == "vi"
            assert reloaded.llm.provider == "gemini"
            assert reloaded.llm.rerank_enabled is False

    asyncio.run(_run())


def test_tui_live_fuzzy_filter_and_fuzzy_settings_save(tmp_path: Path) -> None:
    cfg, _, _ = _setup_workspace(tmp_path)
    app = FindPaperApp(
        cfg,
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        enable_background_sync=False,
        preload_models=False,
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await pilot.pause()
            search_input = app.query_one("#search-input", Input)
            search_input.value = "attenton"
            await pilot.pause(0.1)

            list_view = app.query_one("#results-list", ListView)
            items = [child for child in list_view.children if isinstance(child, ResultItem)]
            assert any(it.doc.file_name == "attention_paper.pdf" for it in items)

            # Open Settings modal and update fuzzy settings
            list_view.focus()
            await pilot.press("s")
            await pilot.pause(0.1)

            screen = app.screen
            screen.query_one("#search-fuzzy-edits", Input).value = "2"
            screen.query_one("#search-fuzzy-min-score", Input).value = "80"
            screen.query_one("#search-fuzzy-enabled", Switch).value = False
            await pilot.press("ctrl+s")
            await pilot.pause(0.1)

            assert app.config.search.fuzzy_enabled is False
            assert app.config.search.fuzzy_max_edits == 2
            assert app.config.search.fuzzy_min_score == 80
            reloaded = load_config(cfg.paths.config_path)
            assert reloaded.search.fuzzy_enabled is False
            assert reloaded.search.fuzzy_max_edits == 2
            assert reloaded.search.fuzzy_min_score == 80

    asyncio.run(_run())


def test_tui_single_search_result_remains_highlighted(tmp_path: Path) -> None:
    cfg, _, _ = _setup_workspace(tmp_path)
    opened: list[Path] = []
    app = FindPaperApp(
        cfg,
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        opener=opened.append,
        enable_background_sync=False,
        preload_models=False,
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await pilot.pause()
            search_input = app.query_one("#search-input", Input)
            search_input.value = "graph_theory"
            await pilot.pause(0.1)

            list_view = app.query_one("#results-list", ListView)
            items = [child for child in list_view.children if isinstance(child, ResultItem)]
            assert len(items) == 1
            assert list_view.index == 0
            assert items[0].highlighted is True
            assert "-highlight" in items[0].classes

            list_view.focus()
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause(0.1)
            assert len(opened) == 1
            assert opened[0].name == "graph_theory.pdf"

    asyncio.run(_run())
