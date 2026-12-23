"""Two-column Textual TUI for FindPaper."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from rich.markup import escape
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Footer, Header, Input, ListItem, ListView, Static

from findpaper.config import AppConfig
from findpaper.db import Database, DocumentRecord, WatchedFolder
from findpaper.enricher import enrich_pending_documents
from findpaper.models import EmbeddingModel, ModelLoadError, ModelManager, RerankerModel
from findpaper.opener import OpenPdfError, open_pdf
from findpaper.search import HybridSearcher, SearchResponse
from findpaper.sync import SyncLockError, acquire_sync_lock, run_fast_sync, sync_folders


def format_metadata_preview(doc: DocumentRecord) -> str:
    """Format a DocumentRecord into Rich markup for the right-hand preview pane."""
    title = escape(doc.title or doc.file_name)
    lines: list[str] = [f"[bold cyan]{title}[/bold cyan]", ""]

    lines.append(f"[bold]Tệp:[/bold] {escape(doc.file_name)}")
    if doc.authors:
        lines.append(f"[bold]Tác giả:[/bold] {escape(doc.authors)}")
    if doc.year is not None:
        lines.append(f"[bold]Năm:[/bold] {doc.year}")
    if doc.total_pages is not None:
        lines.append(f"[bold]Số trang:[/bold] {doc.total_pages}")
    lines.append(f"[bold]Đường dẫn:[/bold] [dim]{escape(str(doc.file_path))}[/dim]")

    if doc.llm_summary:
        lines.extend(["", "[bold magenta]Tóm tắt (LLM)[/bold magenta]", escape(doc.llm_summary)])
    if doc.keywords:
        lines.extend(["", f"[bold magenta]Từ khóa:[/bold magenta] {escape(doc.keywords)}"])

    if doc.abstract:
        lines.extend(["", "[bold yellow]Abstract[/bold yellow]", escape(doc.abstract)])
    if doc.conclusion:
        lines.extend(["", "[bold yellow]Conclusion[/bold yellow]", escape(doc.conclusion)])

    return "\n".join(lines)


class ResultItem(ListItem):
    """List item representing a single document in the left-hand results pane."""

    def __init__(
        self,
        doc: DocumentRecord,
        *,
        match_source: str | None = None,
        score: float | None = None,
    ) -> None:
        self.doc = doc
        self.match_source = match_source
        self.score = score
        super().__init__(Static(self._render_label(), markup=True))

    def _render_label(self) -> str:
        if self.match_source == "name":
            badge = "[bold cyan][Tên][/bold cyan]"
        elif self.match_source == "semantic" and self.score is not None:
            badge = f"[bold green][{self.score:.2f}][/bold green]"
        else:
            badge = "[dim]•[/dim]"

        title = escape(self.doc.title or self.doc.file_name)
        meta_parts = [escape(self.doc.file_name)]
        if self.doc.year is not None:
            meta_parts.append(str(self.doc.year))
        meta = " · ".join(meta_parts)
        return f"{badge} {title}\n  [dim]{meta}[/dim]"


class FindPaperApp(App[None]):
    """Two-column terminal UI for searching and opening local PDF papers."""

    TITLE = "FindPaper"
    CSS = """
    #main {
        height: 1fr;
    }
    #left-pane {
        width: 46%;
        border-right: solid $primary-darken-2;
        padding: 0 1;
    }
    #right-pane {
        width: 54%;
        padding: 1 2;
    }
    #search-input {
        margin: 1 0 0 0;
    }
    #results-meta {
        height: 1;
        color: $text-muted;
        margin: 0 0 1 0;
    }
    #results-list {
        height: 1fr;
    }
    #status-bar {
        height: 1;
        background: $panel;
        color: $text-muted;
        padding: 0 1;
    }
    """

    BINDINGS = [
        Binding("/", "focus_search", "Tìm"),
        Binding("j", "cursor_down", "Xuống", show=False),
        Binding("k", "cursor_up", "Lên", show=False),
        Binding("t", "toggle_threshold", "Ngưỡng"),
        Binding("f", "cycle_folder", "Thư mục"),
        Binding("r", "trigger_sync", "Sync"),
        Binding("q", "quit", "Thoát"),
        Binding("escape", "quit", "Thoát", show=False),
    ]

    def __init__(
        self,
        config: AppConfig,
        *,
        model_manager: ModelManager | None = None,
        embedder: EmbeddingModel | None = None,
        reranker: RerankerModel | None = None,
        opener: Callable[[Path], None] = open_pdf,
        enable_background_sync: bool = True,
        enable_background_enrich: bool = True,
        preload_models: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self._model_manager = model_manager or ModelManager(config)
        self._embedder = embedder
        self._reranker = reranker
        self._opener = opener
        self._enable_background_sync = enable_background_sync
        self._enable_background_enrich = enable_background_enrich
        self._preload_models = preload_models

        self._use_threshold = True
        self._folders: list[WatchedFolder] = []
        self._active_folder_index: int | None = None
        self._semantic_active = False
        self._last_semantic_query = ""
        self._last_filtered_out = 0

    @property
    def active_folder(self) -> WatchedFolder | None:
        if self._active_folder_index is None:
            return None
        if 0 <= self._active_folder_index < len(self._folders):
            return self._folders[self._active_folder_index]
        return None

    @property
    def active_folder_id(self) -> int | None:
        folder = self.active_folder
        return folder.id if folder is not None else None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Horizontal(id="main"):
            with Vertical(id="left-pane"):
                yield Input(
                    placeholder="Gõ lọc tên · Enter tìm ngữ nghĩa (Vi ↔ En)...",
                    id="search-input",
                )
                yield Static("", id="results-meta")
                yield ListView(id="results-list")
            with VerticalScroll(id="right-pane"):
                yield Static("", id="preview-content", markup=True)
        yield Static("Sẵn sàng", id="status-bar")
        yield Footer()

    def on_mount(self) -> None:
        self._reload_folders()
        self._load_browse_or_name_results("")
        self.query_one("#search-input", Input).focus()

        if self._preload_models and self._embedder is None and self._reranker is None:
            self._preload_models_worker()
        if self._enable_background_sync:
            self._background_sync_worker()
        elif self._enable_background_enrich and self.config.llm.is_enabled:
            self._background_enrich_worker()

    def _reload_folders(self) -> None:
        with Database(self.config.paths.db_path) as db:
            self._folders = db.list_folders()
        if self._active_folder_index is not None and self._active_folder_index >= len(
            self._folders
        ):
            self._active_folder_index = None

    def _set_status(self, message: str) -> None:
        self.query_one("#status-bar", Static).update(message)

    def _folder_label(self) -> str:
        folder = self.active_folder
        return folder.path.name if folder is not None else "Tất cả"

    def _threshold_label(self) -> str:
        if self._use_threshold:
            return f"Ngưỡng: {self.config.search.score_threshold:.2f}"
        return "Ngưỡng: Tắt"

    def _update_meta(self, prefix: str) -> None:
        text = f"{prefix} · {self._folder_label()} · {self._threshold_label()}"
        self.query_one("#results-meta", Static).update(text)

    def _populate_results(
        self,
        items: list[ResultItem],
        *,
        meta_prefix: str,
        empty_preview: str | None = None,
    ) -> None:
        list_view = self.query_one("#results-list", ListView)
        list_view.clear()
        for item in items:
            list_view.append(item)

        self._update_meta(meta_prefix)
        preview = self.query_one("#preview-content", Static)
        if items:
            list_view.index = 0
            preview.update(format_metadata_preview(items[0].doc))
        elif empty_preview is not None:
            preview.update(empty_preview)
        else:
            preview.update("[dim]Không có tài liệu nào để hiển thị.[/dim]")

    def _load_browse_or_name_results(self, query: str) -> None:
        cleaned = query.strip()
        folder_id = self.active_folder_id
        with Database(self.config.paths.db_path) as db:
            if not cleaned:
                docs = [
                    d
                    for d in db.list_documents(folder_id=folder_id)
                    if d.index_status == "indexed"
                ]
                items = [ResultItem(doc) for doc in docs[:100]]
                empty_msg = (
                    "[dim]Chưa có tài liệu nào được đánh chỉ mục.\n"
                    "Chạy 'findpaper add <thư_mục>' và 'findpaper sync' hoặc nhấn 'r'.[/dim]"
                    if not docs
                    else None
                )
                self._populate_results(
                    items,
                    meta_prefix=f"{len(docs)} tài liệu",
                    empty_preview=empty_msg,
                )
            else:
                matches = db.search_documents_by_name(cleaned, folder_id=folder_id, limit=50)
                items = [
                    ResultItem(m.document, match_source="name", score=m.score)
                    for m in matches
                ]
                self._populate_results(
                    items,
                    meta_prefix=f"Lọc tên: {len(items)}",
                    empty_preview=(
                        f"[dim]Không khớp tên file/tiêu đề cho '{escape(cleaned)}'.\n"
                        "Nhấn Enter để tìm kiếm ngữ nghĩa.[/dim]"
                    ),
                )

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != "search-input":
            return
        self._semantic_active = False
        self._last_filtered_out = 0
        self._load_browse_or_name_results(event.value)

    def on_key(self, event: events.Key) -> None:
        search_input = self.query_one("#search-input", Input)
        if search_input.has_focus and event.key == "down":
            list_view = self.query_one("#results-list", ListView)
            if len(list_view.children) > 0:
                list_view.focus()
                event.prevent_default()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "search-input":
            return
        query = event.value.strip()
        if not query:
            self._semantic_active = False
            self._load_browse_or_name_results("")
            return
        self._semantic_active = True
        self._last_semantic_query = query
        self._update_meta("Đang tìm kiếm ngữ nghĩa...")
        self._semantic_search_worker(query, self.active_folder_id, self._use_threshold)

    @work(thread=True, exclusive=True, group="semantic_search")
    def _semantic_search_worker(
        self,
        query: str,
        folder_id: int | None,
        use_threshold: bool,
    ) -> None:
        try:
            with Database(self.config.paths.db_path) as db:
                searcher = HybridSearcher(
                    db,
                    self.config,
                    embedder=self._embedder,
                    reranker=self._reranker,
                    model_manager=self._model_manager,
                )
                response = searcher.search(
                    query,
                    folder_id=folder_id,
                    top_k=20,
                    use_threshold=use_threshold,
                )
        except ModelLoadError as exc:
            self.call_from_thread(self._on_semantic_search_error, str(exc))
            return
        self.call_from_thread(self._apply_semantic_response, response)

    def _on_semantic_search_error(self, message: str) -> None:
        self._update_meta("Lỗi nạp model ONNX")
        self._set_status(f"Lỗi model ONNX: {message}")

    def _apply_semantic_response(self, response: SearchResponse) -> None:
        if response.query != self._last_semantic_query:
            return
        self._last_filtered_out = response.filtered_out_count

        items: list[ResultItem] = []
        for hit in response.name_matches:
            items.append(ResultItem(hit.document, match_source="name", score=hit.score))
        for hit in response.semantic_matches:
            items.append(ResultItem(hit.document, match_source="semantic", score=hit.score))

        empty_msg: str | None = None
        if not items and response.filtered_out_count > 0 and response.threshold is not None:
            empty_msg = (
                f"[yellow]Không có kết quả vượt ngưỡng {response.threshold:.2f}.[/yellow]\n"
                f"Có {response.filtered_out_count} ứng viên bị lọc.\n\n"
                "Nhấn phím [bold]t[/bold] để tắt bộ lọc ngưỡng."
            )

        meta_prefix = f"{len(items)} kết quả ({response.elapsed_ms:.0f} ms)"
        if response.llm_reranked:
            meta_prefix += " · LLM"
        self._populate_results(items, meta_prefix=meta_prefix, empty_preview=empty_msg)
        if items:
            self.query_one("#results-list", ListView).focus()

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if isinstance(event.item, ResultItem):
            self.query_one("#preview-content", Static).update(
                format_metadata_preview(event.item.doc)
            )

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if not isinstance(event.item, ResultItem):
            return
        doc = event.item.doc
        try:
            self._opener(doc.file_path)
            self._set_status(f"Đã mở: {doc.file_name}")
        except OpenPdfError as exc:
            self._set_status(str(exc))
            self.notify(str(exc), severity="error")

    @work(thread=True, group="preload")
    def _preload_models_worker(self) -> None:
        self.call_from_thread(self._set_status, "Đang nạp model ONNX vào RAM...")
        try:
            self._model_manager.preload()
            self.call_from_thread(self._set_status, "ONNX sẵn sàng")
        except ModelLoadError as exc:
            self.call_from_thread(self._set_status, f"Chưa nạp được ONNX: {exc}")

    @work(thread=True, exclusive=True, group="bg_sync")
    def _background_sync_worker(self) -> None:
        try:
            with Database(self.config.paths.db_path) as db:
                if not db.list_folders():
                    return
                fast = run_fast_sync(
                    db,
                    lock_path=self.config.paths.sync_lock_path,
                    max_file_size_mb=self.config.indexing.max_file_size_mb,
                )
        except SyncLockError:
            self.call_from_thread(self._set_status, "Sync đang chạy ở tiến trình khác")
            return

        if fast.deleted or fast.renamed:
            self.call_from_thread(self._refresh_after_sync)

        if not fast.has_background_work:
            if self._enable_background_enrich and self.config.llm.is_enabled:
                self.call_from_thread(self._background_enrich_worker)
            return

        self.call_from_thread(self._set_status, "Đang đồng bộ nền...")
        try:
            with Database(self.config.paths.db_path) as db:
                report = sync_folders(
                    db,
                    lock_path=self.config.paths.sync_lock_path,
                    max_file_size_mb=self.config.indexing.max_file_size_mb,
                    extract=True,
                    max_pages=self.config.indexing.max_pages,
                    index_vectors=True,
                    faiss_path=self.config.paths.faiss_path,
                    embedder_factory=self._model_manager.get_embedder,
                )
            extracted = report.extraction.extracted_count if report.extraction else 0
            self.call_from_thread(self._refresh_after_sync)
            self.call_from_thread(
                self._set_status,
                f"Đồng bộ nền xong (+{extracted} tài liệu)",
            )
            if self._enable_background_enrich and self.config.llm.is_enabled:
                self.call_from_thread(self._background_enrich_worker)
        except (SyncLockError, ModelLoadError) as exc:
            self.call_from_thread(self._set_status, f"Đồng bộ nền tạm dừng: {exc}")

    @work(thread=True, exclusive=True, group="bg_enrich")
    def _background_enrich_worker(self) -> None:
        try:
            with (
                acquire_sync_lock(self.config.paths.sync_lock_path),
                Database(self.config.paths.db_path) as db,
            ):
                report = enrich_pending_documents(
                    db,
                    self.config,
                    embedder_factory=self._model_manager.get_embedder,
                )
        except SyncLockError:
            return

        if report.enriched > 0:
            self.call_from_thread(self._refresh_after_sync)
            self.call_from_thread(
                self._set_status,
                f"LLM đã làm giàu +{report.enriched} tài liệu",
            )
        elif report.stopped_reason == "rate_limited":
            self.call_from_thread(self._set_status, "LLM tạm dừng do giới hạn 429")

    def _refresh_after_sync(self) -> None:
        self._reload_folders()
        if self._semantic_active and self._last_semantic_query:
            self._semantic_search_worker(
                self._last_semantic_query,
                self.active_folder_id,
                self._use_threshold,
            )
        else:
            query = self.query_one("#search-input", Input).value
            self._load_browse_or_name_results(query)

    def action_focus_search(self) -> None:
        self.query_one("#search-input", Input).focus()

    def action_cursor_down(self) -> None:
        self.query_one("#results-list", ListView).action_cursor_down()

    def action_cursor_up(self) -> None:
        self.query_one("#results-list", ListView).action_cursor_up()

    def action_toggle_threshold(self) -> None:
        self._use_threshold = not self._use_threshold
        if self._semantic_active and self._last_semantic_query:
            self._update_meta("Đang cập nhật theo ngưỡng...")
            self._semantic_search_worker(
                self._last_semantic_query,
                self.active_folder_id,
                self._use_threshold,
            )
        else:
            query = self.query_one("#search-input", Input).value
            self._load_browse_or_name_results(query)

    def action_cycle_folder(self) -> None:
        if not self._folders:
            self._active_folder_index = None
            return
        if self._active_folder_index is None:
            self._active_folder_index = 0
        elif self._active_folder_index + 1 < len(self._folders):
            self._active_folder_index += 1
        else:
            self._active_folder_index = None

        if self._semantic_active and self._last_semantic_query:
            self._update_meta("Đang lọc theo thư mục...")
            self._semantic_search_worker(
                self._last_semantic_query,
                self.active_folder_id,
                self._use_threshold,
            )
        else:
            query = self.query_one("#search-input", Input).value
            self._load_browse_or_name_results(query)

    def action_trigger_sync(self) -> None:
        self._set_status("Đang kiểm tra đồng bộ...")
        self._background_sync_worker()
