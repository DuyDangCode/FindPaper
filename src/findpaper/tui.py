"""Two-column Textual TUI for FindPaper."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError
from rich.markup import escape
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import (
    Button,
    Footer,
    Header,
    Input,
    ListItem,
    ListView,
    Select,
    Static,
    Switch,
)
from textual.worker import get_current_worker

from findpaper.config import (
    SUGGESTED_LLM_MODELS,
    AppConfig,
    IndexingConfig,
    LLMConfig,
    SearchConfig,
    UIConfig,
    save_config,
)
from findpaper.db import Database, DocumentRecord, WatchedFolder
from findpaper.enricher import enrich_pending_documents
from findpaper.i18n import tr
from findpaper.models import EmbeddingModel, ModelLoadError, ModelManager, RerankerModel
from findpaper.opener import OpenPdfError, open_pdf
from findpaper.search import HybridSearcher, SearchResponse, SimilarResponse
from findpaper.sync import SyncLockError, acquire_sync_lock, run_fast_sync, sync_folders


def format_metadata_preview(doc: DocumentRecord, *, lang: str = "en") -> str:
    """Format a DocumentRecord into Rich markup for the right-hand preview pane."""
    title = escape(doc.title or doc.file_name)
    lines: list[str] = [f"[bold cyan]{title}[/bold cyan]", ""]

    lines.append(f"[bold]{tr(lang, 'tui.preview.file')}:[/bold] {escape(doc.file_name)}")
    if doc.authors:
        lines.append(f"[bold]{tr(lang, 'tui.preview.authors')}:[/bold] {escape(doc.authors)}")
    if doc.year is not None:
        lines.append(f"[bold]{tr(lang, 'tui.preview.year')}:[/bold] {doc.year}")
    if doc.total_pages is not None:
        lines.append(f"[bold]{tr(lang, 'tui.preview.pages')}:[/bold] {doc.total_pages}")
    lines.append(
        f"[bold]{tr(lang, 'tui.preview.path')}:[/bold] [dim]{escape(str(doc.file_path))}[/dim]"
    )

    if doc.llm_summary:
        lines.extend(
            [
                "",
                f"[bold magenta]{tr(lang, 'tui.preview.summary_llm')}[/bold magenta]",
                escape(doc.llm_summary),
            ]
        )
    if doc.keywords:
        lines.extend(
            [
                "",
                f"[bold magenta]{tr(lang, 'tui.preview.keywords')}:[/bold magenta] "
                f"{escape(doc.keywords)}",
            ]
        )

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
        lang: str = "en",
    ) -> None:
        self.doc = doc
        self.match_source = match_source
        self.score = score
        self.lang = lang
        super().__init__(Static(self._render_label(), markup=True))

    def _render_label(self) -> str:
        if self.match_source == "name":
            badge = f"[bold cyan]{tr(self.lang, 'tui.badge_name')}[/bold cyan]"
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


_LANGUAGE_OPTIONS: list[tuple[str, str]] = [
    ("English (en)", "en"),
    ("Tiếng Việt (vi)", "vi"),
]

_PROVIDER_OPTIONS: list[tuple[str, str]] = [
    ("Off (none)", "none"),
    ("Gemini API (gemini)", "gemini"),
    ("OpenRouter (openrouter)", "openrouter"),
    ("Ollama Local (ollama)", "ollama"),
]

_ALL_SUGGESTED_MODELS: set[str] = {
    model for models in SUGGESTED_LLM_MODELS.values() for model in models
}


def _api_key_status_markup(provider: str, api_key_env: str, lang: str) -> str:
    if provider in ("none", "ollama"):
        return tr(lang, "tui.settings.key_none")
    probe = LLMConfig(provider=provider, api_key_env=api_key_env)  # type: ignore[arg-type]
    env_name = probe.resolved_api_key_env
    if probe.resolve_api_key():
        return tr(lang, "tui.settings.key_ok", env=escape(env_name))
    return tr(lang, "tui.settings.key_missing", env=escape(env_name))


def _model_hint_text(provider: str, lang: str) -> str:
    suggestions = SUGGESTED_LLM_MODELS.get(provider, ())
    if not suggestions:
        return tr(lang, "tui.settings.model_hint_off")
    return tr(lang, "tui.settings.model_hint", models=escape(", ".join(suggestions)))


class _EnterSelect(Select[str]):
    """Select dropdown that opens only on Enter/Space so Up/Down navigate fields."""

    BINDINGS = [
        Binding("enter,space", "show_overlay", "Show menu", show=False),
    ]


class SettingsModal(ModalScreen[AppConfig | None]):
    """Centered modal screen for editing and saving FindPaper settings."""

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("ctrl+s", "save", "Save", priority=True),
        Binding("ctrl+j", "next_field", "Next Field", show=False, priority=True),
        Binding("ctrl+k", "prev_field", "Prev Field", show=False, priority=True),
    ]

    CSS = """
    SettingsModal {
        align: center middle;
    }
    #settings-dialog {
        width: 74;
        max-width: 92%;
        height: 85%;
        max-height: 40;
        border: round $accent;
        background: $surface;
        padding: 1 2;
    }
    #settings-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 0;
    }
    #settings-hint {
        margin-bottom: 1;
        height: auto;
    }
    #settings-scroll {
        height: 1fr;
    }
    #settings-scroll Select:focus,
    #settings-scroll Input:focus,
    #settings-scroll Switch:focus {
        border: tall $accent;
    }
    #settings-actions Button:focus {
        text-style: bold reverse;
    }
    .settings-section {
        text-style: bold;
        color: $warning;
        margin-top: 1;
    }
    .settings-label {
        margin-top: 1;
        color: $text;
    }
    .settings-row {
        height: auto;
        align: left middle;
        margin-top: 1;
    }
    .settings-row Static {
        width: 1fr;
    }
    #settings-error {
        color: $error;
        height: auto;
        margin-top: 1;
    }
    #settings-actions {
        height: 3;
        align: right middle;
        margin-top: 1;
    }
    #settings-actions Button {
        margin-left: 1;
    }
    """

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self._config = config

    def compose(self) -> ComposeResult:
        cfg = self._config
        lang = cfg.ui.language
        with Vertical(id="settings-dialog"):
            yield Static(tr(lang, "tui.settings.title"), id="settings-title")
            yield Static(tr(lang, "tui.settings.hint"), id="settings-hint", markup=True)
            with VerticalScroll(id="settings-scroll"):
                yield Static(tr(lang, "tui.settings.sec_ui"), classes="settings-section")
                yield Static(tr(lang, "tui.settings.language"), classes="settings-label")
                yield _EnterSelect(
                    _LANGUAGE_OPTIONS,
                    value=cfg.ui.language,
                    allow_blank=False,
                    id="ui-language",
                )

                yield Static(tr(lang, "tui.settings.sec_llm"), classes="settings-section")
                yield Static(tr(lang, "tui.settings.provider"), classes="settings-label")
                yield _EnterSelect(
                    _PROVIDER_OPTIONS,
                    value=cfg.llm.provider,
                    allow_blank=False,
                    id="llm-provider",
                )
                yield Static("Model", classes="settings-label")
                yield Input(
                    value=cfg.llm.model,
                    placeholder="e.g. gemini-2.5-flash",
                    id="llm-model",
                )
                yield Static(
                    _model_hint_text(cfg.llm.provider, lang),
                    id="llm-model-hint",
                    markup=True,
                )
                with Horizontal(classes="settings-row"):
                    yield Static(tr(lang, "tui.settings.rerank"))
                    yield Switch(value=cfg.llm.rerank_enabled, id="llm-rerank")
                yield Static(tr(lang, "tui.settings.timeout"), classes="settings-label")
                yield Input(value=str(cfg.llm.timeout_seconds), id="llm-timeout")
                yield Static(
                    _api_key_status_markup(cfg.llm.provider, cfg.llm.api_key_env, lang),
                    id="llm-key-status",
                    markup=True,
                )

                yield Static(tr(lang, "tui.settings.sec_search"), classes="settings-section")
                yield Static("score_threshold (0.0 - 1.0)", classes="settings-label")
                yield Input(value=str(cfg.search.score_threshold), id="search-threshold")
                yield Static("rerank_top_k", classes="settings-label")
                yield Input(value=str(cfg.search.rerank_top_k), id="search-rerank-k")
                with Horizontal(classes="settings-row"):
                    yield Static(tr(lang, "tui.settings.fuzzy_enabled"))
                    yield Switch(value=cfg.search.fuzzy_enabled, id="search-fuzzy-enabled")
                yield Static("fuzzy_max_edits (1 - 2)", classes="settings-label")
                yield Input(value=str(cfg.search.fuzzy_max_edits), id="search-fuzzy-edits")
                yield Static("fuzzy_min_score (50 - 100)", classes="settings-label")
                yield Input(value=str(cfg.search.fuzzy_min_score), id="search-fuzzy-min-score")

                yield Static(tr(lang, "tui.settings.sec_indexing"), classes="settings-section")
                yield Static("max_pages", classes="settings-label")
                yield Input(value=str(cfg.indexing.max_pages), id="indexing-max-pages")
                yield Static("max_file_size_mb", classes="settings-label")
                yield Input(value=str(cfg.indexing.max_file_size_mb), id="indexing-max-size")

            yield Static("", id="settings-error")
            with Horizontal(id="settings-actions"):
                yield Button(tr(lang, "tui.settings.btn_cancel"), id="btn-cancel")
                yield Button(tr(lang, "tui.settings.btn_reset"), id="btn-reset")
                yield Button(tr(lang, "tui.settings.btn_save"), id="btn-save", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#settings-scroll", VerticalScroll).can_focus = False
        self.query_one("#ui-language", Select).focus()

    def on_descendant_focus(self, event: events.DescendantFocus) -> None:
        event.widget.scroll_visible(animate=False)

    def _focused_select(self) -> Select[str] | None:
        focused = self.focused
        if focused is None:
            return None
        for ancestor in focused.ancestors_with_self:
            if isinstance(ancestor, Select):
                return ancestor
        return None

    def _focused_select_expanded(self) -> bool:
        select = self._focused_select()
        return select is not None and select.expanded

    def action_next_field(self) -> None:
        if not self._focused_select_expanded():
            self.focus_next()

    def action_prev_field(self) -> None:
        if not self._focused_select_expanded():
            self.focus_previous()

    def on_key(self, event: events.Key) -> None:
        if self._focused_select_expanded():
            return
        focused = self.focused
        if event.key == "down":
            self.focus_next()
            event.prevent_default()
            event.stop()
            return
        if event.key == "up":
            self.focus_previous()
            event.prevent_default()
            event.stop()
            return
        if not isinstance(focused, Input):
            if event.key == "j":
                self.focus_next()
                event.prevent_default()
                event.stop()
                return
            if event.key == "k":
                self.focus_previous()
                event.prevent_default()
                event.stop()
                return

        if isinstance(focused, Switch) and event.key == "enter":
            focused.toggle()
            event.prevent_default()

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id != "llm-provider" or not isinstance(event.value, str):
            return
        lang = self._config.ui.language
        provider = event.value
        self.query_one("#llm-model-hint", Static).update(_model_hint_text(provider, lang))
        self.query_one("#llm-key-status", Static).update(
            _api_key_status_markup(provider, self._config.llm.api_key_env, lang)
        )
        model_input = self.query_one("#llm-model", Input)
        current_model = model_input.value.strip()
        if provider == "none":
            if current_model in _ALL_SUGGESTED_MODELS:
                model_input.value = ""
        elif not current_model or current_model in _ALL_SUGGESTED_MODELS:
            suggestions = SUGGESTED_LLM_MODELS.get(provider, ())
            if suggestions:
                model_input.value = suggestions[0]

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-cancel":
            self.action_cancel()
        elif event.button.id == "btn-reset":
            self._reset_to_defaults()
        elif event.button.id == "btn-save":
            self.action_save()

    def _reset_to_defaults(self) -> None:
        defaults = AppConfig(paths=self._config.paths)
        self.query_one("#ui-language", Select).value = defaults.ui.language
        self.query_one("#llm-provider", Select).value = defaults.llm.provider
        self.query_one("#llm-model", Input).value = defaults.llm.model
        self.query_one("#llm-rerank", Switch).value = defaults.llm.rerank_enabled
        self.query_one("#llm-timeout", Input).value = str(defaults.llm.timeout_seconds)
        self.query_one("#search-threshold", Input).value = str(defaults.search.score_threshold)
        self.query_one("#search-rerank-k", Input).value = str(defaults.search.rerank_top_k)
        self.query_one("#search-fuzzy-enabled", Switch).value = defaults.search.fuzzy_enabled
        self.query_one("#search-fuzzy-edits", Input).value = str(defaults.search.fuzzy_max_edits)
        self.query_one("#search-fuzzy-min-score", Input).value = str(
            defaults.search.fuzzy_min_score
        )
        self.query_one("#indexing-max-pages", Input).value = str(defaults.indexing.max_pages)
        self.query_one("#indexing-max-size", Input).value = str(defaults.indexing.max_file_size_mb)
        self.query_one("#settings-error", Static).update("")

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_save(self) -> None:
        error_box = self.query_one("#settings-error", Static)
        lang = self._config.ui.language
        try:
            ui_language = str(self.query_one("#ui-language", Select).value)
            provider = str(self.query_one("#llm-provider", Select).value)
            model_raw = self.query_one("#llm-model", Input).value.strip()
            rerank_enabled = self.query_one("#llm-rerank", Switch).value
            timeout_val = float(self.query_one("#llm-timeout", Input).value.strip())
            threshold_val = float(self.query_one("#search-threshold", Input).value.strip())
            rerank_k_val = int(self.query_one("#search-rerank-k", Input).value.strip())
            fuzzy_enabled = self.query_one("#search-fuzzy-enabled", Switch).value
            fuzzy_edits_val = int(self.query_one("#search-fuzzy-edits", Input).value.strip())
            fuzzy_min_score_val = int(
                self.query_one("#search-fuzzy-min-score", Input).value.strip()
            )
            max_pages_val = int(self.query_one("#indexing-max-pages", Input).value.strip())
            max_size_val = int(self.query_one("#indexing-max-size", Input).value.strip())

            new_ui = UIConfig.model_validate({"language": ui_language})
            new_indexing = IndexingConfig(
                max_pages=max_pages_val,
                max_file_size_mb=max_size_val,
            )
            search_data = self._config.search.model_dump()
            search_data.update(
                {
                    "score_threshold": threshold_val,
                    "rerank_top_k": rerank_k_val,
                    "fuzzy_enabled": fuzzy_enabled,
                    "fuzzy_max_edits": fuzzy_edits_val,
                    "fuzzy_min_score": fuzzy_min_score_val,
                }
            )
            new_search = SearchConfig.model_validate(search_data)

            llm_data = self._config.llm.model_dump()
            llm_data.update(
                {
                    "provider": provider,
                    "model": "" if provider == "none" else model_raw,
                    "rerank_enabled": rerank_enabled,
                    "timeout_seconds": timeout_val,
                }
            )
            new_llm = LLMConfig.model_validate(llm_data)

            new_config = AppConfig(
                ui=new_ui,
                indexing=new_indexing,
                search=new_search,
                llm=new_llm,
                paths=self._config.paths,
            )
            save_config(new_config, self._config.paths.config_path)
        except (ValueError, ValidationError) as exc:
            error_box.update(tr(lang, "tui.settings.invalid", err=exc))
            return

        self.dismiss(new_config)


class FindPaperApp(App[None]):
    """Two-column terminal UI for searching and opening local PDF papers."""

    TITLE = "FindPaper"
    CSS = """
    #main {
        height: 1fr;
    }
    #left-pane {
        width: 46%;
        padding: 0 1;
    }
    #right-pane {
        width: 54%;
        border: round $primary-darken-2;
        border-title-align: left;
        padding: 1 2;
    }
    #right-pane:focus {
        border: round $accent;
        border-title-color: $accent;
        border-title-style: bold;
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
        border: round $primary-darken-2;
        border-title-align: left;
    }
    #results-list:focus {
        border: round $accent;
        border-title-color: $accent;
        border-title-style: bold;
    }
    #status-bar {
        height: 1;
        background: $panel;
        color: $text-muted;
        padding: 0 1;
    }
    """

    BINDINGS = [
        Binding("/", "focus_search", "Search"),
        Binding("j", "nav_down", "Down", show=False),
        Binding("k", "nav_up", "Up", show=False),
        Binding("h", "focus_left_pane", "Left", show=False),
        Binding("l", "focus_right_pane", "Right", show=False),
        Binding("g", "nav_top", "Top", show=False),
        Binding("G", "nav_bottom", "Bottom", show=False),
        Binding("ctrl+h", "pane_left", "Pane Left", show=False, priority=True),
        Binding("ctrl+l", "pane_right", "Pane Right", show=False, priority=True),
        Binding("ctrl+j", "pane_down", "Pane Down", show=False, priority=True),
        Binding("ctrl+k", "pane_up", "Pane Up", show=False, priority=True),
        Binding("t", "toggle_threshold", "Threshold"),
        Binding("m", "find_similar", "Similar"),
        Binding("f", "cycle_folder", "Folder"),
        Binding("r", "trigger_sync", "Sync"),
        Binding("s", "open_settings", "Settings"),
        Binding("q", "quit", "Quit"),
        Binding("escape", "quit", "Quit", show=False),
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
        self._similar_doc_id: int | None = None
        self._filter_timer: Timer | None = None
        self._search_lock = threading.Lock()

    def _t(self, key: str, **kwargs: object) -> str:
        return tr(self.config.ui.language, key, **kwargs)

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
                    placeholder=self._t("tui.search_placeholder"),
                    id="search-input",
                )
                yield Static("", id="results-meta")
                yield ListView(id="results-list")
            with VerticalScroll(id="right-pane"):
                yield Static("", id="preview-content", markup=True)
        yield Static(self._t("tui.status_ready"), id="status-bar")
        yield Footer()

    def run(self, **kwargs: object) -> None:
        """Run the TUI with mouse tracking disabled by default."""
        kwargs.setdefault("mouse", False)
        super().run(**kwargs)  # type: ignore[arg-type]

    def on_mount(self) -> None:
        self.query_one("#right-pane", VerticalScroll).can_focus = True
        self._update_pane_titles()
        self._reload_folders()
        self._load_browse_or_name_results("")
        self.query_one("#search-input", Input).focus()

        if self._preload_models and self._embedder is None and self._reranker is None:
            self._preload_models_worker()
        if self._enable_background_sync:
            self._background_sync_worker()
        elif self._enable_background_enrich and self.config.llm.is_enabled:
            self._background_enrich_worker()

    def _update_pane_titles(self) -> None:
        self.query_one("#results-list", ListView).border_title = self._t("tui.pane_left")
        self.query_one("#right-pane", VerticalScroll).border_title = self._t("tui.pane_right")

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
        return folder.path.name if folder is not None else self._t("tui.folder_all")

    def _threshold_label(self) -> str:
        if self._use_threshold:
            return self._t("tui.threshold_on", val=self.config.search.score_threshold)
        return self._t("tui.threshold_off")

    def _update_meta(self, prefix: str) -> None:
        text = f"{prefix} · {self._folder_label()} · {self._threshold_label()}"
        self.query_one("#results-meta", Static).update(text)

    def _sync_list_highlight(self) -> None:
        list_view = self.query_one("#results-list", ListView)
        if not list_view.children:
            return
        if list_view.index is None or list_view.index >= len(list_view.children):
            list_view.index = 0
        highlighted = list_view.highlighted_child
        if highlighted is not None and not highlighted.highlighted:
            highlighted.highlighted = True

    def _populate_results(
        self,
        items: list[ResultItem],
        *,
        meta_prefix: str,
        empty_preview: str | None = None,
    ) -> None:
        list_view = self.query_one("#results-list", ListView)
        with self.batch_update():
            list_view.clear()
            if items:
                list_view.extend(items)

        self._update_meta(meta_prefix)
        preview = self.query_one("#preview-content", Static)
        if items:
            items[0].highlighted = True
            list_view.index = 0
            self.call_after_refresh(self._sync_list_highlight)
            preview.update(format_metadata_preview(items[0].doc, lang=self.config.ui.language))
        elif empty_preview is not None:
            preview.update(empty_preview)
        else:
            preview.update(self._t("tui.empty_preview"))

    def _load_browse_or_name_results(self, query: str) -> None:
        cleaned = query.strip()
        folder_id = self.active_folder_id
        lang = self.config.ui.language
        with Database(self.config.paths.db_path) as db:
            if not cleaned:
                docs = [
                    d
                    for d in db.list_documents(folder_id=folder_id)
                    if d.index_status == "indexed"
                ]
                items = [ResultItem(doc, lang=lang) for doc in docs[:100]]
                empty_msg = self._t("tui.empty_index") if not docs else None
                self._populate_results(
                    items,
                    meta_prefix=self._t("tui.doc_count", count=len(docs)),
                    empty_preview=empty_msg,
                )
            else:
                matches = db.search_documents_by_name(
                    cleaned,
                    folder_id=folder_id,
                    limit=50,
                    fuzzy=self.config.search.fuzzy_enabled,
                    fuzzy_max_edits=self.config.search.fuzzy_max_edits,
                    fuzzy_min_score=self.config.search.fuzzy_min_score,
                )
                items = [
                    ResultItem(m.document, match_source="name", score=m.score, lang=lang)
                    for m in matches
                ]
                self._populate_results(
                    items,
                    meta_prefix=self._t("tui.name_filter", count=len(items)),
                    empty_preview=self._t("tui.no_name_match", query=escape(cleaned)),
                )

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != "search-input":
            return
        if self._filter_timer is not None:
            self._filter_timer.stop()
            self._filter_timer = None
        self._semantic_active = False
        self._similar_doc_id = None
        self._last_filtered_out = 0
        self._load_browse_or_name_results(event.value)

    def on_key(self, event: events.Key) -> None:
        search_input = self.query_one("#search-input", Input)
        if search_input.has_focus and event.key == "down":
            list_view = self.query_one("#results-list", ListView)
            if len(list_view.children) > 0:
                list_view.focus()
                event.prevent_default()
        elif (
            event.key == "backspace"
            and self.query_one("#right-pane", VerticalScroll).has_focus
        ):
            self.action_pane_left()
            event.prevent_default()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "search-input":
            return
        query = event.value.strip()
        if not query:
            self._semantic_active = False
            self._load_browse_or_name_results("")
            return
        if self._filter_timer is not None:
            self._filter_timer.stop()
            self._filter_timer = None
        self._semantic_active = True
        self._similar_doc_id = None
        self._last_semantic_query = query
        self._update_meta(self._t("tui.searching"))
        self._semantic_search_worker(query, self.active_folder_id, self._use_threshold)

    @work(thread=True, exclusive=True, group="semantic_search")
    def _semantic_search_worker(
        self,
        query: str,
        folder_id: int | None,
        use_threshold: bool,
    ) -> None:
        worker = get_current_worker()
        if worker.is_cancelled:
            return
        try:
            with self._search_lock:
                if worker.is_cancelled:
                    return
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
        except Exception as exc:
            if not worker.is_cancelled:
                self.call_from_thread(self._on_semantic_search_error, str(exc))
            return
        if not worker.is_cancelled:
            self.call_from_thread(self._apply_semantic_response, response)

    def _on_semantic_search_error(self, message: str) -> None:
        self._update_meta(self._t("tui.onnx_error_meta"))
        self._set_status(self._t("tui.onnx_error_status", msg=message))

    def _apply_semantic_response(self, response: SearchResponse) -> None:
        if response.query != self._last_semantic_query:
            return
        self._last_filtered_out = response.filtered_out_count
        lang = self.config.ui.language

        items: list[ResultItem] = []
        for hit in response.name_matches:
            items.append(
                ResultItem(hit.document, match_source="name", score=hit.score, lang=lang)
            )
        for hit in response.semantic_matches:
            items.append(
                ResultItem(hit.document, match_source="semantic", score=hit.score, lang=lang)
            )

        empty_msg: str | None = None
        if not items and response.filtered_out_count > 0 and response.threshold is not None:
            empty_msg = self._t(
                "tui.below_threshold",
                threshold=response.threshold,
                count=response.filtered_out_count,
            )

        meta_prefix = self._t("tui.results_count", count=len(items), ms=response.elapsed_ms)
        if response.llm_reranked:
            meta_prefix += " · LLM"
        self._populate_results(items, meta_prefix=meta_prefix, empty_preview=empty_msg)
        if items:
            self.query_one("#results-list", ListView).focus()

    @work(thread=True, exclusive=True, group="semantic_search")
    def _similar_search_worker(self, doc_id: int, folder_id: int | None) -> None:
        worker = get_current_worker()
        if worker.is_cancelled:
            return
        try:
            with self._search_lock:
                if worker.is_cancelled:
                    return
                with Database(self.config.paths.db_path) as db:
                    searcher = HybridSearcher(
                        db,
                        self.config,
                        embedder=self._embedder,
                        model_manager=self._model_manager,
                    )
                    response = searcher.find_similar(
                        doc_id,
                        folder_id=folder_id,
                        top_k=20,
                    )
        except Exception as exc:
            if not worker.is_cancelled:
                self.call_from_thread(self._on_semantic_search_error, str(exc))
            return
        if not worker.is_cancelled:
            self.call_from_thread(self._apply_similar_response, response)

    def _apply_similar_response(self, response: SimilarResponse) -> None:
        if response.source_doc_id != self._similar_doc_id:
            return
        lang = self.config.ui.language
        items = [
            ResultItem(hit.document, match_source="semantic", score=hit.score, lang=lang)
            for hit in response.matches
        ]
        short_source = response.source_label
        if len(short_source) > 28:
            short_source = short_source[:27].rstrip() + "…"

        meta_prefix = self._t(
            "tui.similar_meta",
            source=escape(short_source),
            count=len(items),
            ms=response.elapsed_ms,
        )
        empty_msg = (
            self._t("tui.similar_empty", source=escape(response.source_label))
            if not items
            else None
        )
        self._populate_results(items, meta_prefix=meta_prefix, empty_preview=empty_msg)
        self._set_status(self._t("tui.similar_status", source=response.source_label))
        if items:
            self.query_one("#results-list", ListView).focus()

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if isinstance(event.item, ResultItem):
            self.query_one("#preview-content", Static).update(
                format_metadata_preview(event.item.doc, lang=self.config.ui.language)
            )

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if not isinstance(event.item, ResultItem):
            return
        doc = event.item.doc
        try:
            self._opener(doc.file_path)
            self._set_status(self._t("tui.opened", name=doc.file_name))
        except OpenPdfError as exc:
            self._set_status(str(exc))
            self.notify(str(exc), severity="error")

    @work(thread=True, group="preload")
    def _preload_models_worker(self) -> None:
        self.call_from_thread(self._set_status, self._t("tui.onnx_loading"))
        try:
            self._model_manager.preload()
            self.call_from_thread(self._set_status, self._t("tui.onnx_ready"))
        except ModelLoadError as exc:
            self.call_from_thread(self._set_status, self._t("tui.onnx_failed", msg=exc))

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
            self.call_from_thread(self._set_status, self._t("tui.sync_locked"))
            return

        if fast.deleted or fast.renamed:
            self.call_from_thread(self._refresh_after_sync)

        if not fast.has_background_work:
            if self._enable_background_enrich and self.config.llm.is_enabled:
                self.call_from_thread(self._background_enrich_worker)
            return

        self.call_from_thread(self._set_status, self._t("tui.sync_running"))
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
            self.call_from_thread(self._set_status, self._t("tui.sync_done", count=extracted))
            if self._enable_background_enrich and self.config.llm.is_enabled:
                self.call_from_thread(self._background_enrich_worker)
        except (SyncLockError, ModelLoadError) as exc:
            self.call_from_thread(self._set_status, self._t("tui.sync_paused", msg=exc))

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
                self._t("tui.enrich_done", count=report.enriched),
            )
        elif report.stopped_reason == "rate_limited":
            self.call_from_thread(self._set_status, self._t("tui.enrich_429"))

    def _refresh_after_sync(self) -> None:
        self._reload_folders()
        if self._similar_doc_id is not None:
            self._similar_search_worker(self._similar_doc_id, self.active_folder_id)
        elif self._semantic_active and self._last_semantic_query:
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

    def action_focus_left_pane(self) -> None:
        self.query_one("#results-list", ListView).focus()

    def action_focus_right_pane(self) -> None:
        self.query_one("#right-pane", VerticalScroll).focus()

    def action_pane_left(self) -> None:
        if isinstance(self.screen, SettingsModal):
            return
        if self.query_one("#right-pane", VerticalScroll).has_focus:
            self.query_one("#results-list", ListView).focus()

    def action_pane_right(self) -> None:
        if isinstance(self.screen, SettingsModal):
            return
        self.query_one("#right-pane", VerticalScroll).focus()

    def action_pane_down(self) -> None:
        if isinstance(self.screen, SettingsModal):
            self.screen.action_next_field()
            return
        if self.query_one("#search-input", Input).has_focus:
            self.query_one("#results-list", ListView).focus()

    def action_pane_up(self) -> None:
        if isinstance(self.screen, SettingsModal):
            self.screen.action_prev_field()
            return
        if self.query_one("#results-list", ListView).has_focus:
            self.query_one("#search-input", Input).focus()

    def action_nav_down(self) -> None:
        right_pane = self.query_one("#right-pane", VerticalScroll)
        if right_pane.has_focus:
            right_pane.scroll_down(animate=False)
        else:
            self.query_one("#results-list", ListView).action_cursor_down()

    def action_nav_up(self) -> None:
        right_pane = self.query_one("#right-pane", VerticalScroll)
        if right_pane.has_focus:
            right_pane.scroll_up(animate=False)
        else:
            self.query_one("#results-list", ListView).action_cursor_up()

    def action_nav_top(self) -> None:
        right_pane = self.query_one("#right-pane", VerticalScroll)
        if right_pane.has_focus:
            right_pane.scroll_home(animate=False)
        else:
            list_view = self.query_one("#results-list", ListView)
            if len(list_view.children) > 0:
                list_view.index = 0

    def action_nav_bottom(self) -> None:
        right_pane = self.query_one("#right-pane", VerticalScroll)
        if right_pane.has_focus:
            right_pane.scroll_end(animate=False)
        else:
            list_view = self.query_one("#results-list", ListView)
            if len(list_view.children) > 0:
                list_view.index = len(list_view.children) - 1

    def action_cursor_down(self) -> None:
        self.action_nav_down()

    def action_cursor_up(self) -> None:
        self.action_nav_up()

    def _schedule_filter_refresh(self, *, delay: float = 0.12) -> None:
        if self._filter_timer is not None:
            self._filter_timer.stop()
        self._filter_timer = self.set_timer(delay, self._apply_filter_refresh)

    def _apply_filter_refresh(self) -> None:
        self._filter_timer = None
        if self._similar_doc_id is not None:
            self._similar_search_worker(self._similar_doc_id, self.active_folder_id)
        elif self._semantic_active and self._last_semantic_query:
            self._semantic_search_worker(
                self._last_semantic_query,
                self.active_folder_id,
                self._use_threshold,
            )
        else:
            query = self.query_one("#search-input", Input).value
            self._load_browse_or_name_results(query)

    def action_toggle_threshold(self) -> None:
        self._use_threshold = not self._use_threshold
        self._update_meta(self._t("tui.threshold_updating"))
        self._schedule_filter_refresh()

    def action_find_similar(self) -> None:
        list_view = self.query_one("#results-list", ListView)
        item = list_view.highlighted_child
        if not isinstance(item, ResultItem):
            self._set_status(self._t("tui.similar_no_selection"))
            return
        self._similar_doc_id = item.doc.id
        self._semantic_active = False
        self._last_filtered_out = 0
        self._update_meta(self._t("tui.similar_searching"))
        self._similar_search_worker(item.doc.id, self.active_folder_id)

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

        self._update_meta(self._t("tui.folder_updating"))
        self._schedule_filter_refresh()

    def action_trigger_sync(self) -> None:
        self._set_status(self._t("tui.sync_checking"))
        self._background_sync_worker()

    def action_open_settings(self) -> None:
        self.push_screen(SettingsModal(self.config), self._on_settings_saved)

    def _on_settings_saved(self, new_config: AppConfig | None) -> None:
        if new_config is None:
            return
        self.config = new_config
        self._update_pane_titles()
        self.query_one("#search-input", Input).placeholder = self._t("tui.search_placeholder")
        self._set_status(self._t("tui.settings_saved", path=new_config.paths.config_path))
        self._refresh_after_sync()
