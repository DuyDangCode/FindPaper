"""CLI entry point for FindPaper."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from findpaper import __version__
from findpaper.config import (
    SUGGESTED_LLM_MODELS,
    AppConfig,
    ConfigError,
    LLMConfig,
    load_config,
    save_config,
    update_config_field,
)
from findpaper.db import (
    Database,
    FolderAlreadyWatchedError,
    FolderNotFoundError,
    InvalidFolderError,
    NestedFolderError,
    normalize_folder_path,
)
from findpaper.enricher import enrich_pending_documents
from findpaper.i18n import tr
from findpaper.models import ModelLoadError, ModelManager
from findpaper.search import HybridSearcher, SearchHit
from findpaper.sync import SyncLockError, acquire_sync_lock, sync_folders
from findpaper.tui import FindPaperApp
from findpaper.vector_store import FaissVectorStore

app = typer.Typer(
    name="findpaper",
    help="Smart local bilingual (Vi <-> En) PDF paper search.",
    invoke_without_command=True,
)
config_app = typer.Typer(help="View and edit FindPaper settings.")
app.add_typer(config_app, name="config")

_console = Console()
_err_console = Console(stderr=True)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"findpaper {__version__}")
        raise typer.Exit()


def _launch_tui(config: AppConfig, *, enable_sync: bool = True) -> None:
    tui_app = FindPaperApp(
        config=config,
        model_manager=_create_model_manager(config),
        enable_background_sync=enable_sync,
    )
    tui_app.run(mouse=False)


@app.callback()
def main(
    ctx: typer.Context,
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show FindPaper version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """FindPaper CLI & TUI."""
    if ctx.invoked_subcommand is None:
        _launch_tui(_load_config_or_exit())


@app.command("tui")
def tui_command(
    sync: Annotated[
        bool,
        typer.Option(
            "--sync/--no-sync",
            help="Automatically run background sync when opening the TUI.",
        ),
    ] = True,
) -> None:
    """Launch the two-column FindPaper TUI."""
    _launch_tui(_load_config_or_exit(), enable_sync=sync)


def _load_config_or_exit() -> AppConfig:
    try:
        return load_config()
    except ConfigError as exc:
        _err_console.print(f"[red]✗[/red] {exc}")
        raise typer.Exit(code=1) from exc


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{int(value)} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def _format_timestamp(ts: str | None, lang: str) -> str:
    if ts is None:
        return tr(lang, "common.not_synced")
    return ts[:19].replace("T", " ")


def _create_model_manager(config: AppConfig) -> ModelManager:
    """Factory for ONNX model manager (patchable in offline CLI tests)."""
    return ModelManager(config)


def _format_duration_ms(duration_ms: float) -> str:
    if duration_ms < 1000:
        return f"{duration_ms:.1f} ms"
    return f"{duration_ms / 1000.0:.2f} s"


def _resolve_folder_id(db: Database, target: str) -> int:
    raw_str = target.strip()
    folder = db.get_folder_by_id(int(raw_str)) if raw_str.isdigit() else None
    if folder is None and raw_str:
        folder = db.get_folder_by_path(normalize_folder_path(raw_str))
    if folder is None:
        raise FolderNotFoundError(f"Folder not found in index: {raw_str}")
    return folder.id


@app.command("add")
def add_folders(
    paths: Annotated[
        list[Path],
        typer.Argument(help="One or more root folders containing PDF files (scanned recursively)."),
    ],
) -> None:
    """Register PDF folders in the FindPaper index."""
    config = _load_config_or_exit()
    lang = config.ui.language
    added_any = False
    had_error = False

    with Database(config.paths.db_path) as db:
        for path in paths:
            try:
                res = db.add_folder(path)
            except FolderAlreadyWatchedError as exc:
                _console.print(f"[yellow]![/yellow] {exc}")
                continue
            except (InvalidFolderError, NestedFolderError) as exc:
                _err_console.print(f"[red]✗[/red] {exc}")
                had_error = True
                continue

            added_any = True
            _console.print(
                tr(
                    lang,
                    "cli.add.added",
                    id=res.folder.id,
                    path=res.folder.path,
                    count=res.pdf_count,
                )
            )
            if res.absorbed_children:
                child_list = ", ".join(str(c.path) for c in res.absorbed_children)
                _console.print(tr(lang, "cli.add.absorbed", children=child_list))

    if added_any:
        _console.print(tr(lang, "cli.add.hint"))
    if had_error:
        raise typer.Exit(code=1)


@app.command("remove")
def remove_folder(
    target: Annotated[
        str,
        typer.Argument(help="ID or path of the folder to remove from the index."),
    ],
) -> None:
    """Remove a folder from the index without deleting PDF files on disk."""
    config = _load_config_or_exit()
    lang = config.ui.language

    with Database(config.paths.db_path) as db:
        try:
            folder_id = _resolve_folder_id(db, target)
            section_ids = db.list_section_ids_by_folder(folder_id)
            res = db.remove_folder(folder_id)
        except FolderNotFoundError as exc:
            _err_console.print(f"[red]✗[/red] {exc}")
            raise typer.Exit(code=1) from exc

    if section_ids and config.paths.faiss_path.exists():
        store = FaissVectorStore.load_or_create(config.paths.faiss_path)
        if store.remove_ids(section_ids) > 0:
            store.save()

    _console.print(
        tr(
            lang,
            "cli.remove.done",
            id=res.folder.id,
            path=res.folder.path,
            count=res.removed_doc_count,
        )
    )
    _console.print(tr(lang, "cli.remove.note"))


@app.command("folders")
def list_folders() -> None:
    """List registered PDF folders."""
    config = _load_config_or_exit()
    lang = config.ui.language

    with Database(config.paths.db_path) as db:
        folders = db.list_folders()

    if not folders:
        _console.print(tr(lang, "common.no_folders"))
        return

    table = Table(title=tr(lang, "cli.folders.title"))
    table.add_column("ID", justify="right", style="bold cyan")
    table.add_column(tr(lang, "cli.folders.col_path"))
    table.add_column(tr(lang, "cli.folders.col_status"))
    table.add_column(tr(lang, "cli.folders.col_docs"), justify="right")
    table.add_column(tr(lang, "cli.folders.col_synced"))

    for folder in folders:
        status = (
            f"[green]{tr(lang, 'common.ok')}[/green]"
            if folder.exists_on_disk
            else f"[red]{tr(lang, 'common.missing')}[/red]"
        )
        table.add_row(
            str(folder.id),
            str(folder.path),
            status,
            f"{folder.indexed_count}/{folder.doc_count}",
            _format_timestamp(folder.last_synced_at, lang),
        )

    _console.print(table)


@app.command("status")
def show_status() -> None:
    """Show overall FindPaper index statistics."""
    config = _load_config_or_exit()
    lang = config.ui.language

    with Database(config.paths.db_path) as db:
        summary = db.get_status_summary(config.paths.config_path)

    table = Table(title=tr(lang, "cli.status.title"), show_header=False)
    table.add_column(tr(lang, "cli.status.col_item"), style="bold")
    table.add_column(tr(lang, "cli.status.col_value"))

    folder_text = str(summary.folder_count)
    if summary.missing_folder_count > 0:
        missing_txt = tr(lang, "cli.status.missing_folders", count=summary.missing_folder_count)
        folder_text += f" [red]{missing_txt}[/red]"

    config_state = (
        tr(lang, "cli.status.config_present")
        if summary.config_exists
        else tr(lang, "cli.status.config_default")
    )
    llm_text = config.llm.provider
    if config.llm.model:
        llm_text += f" ({config.llm.model})"

    table.add_row(tr(lang, "cli.status.folders"), folder_text)
    table.add_row(tr(lang, "cli.status.total_docs"), str(summary.total_docs))
    table.add_row(
        tr(lang, "cli.status.details"),
        f"Indexed: {summary.indexed_docs} · Skipped: {summary.skipped_docs} · "
        f"Error: {summary.error_docs} · Pending: {summary.pending_docs}",
    )
    table.add_row(tr(lang, "cli.status.enriched"), str(summary.enriched_docs))
    table.add_row(
        tr(lang, "cli.status.last_synced"),
        _format_timestamp(summary.last_synced_at, lang),
    )
    table.add_row(
        tr(lang, "cli.status.database"),
        f"{summary.db_path} ({_format_bytes(summary.db_size_bytes)})",
    )
    if config.paths.faiss_path.exists():
        faiss_size = _format_bytes(config.paths.faiss_path.stat().st_size)
        faiss_text = f"{config.paths.faiss_path} ({faiss_size})"
    else:
        faiss_text = f"{config.paths.faiss_path} ({tr(lang, 'cli.status.not_created')})"
    table.add_row(tr(lang, "cli.status.vector_index"), faiss_text)
    table.add_row(tr(lang, "cli.status.config_file"), f"{summary.config_path} ({config_state})")
    table.add_row(tr(lang, "cli.status.llm_mode"), llm_text)
    table.add_row(tr(lang, "cli.status.language"), lang)

    _console.print(table)


@app.command("sync")
def sync_command(
    folder: Annotated[
        str | None,
        typer.Option(
            "--folder",
            "-f",
            help="Sync only a specific folder by ID or path.",
        ),
    ] = None,
    extract: Annotated[
        bool,
        typer.Option(
            "--extract/--no-extract",
            help="Extract PDF text for pending documents after computing diff.",
        ),
    ] = True,
    index: Annotated[
        bool,
        typer.Option(
            "--index/--no-index",
            help="Update FAISS vector index (ONNX CPU) after extraction.",
        ),
    ] = True,
) -> None:
    """Incrementally sync watched PDF folders with SQLite, FTS5, and FAISS."""
    config = _load_config_or_exit()
    lang = config.ui.language
    model_manager = _create_model_manager(config)

    with Database(config.paths.db_path) as db:
        if folder is None and not db.list_folders():
            _console.print(tr(lang, "common.no_folders"))
            return

        folder_id: int | None = None
        if folder is not None:
            try:
                folder_id = _resolve_folder_id(db, folder)
            except FolderNotFoundError as exc:
                _err_console.print(f"[red]✗[/red] {exc}")
                raise typer.Exit(code=1) from exc

        try:
            report = sync_folders(
                db,
                lock_path=config.paths.sync_lock_path,
                max_file_size_mb=config.indexing.max_file_size_mb,
                folder_id=folder_id,
                extract=extract,
                max_pages=config.indexing.max_pages,
                index_vectors=index,
                faiss_path=config.paths.faiss_path,
                embedder_factory=model_manager.get_embedder,
            )
        except SyncLockError as exc:
            _err_console.print(f"[yellow]![/yellow] {exc}")
            raise typer.Exit(code=1) from exc
        except FolderNotFoundError as exc:
            _err_console.print(f"[red]✗[/red] {exc}")
            raise typer.Exit(code=1) from exc
        except ModelLoadError as exc:
            _err_console.print(f"[red]✗[/red] {exc}")
            _err_console.print(tr(lang, "cli.sync.hint_no_index"))
            raise typer.Exit(code=1) from exc

    for mf in report.missing_folders:
        _err_console.print(tr(lang, "cli.sync.missing_folder", id=mf.id, path=mf.path))
    for err_path, err_msg in report.read_errors:
        _err_console.print(tr(lang, "cli.sync.read_error", path=err_path, err=err_msg))
    if report.extraction is not None:
        for err_path, err_msg in report.extraction.errors:
            _err_console.print(tr(lang, "cli.sync.extract_error", path=err_path, err=err_msg))

    scanned_text = str(len(report.scanned_folders))
    if report.missing_folders:
        missing_sfx = tr(lang, "cli.sync.missing_suffix", count=len(report.missing_folders))
        scanned_text += f" [yellow]{missing_sfx}[/yellow]"

    table = Table(title=tr(lang, "cli.sync.title"), show_header=False)
    table.add_column(tr(lang, "cli.status.col_item"), style="bold")
    table.add_column(tr(lang, "cli.status.col_value"))

    table.add_row(tr(lang, "cli.sync.scanned"), scanned_text)
    table.add_row(tr(lang, "cli.sync.added"), str(len(report.added)))
    table.add_row(tr(lang, "cli.sync.modified"), str(len(report.modified)))
    table.add_row(tr(lang, "cli.sync.renamed"), str(len(report.renamed)))
    table.add_row(tr(lang, "cli.sync.deleted"), str(len(report.deleted)))
    table.add_row(tr(lang, "cli.sync.skipped"), str(len(report.skipped)))
    table.add_row(tr(lang, "cli.sync.unchanged"), str(report.unchanged_count))
    if report.touched:
        table.add_row(tr(lang, "cli.sync.touched"), str(len(report.touched)))
    if report.read_errors:
        table.add_row(tr(lang, "cli.sync.read_errors"), str(len(report.read_errors)))
    if report.extraction is not None:
        table.add_row(tr(lang, "cli.sync.extracted"), str(report.extraction.extracted_count))
        if report.extraction.skipped_count:
            table.add_row(
                tr(lang, "cli.sync.extract_skipped"), str(report.extraction.skipped_count)
            )
        if report.extraction.error_count:
            table.add_row(tr(lang, "cli.sync.extract_errors"), str(report.extraction.error_count))
    if report.indexing is not None:
        table.add_row(
            "FAISS Vectors",
            tr(
                lang,
                "cli.sync.faiss_total",
                added=report.indexing.added_vectors,
                removed=report.indexing.removed_vectors,
                total=report.indexing.total_vectors,
            ),
        )
    table.add_row(tr(lang, "cli.sync.elapsed"), _format_duration_ms(report.duration_ms))

    _console.print(table)

    if not extract and report.pending_documents:
        _console.print(tr(lang, "cli.sync.pending_note", count=len(report.pending_documents)))


def _render_search_group(
    title: str,
    hits: tuple[SearchHit, ...],
    *,
    show_score: bool,
    lang: str,
) -> None:
    table = Table(title=title)
    if show_score:
        table.add_column(tr(lang, "cli.search.col_score"), justify="right", style="bold green")
    table.add_column(tr(lang, "cli.search.col_title"))
    table.add_column(tr(lang, "cli.search.col_authors"))
    table.add_column(tr(lang, "cli.search.col_path"), style="dim")

    for hit in hits:
        doc = hit.document
        doc_title = doc.title or doc.file_name
        title_cell = (
            f"{doc_title}\n[dim]{doc.file_name}[/dim]"
            if doc.title and doc.title != doc.file_name
            else doc_title
        )
        meta_parts: list[str] = []
        if doc.authors:
            meta_parts.append(doc.authors)
        if doc.year is not None:
            meta_parts.append(str(doc.year))
        meta_text = " · ".join(meta_parts) if meta_parts else "-"
        if show_score:
            table.add_row(f"{hit.score:.2f}", title_cell, meta_text, str(doc.file_path))
        else:
            table.add_row(title_cell, meta_text, str(doc.file_path))

    _console.print(table)


@app.command("search")
def search_command(
    query: Annotated[
        str,
        typer.Argument(help="Search query in English or Vietnamese."),
    ],
    folder: Annotated[
        str | None,
        typer.Option(
            "--folder",
            "-f",
            help="Filter results to a folder by ID or path.",
        ),
    ] = None,
    top: Annotated[
        int,
        typer.Option(
            "--top",
            "-k",
            min=1,
            help="Maximum number of results per group.",
        ),
    ] = 10,
    no_threshold: Annotated[
        bool,
        typer.Option(
            "--no-threshold",
            help="Bypass score_threshold filtering to show highest Top-K.",
        ),
    ] = False,
    name_only: Annotated[
        bool,
        typer.Option(
            "--name-only",
            help="Search only filenames/titles (does not load ONNX models).",
        ),
    ] = False,
    no_llm: Annotated[
        bool,
        typer.Option(
            "--no-llm",
            help="Disable optional LLM reranking and use local Cross-Encoder only.",
        ),
    ] = False,
) -> None:
    """Search papers by filename/title and bilingual (Vi <-> En) hybrid semantics."""
    config = _load_config_or_exit()
    lang = config.ui.language
    model_manager = _create_model_manager(config)

    with Database(config.paths.db_path) as db:
        folder_id: int | None = None
        if folder is not None:
            try:
                folder_id = _resolve_folder_id(db, folder)
            except FolderNotFoundError as exc:
                _err_console.print(f"[red]✗[/red] {exc}")
                raise typer.Exit(code=1) from exc

        searcher = HybridSearcher(db, config, model_manager=model_manager)
        try:
            response = searcher.search(
                query,
                folder_id=folder_id,
                top_k=top,
                use_threshold=not no_threshold,
                name_only=name_only,
                use_llm_rerank=not no_llm,
            )
        except ModelLoadError as exc:
            _err_console.print(f"[red]✗[/red] {exc}")
            _err_console.print(tr(lang, "cli.search.hint_name_only"))
            raise typer.Exit(code=1) from exc

        indexed_docs = db.get_status_summary(config.paths.config_path).indexed_docs

    if response.name_matches:
        _render_search_group(
            tr(lang, "cli.search.group_name"),
            response.name_matches,
            show_score=False,
            lang=lang,
        )
    if response.semantic_matches:
        _render_search_group(
            tr(lang, "cli.search.group_semantic"),
            response.semantic_matches,
            show_score=True,
            lang=lang,
        )

    if response.is_empty:
        if response.filtered_out_count > 0 and response.threshold is not None:
            _console.print(
                tr(
                    lang,
                    "cli.search.below_threshold",
                    threshold=response.threshold,
                    count=response.filtered_out_count,
                )
            )
        elif indexed_docs == 0:
            _console.print(tr(lang, "cli.search.empty_index"))
        else:
            _console.print(tr(lang, "cli.search.no_results", query=query))

    elapsed_str = _format_duration_ms(response.elapsed_ms)
    footer = f"[dim]{tr(lang, 'cli.search.elapsed', elapsed=elapsed_str)}"
    if response.llm_reranked:
        footer += " · LLM rerank"
    elif response.llm_fallback_reason:
        footer += f" · {tr(lang, 'cli.search.llm_fallback')}"
    footer += "[/dim]"
    _console.print(footer)


@app.command("similar")
def similar_command(
    target: Annotated[
        str,
        typer.Argument(help="Document ID, filename/title query, or path to a PDF file."),
    ],
    folder: Annotated[
        str | None,
        typer.Option(
            "--folder",
            "-f",
            help="Filter results to a folder by ID or path.",
        ),
    ] = None,
    top: Annotated[
        int,
        typer.Option(
            "--top",
            "-k",
            min=1,
            help="Maximum number of similar results to display.",
        ),
    ] = 10,
) -> None:
    """Find papers semantically similar to an indexed document or external PDF."""
    config = _load_config_or_exit()
    lang = config.ui.language
    model_manager = _create_model_manager(config)

    with Database(config.paths.db_path) as db:
        folder_id: int | None = None
        if folder is not None:
            try:
                folder_id = _resolve_folder_id(db, folder)
            except FolderNotFoundError as exc:
                _err_console.print(f"[red]✗[/red] {exc}")
                raise typer.Exit(code=1) from exc

        searcher = HybridSearcher(db, config, model_manager=model_manager)
        try:
            candidate_path = Path(target).expanduser()
            cleaned = target.strip()
            if candidate_path.is_file():
                response = searcher.find_similar_to_pdf(
                    candidate_path,
                    folder_id=folder_id,
                    top_k=top,
                )
            elif cleaned.isdigit() and (doc := db.get_document_by_id(int(cleaned))) is not None:
                response = searcher.find_similar(doc.id, folder_id=folder_id, top_k=top)
            else:
                matches = db.search_documents_by_name(cleaned, limit=1) if cleaned else []
                if not matches:
                    _err_console.print(
                        f"[red]✗[/red] {tr(lang, 'cli.similar.not_found', target=target)}"
                    )
                    raise typer.Exit(code=1)
                response = searcher.find_similar(
                    matches[0].document.id,
                    folder_id=folder_id,
                    top_k=top,
                )
        except (ModelLoadError, ValueError) as exc:
            _err_console.print(f"[red]✗[/red] {exc}")
            raise typer.Exit(code=1) from exc

        indexed_docs = db.get_status_summary(config.paths.config_path).indexed_docs

    if response.matches:
        _render_search_group(
            tr(lang, "cli.similar.group", source=response.source_label),
            response.matches,
            show_score=True,
            lang=lang,
        )
    elif indexed_docs == 0:
        _console.print(tr(lang, "cli.search.empty_index"))
    else:
        _console.print(tr(lang, "cli.similar.no_results", source=response.source_label))

    elapsed_str = _format_duration_ms(response.elapsed_ms)
    _console.print(f"[dim]{tr(lang, 'cli.search.elapsed', elapsed=elapsed_str)}[/dim]")


@app.command("enrich")
def enrich_command(
    folder: Annotated[
        str | None,
        typer.Option(
            "--folder",
            "-f",
            help="Only enrich documents inside a specific folder (ID or path).",
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            "-n",
            min=1,
            help="Limit the number of documents processed in this run.",
        ),
    ] = None,
    retry_errors: Annotated[
        bool,
        typer.Option(
            "--retry-errors/--no-retry-errors",
            help="Retry documents that failed LLM enrichment in previous runs.",
        ),
    ] = True,
    index: Annotated[
        bool,
        typer.Option(
            "--index/--no-index",
            help="Update FAISS vectors for newly created enrichment sections.",
        ),
    ] = True,
) -> None:
    """Run Phase 2: enrich paper metadata (summary + keywords) using an optional LLM."""
    config = _load_config_or_exit()
    lang = config.ui.language
    if not config.llm.is_enabled:
        _err_console.print(tr(lang, "cli.enrich.disabled", path=config.paths.config_path))
        raise typer.Exit(code=1)

    model_manager = _create_model_manager(config)
    with Database(config.paths.db_path) as db:
        folder_id: int | None = None
        if folder is not None:
            try:
                folder_id = _resolve_folder_id(db, folder)
            except FolderNotFoundError as exc:
                _err_console.print(f"[red]✗[/red] {exc}")
                raise typer.Exit(code=1) from exc

        try:
            with acquire_sync_lock(config.paths.sync_lock_path):
                report = enrich_pending_documents(
                    db,
                    config,
                    folder_id=folder_id,
                    limit=limit,
                    include_errors=retry_errors,
                    reindex_vectors=index,
                    embedder_factory=model_manager.get_embedder if index else None,
                )
        except SyncLockError as exc:
            _err_console.print(f"[yellow]![/yellow] {exc}")
            raise typer.Exit(code=1) from exc

    table = Table(title=tr(lang, "cli.enrich.title"), show_header=False)
    table.add_column(tr(lang, "cli.status.col_item"), style="bold")
    table.add_column(tr(lang, "cli.status.col_value"))
    table.add_row(tr(lang, "cli.enrich.enriched"), str(report.enriched))
    table.add_row(tr(lang, "cli.enrich.skipped"), str(report.skipped))
    table.add_row(tr(lang, "cli.enrich.errors"), str(report.errors))
    table.add_row(tr(lang, "cli.enrich.remaining"), str(report.remaining_pending))
    if index:
        table.add_row(tr(lang, "cli.enrich.vectors"), str(report.reindexed_vectors))
    if report.stopped_reason:
        table.add_row(tr(lang, "cli.enrich.stopped_reason"), report.stopped_reason)
    table.add_row(tr(lang, "cli.sync.elapsed"), _format_duration_ms(report.duration_ms))
    _console.print(table)


def _format_api_key_status(config: AppConfig) -> str:
    lang = config.ui.language
    if config.llm.provider in ("none", "ollama"):
        return tr(lang, "common.none_needed")
    env_name = config.llm.resolved_api_key_env
    if config.llm.resolve_api_key():
        return f"[green]{tr(lang, 'common.key_set')}[/green] ({env_name})"
    return f"[yellow]{tr(lang, 'common.key_missing')}[/yellow] ({env_name})"


@config_app.command("path")
def config_path_command() -> None:
    """Print the path to config.toml."""
    config = _load_config_or_exit()
    _console.print(str(config.paths.config_path))


@config_app.command("show")
def config_show_command() -> None:
    """Display all current settings and API key status."""
    config = _load_config_or_exit()
    lang = config.ui.language
    table = Table(title=tr(lang, "cli.config.title"))
    table.add_column(tr(lang, "cli.config.col_key"), style="bold cyan")
    table.add_column(tr(lang, "cli.config.col_value"))

    for section_name, data in (
        ("ui", config.ui.model_dump()),
        ("indexing", config.indexing.model_dump()),
        ("search", config.search.model_dump()),
        ("llm", config.llm.model_dump()),
    ):
        for key, value in data.items():
            table.add_row(f"{section_name}.{key}", str(value))

    table.add_row("llm.api_key_status", _format_api_key_status(config))
    _console.print(table)
    _console.print(tr(lang, "cli.config.file_path", path=config.paths.config_path))


@config_app.command("set")
def config_set_command(
    key: Annotated[
        str,
        typer.Argument(help="Setting key in section.field format (e.g. search.score_threshold)."),
    ],
    value: Annotated[
        str,
        typer.Argument(help="New value."),
    ],
) -> None:
    """Update a single configuration field and save to config.toml."""
    config = _load_config_or_exit()
    try:
        updated = update_config_field(config, key, value)
    except ConfigError as exc:
        _err_console.print(f"[red]✗[/red] {exc}")
        raise typer.Exit(code=1) from exc

    saved_path = save_config(updated)
    lang = updated.ui.language
    _console.print(tr(lang, "cli.config.updated", setting=key, value=value))
    _console.print(tr(lang, "cli.config.saved_at", path=saved_path))


@config_app.command("llm")
def config_llm_command(
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            "-p",
            help="LLM provider: none, gemini, openrouter, ollama.",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            "-m",
            help="LLM model name.",
        ),
    ] = None,
    rerank: Annotated[
        bool | None,
        typer.Option(
            "--rerank/--no-rerank",
            help="Enable or disable LLM reranking during search.",
        ),
    ] = None,
    timeout: Annotated[
        float | None,
        typer.Option(
            "--timeout",
            help="Timeout in seconds for LLM reranking.",
        ),
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option(
            "--base-url",
            help="Custom OpenAI-compatible base URL.",
        ),
    ] = None,
    api_key_env: Annotated[
        str | None,
        typer.Option(
            "--api-key-env",
            help="Environment variable name holding the API key.",
        ),
    ] = None,
) -> None:
    """Configure optional LLM settings interactively or via flags."""
    config = _load_config_or_exit()
    lang = config.ui.language
    interactive = provider is None

    chosen_provider = provider if provider is not None else config.llm.provider
    chosen_model = model if model is not None else config.llm.model
    chosen_rerank = rerank if rerank is not None else config.llm.rerank_enabled
    chosen_timeout = timeout if timeout is not None else config.llm.timeout_seconds
    chosen_base_url = base_url if base_url is not None else config.llm.base_url
    chosen_api_key_env = api_key_env if api_key_env is not None else config.llm.api_key_env

    if interactive:
        _console.print(tr(lang, "cli.config.llm_choose"))
        chosen_provider = typer.prompt(
            "Provider",
            default=config.llm.provider,
        ).strip().lower()
        if chosen_provider == "none":
            chosen_model = ""
        else:
            suggestions = SUGGESTED_LLM_MODELS.get(chosen_provider, ())
            if suggestions:
                _console.print(
                    tr(lang, "cli.config.llm_suggestions", models=", ".join(suggestions))
                )
            default_model = (
                config.llm.model
                if config.llm.provider == chosen_provider and config.llm.model
                else (suggestions[0] if suggestions else "")
            )
            chosen_model = typer.prompt("Model", default=default_model).strip()
            chosen_rerank = typer.confirm(
                tr(lang, "cli.config.llm_rerank_prompt"),
                default=config.llm.rerank_enabled,
            )

    try:
        llm_data = config.llm.model_dump()
        llm_data.update(
            {
                "provider": chosen_provider.strip().lower(),
                "model": "" if chosen_provider.strip().lower() == "none" else chosen_model.strip(),
                "rerank_enabled": chosen_rerank,
                "timeout_seconds": chosen_timeout,
                "base_url": chosen_base_url.strip(),
                "api_key_env": chosen_api_key_env.strip(),
            }
        )
        updated = AppConfig.model_validate(
            {
                "ui": config.ui.model_dump(),
                "indexing": config.indexing.model_dump(),
                "search": config.search.model_dump(),
                "llm": LLMConfig.model_validate(llm_data).model_dump(),
                "paths": config.paths,
            }
        )
    except ValidationError as exc:
        _err_console.print(tr(lang, "cli.config.llm_invalid", err=exc))
        raise typer.Exit(code=1) from exc

    saved_path = save_config(updated)
    summary_line = tr(lang, "cli.config.llm_saved", provider=updated.llm.provider)
    if updated.llm.model:
        summary_line += f" ({updated.llm.model})"
    _console.print(summary_line)
    rerank_state = tr(lang, "common.on") if updated.llm.rerank_enabled else tr(lang, "common.off")
    _console.print(f"  Rerank: {rerank_state}")
    _console.print(f"  API key: {_format_api_key_status(updated)}")
    _console.print(tr(lang, "cli.config.saved_at", path=saved_path))


@config_app.command("reset")
def config_reset_command(
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="Skip confirmation prompt.",
        ),
    ] = False,
) -> None:
    """Reset all settings back to defaults."""
    config = _load_config_or_exit()
    lang = config.ui.language
    if not yes and not typer.confirm(tr(lang, "cli.config.reset_confirm"), default=False):
        _console.print(tr(lang, "common.cancelled"))
        return

    default_cfg = AppConfig(paths=config.paths)
    saved_path = save_config(default_cfg)
    _console.print(tr(default_cfg.ui.language, "cli.config.reset_done", path=saved_path))
