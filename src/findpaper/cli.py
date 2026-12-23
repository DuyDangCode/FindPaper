"""CLI entry point for FindPaper."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from findpaper import __version__
from findpaper.config import AppConfig, ConfigError, load_config
from findpaper.db import (
    Database,
    FolderAlreadyWatchedError,
    FolderNotFoundError,
    InvalidFolderError,
    NestedFolderError,
    normalize_folder_path,
)
from findpaper.enricher import enrich_pending_documents
from findpaper.models import ModelLoadError, ModelManager
from findpaper.search import HybridSearcher, SearchHit
from findpaper.sync import SyncLockError, acquire_sync_lock, sync_folders
from findpaper.tui import FindPaperApp
from findpaper.vector_store import FaissVectorStore

app = typer.Typer(
    name="findpaper",
    help="Tìm kiếm thông minh kho paper/tài liệu PDF cục bộ.",
    invoke_without_command=True,
)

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
    tui_app.run()


@app.callback()
def main(
    ctx: typer.Context,
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Hiển thị phiên bản FindPaper và thoát.",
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
            help="Tự động đồng bộ nền khi mở giao diện TUI.",
        ),
    ] = True,
) -> None:
    """Mở giao diện TUI 2 cột của FindPaper."""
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


def _format_timestamp(ts: str | None) -> str:
    if ts is None:
        return "Chưa sync"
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
        raise FolderNotFoundError(f"Không tìm thấy thư mục trong chỉ mục: {raw_str}")
    return folder.id


@app.command("add")
def add_folders(
    paths: Annotated[
        list[Path],
        typer.Argument(help="Một hoặc nhiều thư mục gốc chứa file PDF (quét đệ quy)."),
    ],
) -> None:
    """Đăng ký thư mục PDF vào chỉ mục FindPaper."""
    config = _load_config_or_exit()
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
                f"[green]✓[/green] Đã thêm [bold]#{res.folder.id}[/bold] "
                f"{res.folder.path} (phát hiện {res.pdf_count} file PDF)"
            )
            if res.absorbed_children:
                child_list = ", ".join(str(c.path) for c in res.absorbed_children)
                _console.print(f"  [cyan]↳[/cyan] Đã tự động gộp thư mục con: {child_list}")

    if added_any:
        _console.print("[dim]Chạy 'findpaper sync' để bắt đầu trích xuất và đánh chỉ mục.[/dim]")
    if had_error:
        raise typer.Exit(code=1)


@app.command("remove")
def remove_folder(
    target: Annotated[
        str,
        typer.Argument(help="ID hoặc đường dẫn thư mục cần gỡ khỏi chỉ mục."),
    ],
) -> None:
    """Gỡ thư mục khỏi chỉ mục (không xóa file PDF trên ổ đĩa)."""
    config = _load_config_or_exit()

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
        f"[green]✓[/green] Đã gỡ thư mục [bold]#{res.folder.id}[/bold] "
        f"{res.folder.path} khỏi chỉ mục ({res.removed_doc_count} tài liệu đã xóa khỏi DB)."
    )
    _console.print("[dim]Lưu ý: Các file PDF gốc trên ổ đĩa không bị xóa.[/dim]")


@app.command("folders")
def list_folders() -> None:
    """Liệt kê các thư mục PDF đang theo dõi."""
    config = _load_config_or_exit()

    with Database(config.paths.db_path) as db:
        folders = db.list_folders()

    if not folders:
        _console.print(
            "Chưa có thư mục nào được đăng ký. Dùng 'findpaper add <thư_mục>' để thêm."
        )
        return

    table = Table(title="Thư mục PDF đang theo dõi")
    table.add_column("ID", justify="right", style="bold cyan")
    table.add_column("Đường dẫn")
    table.add_column("Trạng thái")
    table.add_column("Tài liệu", justify="right")
    table.add_column("Sync gần nhất")

    for folder in folders:
        status = (
            "[green]OK[/green]"
            if folder.exists_on_disk
            else "[red]Không tồn tại[/red]"
        )
        table.add_row(
            str(folder.id),
            str(folder.path),
            status,
            f"{folder.indexed_count}/{folder.doc_count}",
            _format_timestamp(folder.last_synced_at),
        )

    _console.print(table)


@app.command("status")
def show_status() -> None:
    """Hiển thị thống kê tổng quan chỉ mục FindPaper."""
    config = _load_config_or_exit()

    with Database(config.paths.db_path) as db:
        summary = db.get_status_summary(config.paths.config_path)

    table = Table(title="Trạng thái chỉ mục FindPaper", show_header=False)
    table.add_column("Mục", style="bold")
    table.add_column("Giá trị")

    folder_text = str(summary.folder_count)
    if summary.missing_folder_count > 0:
        folder_text += f" [red]({summary.missing_folder_count} không tồn tại trên đĩa)[/red]"

    config_state = "có sẵn" if summary.config_exists else "dùng mặc định"
    llm_text = config.llm.provider
    if config.llm.model:
        llm_text += f" ({config.llm.model})"

    table.add_row("Thư mục theo dõi", folder_text)
    table.add_row("Tổng tài liệu", str(summary.total_docs))
    table.add_row(
        "Chi tiết",
        f"Indexed: {summary.indexed_docs} · Skipped: {summary.skipped_docs} · "
        f"Error: {summary.error_docs} · Pending: {summary.pending_docs}",
    )
    table.add_row("LLM Enriched", str(summary.enriched_docs))
    table.add_row("Sync gần nhất", _format_timestamp(summary.last_synced_at))
    table.add_row(
        "Cơ sở dữ liệu",
        f"{summary.db_path} ({_format_bytes(summary.db_size_bytes)})",
    )
    if config.paths.faiss_path.exists():
        faiss_size = _format_bytes(config.paths.faiss_path.stat().st_size)
        faiss_text = f"{config.paths.faiss_path} ({faiss_size})"
    else:
        faiss_text = f"{config.paths.faiss_path} (chưa tạo)"
    table.add_row("Vector index", faiss_text)
    table.add_row("Tệp cấu hình", f"{summary.config_path} ({config_state})")
    table.add_row("Chế độ LLM", llm_text)

    _console.print(table)


@app.command("sync")
def sync_command(
    folder: Annotated[
        str | None,
        typer.Option(
            "--folder",
            "-f",
            help="Chỉ đồng bộ một thư mục cụ thể theo ID hoặc đường dẫn.",
        ),
    ] = None,
    extract: Annotated[
        bool,
        typer.Option(
            "--extract/--no-extract",
            help="Trích xuất nội dung PDF cho các tài liệu pending sau khi quét diff.",
        ),
    ] = True,
    index: Annotated[
        bool,
        typer.Option(
            "--index/--no-index",
            help="Cập nhật chỉ mục vector FAISS (ONNX CPU) sau khi trích xuất.",
        ),
    ] = True,
) -> None:
    """Đồng bộ tăng dần các thư mục PDF với chỉ mục SQLite."""
    config = _load_config_or_exit()
    model_manager = _create_model_manager(config)

    with Database(config.paths.db_path) as db:
        if folder is None and not db.list_folders():
            _console.print(
                "Chưa có thư mục nào được đăng ký. Dùng 'findpaper add <thư_mục>' để thêm."
            )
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
            _err_console.print(
                "[dim]Gợi ý: Chạy 'findpaper sync --no-index' để chỉ trích xuất SQLite/FTS5.[/dim]"
            )
            raise typer.Exit(code=1) from exc

    for mf in report.missing_folders:
        _err_console.print(
            f"[yellow]![/yellow] Thư mục không tồn tại trên đĩa (bỏ qua): #{mf.id} {mf.path}"
        )
    for err_path, err_msg in report.read_errors:
        _err_console.print(f"[yellow]![/yellow] Không thể đọc file {err_path}: {err_msg}")
    if report.extraction is not None:
        for err_path, err_msg in report.extraction.errors:
            _err_console.print(f"[yellow]![/yellow] Lỗi trích xuất {err_path}: {err_msg}")

    scanned_text = str(len(report.scanned_folders))
    if report.missing_folders:
        scanned_text += f" [yellow]({len(report.missing_folders)} không tồn tại)[/yellow]"

    table = Table(title="Kết quả đồng bộ FindPaper", show_header=False)
    table.add_column("Mục", style="bold")
    table.add_column("Giá trị")

    table.add_row("Thư mục đã quét", scanned_text)
    table.add_row("Thêm mới", str(len(report.added)))
    table.add_row("Cập nhật", str(len(report.modified)))
    table.add_row("Đổi tên / Di chuyển", str(len(report.renamed)))
    table.add_row("Đã xóa", str(len(report.deleted)))
    table.add_row("Bỏ qua", str(len(report.skipped)))
    table.add_row("Không đổi", str(report.unchanged_count))
    if report.touched:
        table.add_row("Chỉ đổi mtime", str(len(report.touched)))
    if report.read_errors:
        table.add_row("Lỗi đọc file", str(len(report.read_errors)))
    if report.extraction is not None:
        table.add_row("Đã trích xuất", str(report.extraction.extracted_count))
        if report.extraction.skipped_count:
            table.add_row("Bỏ qua (trích xuất)", str(report.extraction.skipped_count))
        if report.extraction.error_count:
            table.add_row("Lỗi trích xuất", str(report.extraction.error_count))
    if report.indexing is not None:
        table.add_row(
            "Vector FAISS",
            f"+{report.indexing.added_vectors} / -{report.indexing.removed_vectors} "
            f"(tổng: {report.indexing.total_vectors})",
        )
    table.add_row("Thời gian", _format_duration_ms(report.duration_ms))

    _console.print(table)

    if not extract and report.pending_documents:
        _console.print(
            f"[dim]Có {len(report.pending_documents)} tài liệu ở trạng thái pending "
            "chờ trích xuất/đánh chỉ mục.[/dim]"
        )


def _render_search_group(title: str, hits: tuple[SearchHit, ...], *, show_score: bool) -> None:
    table = Table(title=title)
    if show_score:
        table.add_column("Điểm", justify="right", style="bold green")
    table.add_column("Tiêu đề")
    table.add_column("Tác giả / Năm")
    table.add_column("Đường dẫn", style="dim")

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
        typer.Argument(help="Từ khóa hoặc câu truy vấn tiếng Việt / tiếng Anh."),
    ],
    folder: Annotated[
        str | None,
        typer.Option(
            "--folder",
            "-f",
            help="Lọc kết quả theo ID hoặc đường dẫn thư mục.",
        ),
    ] = None,
    top: Annotated[
        int,
        typer.Option(
            "--top",
            "-k",
            min=1,
            help="Số kết quả tối đa cho mỗi nhóm.",
        ),
    ] = 10,
    no_threshold: Annotated[
        bool,
        typer.Option(
            "--no-threshold",
            help="Bỏ lọc score_threshold để xem Top-K cao nhất.",
        ),
    ] = False,
    name_only: Annotated[
        bool,
        typer.Option(
            "--name-only",
            help="Chỉ tìm nhanh theo tên file/tiêu đề (không nạp model ONNX).",
        ),
    ] = False,
    no_llm: Annotated[
        bool,
        typer.Option(
            "--no-llm",
            help="Tắt bước LLM Rerank, chỉ dùng Cross-Encoder local.",
        ),
    ] = False,
) -> None:
    """Tìm kiếm paper theo tên file và ngữ nghĩa lai Vi <-> En."""
    config = _load_config_or_exit()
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
            _err_console.print(
                "[dim]Gợi ý: Dùng '--name-only' để tìm nhanh theo tên file/tiêu đề offline.[/dim]"
            )
            raise typer.Exit(code=1) from exc

        indexed_docs = db.get_status_summary(config.paths.config_path).indexed_docs

    if response.name_matches:
        _render_search_group("Khớp tên file / tiêu đề", response.name_matches, show_score=False)
    if response.semantic_matches:
        _render_search_group("Tìm kiếm ngữ nghĩa", response.semantic_matches, show_score=True)

    if response.is_empty:
        if response.filtered_out_count > 0 and response.threshold is not None:
            _console.print(
                f"Không có kết quả vượt ngưỡng score_threshold ({response.threshold:.2f}). "
                f"Có {response.filtered_out_count} ứng viên bị lọc. "
                "Thử chạy lại với cờ [bold]--no-threshold[/bold]."
            )
        elif indexed_docs == 0:
            _console.print(
                "Chỉ mục chưa có tài liệu nào. Dùng 'findpaper add <thư_mục>' và 'findpaper sync'."
            )
        else:
            _console.print(f"Không tìm thấy tài liệu phù hợp cho: {query}")

    footer = f"[dim]Thời gian tìm kiếm: {_format_duration_ms(response.elapsed_ms)}"
    if response.llm_reranked:
        footer += " · LLM rerank"
    elif response.llm_fallback_reason:
        footer += " · Fallback local (LLM lỗi/timeout)"
    footer += "[/dim]"
    _console.print(footer)


@app.command("enrich")
def enrich_command(
    folder: Annotated[
        str | None,
        typer.Option(
            "--folder",
            "-f",
            help="Chỉ làm giàu tài liệu trong một thư mục cụ thể (ID hoặc đường dẫn).",
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            "-n",
            min=1,
            help="Giới hạn số tài liệu xử lý trong lượt chạy này.",
        ),
    ] = None,
    retry_errors: Annotated[
        bool,
        typer.Option(
            "--retry-errors/--no-retry-errors",
            help="Thử lại các tài liệu từng lỗi LLM ở phiên trước.",
        ),
    ] = True,
    index: Annotated[
        bool,
        typer.Option(
            "--index/--no-index",
            help="Cập nhật vector FAISS cho các section mới sau khi enrich.",
        ),
    ] = True,
) -> None:
    """Chạy Pha 2: làm giàu Metadata (tóm tắt + từ khóa) bằng Optional LLM."""
    config = _load_config_or_exit()
    if not config.llm.is_enabled:
        _err_console.print(
            "[red]✗[/red] LLM chưa được bật trong cấu hình. "
            "Hãy cấu hình [bold][llm][/bold] "
            "(provider = 'openrouter', 'gemini', hoặc 'ollama', model = '...') "
            f"trong {config.paths.config_path}."
        )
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

    table = Table(title="Kết quả LLM Metadata Enrichment", show_header=False)
    table.add_column("Mục", style="bold")
    table.add_column("Giá trị")
    table.add_row("Đã làm giàu", str(report.enriched))
    table.add_row("Bỏ qua", str(report.skipped))
    table.add_row("Lỗi", str(report.errors))
    table.add_row("Còn chờ", str(report.remaining_pending))
    if index:
        table.add_row("Vector FAISS mới", str(report.reindexed_vectors))
    if report.stopped_reason:
        table.add_row("Lý do dừng", report.stopped_reason)
    table.add_row("Thời gian", _format_duration_ms(report.duration_ms))
    _console.print(table)
