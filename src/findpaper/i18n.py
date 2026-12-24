"""Lightweight English/Vietnamese UI string localization for FindPaper."""

from __future__ import annotations

from typing import Literal

Language = Literal["en", "vi"]

_MESSAGES: dict[str, dict[str, str]] = {
    # Common
    "common.not_synced": {"en": "Never synced", "vi": "Chưa sync"},
    "common.none_needed": {"en": "Not required", "vi": "Không cần"},
    "common.key_set": {"en": "Configured", "vi": "Đã thiết lập"},
    "common.key_missing": {"en": "Not set", "vi": "Chưa thiết lập"},
    "common.on": {"en": "On", "vi": "Bật"},
    "common.off": {"en": "Off", "vi": "Tắt"},
    "common.ok": {"en": "OK", "vi": "OK"},
    "common.missing": {"en": "Missing", "vi": "Không tồn tại"},
    "common.cancelled": {"en": "Cancelled.", "vi": "Đã hủy."},
    "common.no_folders": {
        "en": "No folders registered yet. Run 'findpaper add <folder>' to add one.",
        "vi": "Chưa có thư mục nào được đăng ký. Dùng 'findpaper add <thư_mục>' để thêm.",
    },
    # CLI add
    "cli.add.added": {
        "en": "[green]✓[/green] Added [bold]#{id}[/bold] {path} ({count} PDF files found)",
        "vi": "[green]✓[/green] Đã thêm [bold]#{id}[/bold] {path} (phát hiện {count} file PDF)",
    },
    "cli.add.absorbed": {
        "en": "  [cyan]↳[/cyan] Automatically merged child folders: {children}",
        "vi": "  [cyan]↳[/cyan] Đã tự động gộp thư mục con: {children}",
    },
    "cli.add.hint": {
        "en": "[dim]Run 'findpaper sync' to start extraction and indexing.[/dim]",
        "vi": "[dim]Chạy 'findpaper sync' để bắt đầu trích xuất và đánh chỉ mục.[/dim]",
    },
    # CLI remove
    "cli.remove.done": {
        "en": (
            "[green]✓[/green] Removed folder [bold]#{id}[/bold] {path} "
            "from index ({count} documents removed from DB)."
        ),
        "vi": (
            "[green]✓[/green] Đã gỡ thư mục [bold]#{id}[/bold] {path} "
            "khỏi chỉ mục ({count} tài liệu đã xóa khỏi DB)."
        ),
    },
    "cli.remove.note": {
        "en": "[dim]Note: Original PDF files on disk were not deleted.[/dim]",
        "vi": "[dim]Lưu ý: Các file PDF gốc trên ổ đĩa không bị xóa.[/dim]",
    },
    # CLI folders
    "cli.folders.title": {"en": "Watched PDF Folders", "vi": "Thư mục PDF đang theo dõi"},
    "cli.folders.col_path": {"en": "Path", "vi": "Đường dẫn"},
    "cli.folders.col_status": {"en": "Status", "vi": "Trạng thái"},
    "cli.folders.col_docs": {"en": "Documents", "vi": "Tài liệu"},
    "cli.folders.col_synced": {"en": "Last Synced", "vi": "Sync gần nhất"},
    # CLI status
    "cli.status.title": {"en": "FindPaper Index Status", "vi": "Trạng thái chỉ mục FindPaper"},
    "cli.status.col_item": {"en": "Item", "vi": "Mục"},
    "cli.status.col_value": {"en": "Value", "vi": "Giá trị"},
    "cli.status.folders": {"en": "Watched folders", "vi": "Thư mục theo dõi"},
    "cli.status.missing_folders": {
        "en": "({count} missing on disk)",
        "vi": "({count} không tồn tại trên đĩa)",
    },
    "cli.status.total_docs": {"en": "Total documents", "vi": "Tổng tài liệu"},
    "cli.status.details": {"en": "Details", "vi": "Chi tiết"},
    "cli.status.enriched": {"en": "LLM Enriched", "vi": "LLM Enriched"},
    "cli.status.last_synced": {"en": "Last synced", "vi": "Sync gần nhất"},
    "cli.status.database": {"en": "Database", "vi": "Cơ sở dữ liệu"},
    "cli.status.vector_index": {"en": "Vector index", "vi": "Vector index"},
    "cli.status.not_created": {"en": "not created", "vi": "chưa tạo"},
    "cli.status.config_file": {"en": "Config file", "vi": "Tệp cấu hình"},
    "cli.status.config_present": {"en": "present", "vi": "có sẵn"},
    "cli.status.config_default": {"en": "defaults", "vi": "dùng mặc định"},
    "cli.status.llm_mode": {"en": "LLM mode", "vi": "Chế độ LLM"},
    "cli.status.language": {"en": "UI language", "vi": "Ngôn ngữ giao diện"},
    # CLI sync
    "cli.sync.title": {"en": "FindPaper Sync Summary", "vi": "Kết quả đồng bộ FindPaper"},
    "cli.sync.hint_no_index": {
        "en": "[dim]Tip: Run 'findpaper sync --no-index' to extract SQLite/FTS5 only.[/dim]",
        "vi": "[dim]Gợi ý: Chạy 'findpaper sync --no-index' để chỉ trích xuất SQLite/FTS5.[/dim]",
    },
    "cli.sync.missing_folder": {
        "en": "[yellow]![/yellow] Folder missing on disk (skipped): #{id} {path}",
        "vi": "[yellow]![/yellow] Thư mục không tồn tại trên đĩa (bỏ qua): #{id} {path}",
    },
    "cli.sync.read_error": {
        "en": "[yellow]![/yellow] Could not read file {path}: {err}",
        "vi": "[yellow]![/yellow] Không thể đọc file {path}: {err}",
    },
    "cli.sync.extract_error": {
        "en": "[yellow]![/yellow] Extraction error {path}: {err}",
        "vi": "[yellow]![/yellow] Lỗi trích xuất {path}: {err}",
    },
    "cli.sync.scanned": {"en": "Folders scanned", "vi": "Thư mục đã quét"},
    "cli.sync.missing_suffix": {"en": "({count} missing)", "vi": "({count} không tồn tại)"},
    "cli.sync.added": {"en": "Added", "vi": "Thêm mới"},
    "cli.sync.modified": {"en": "Modified", "vi": "Cập nhật"},
    "cli.sync.renamed": {"en": "Renamed / Moved", "vi": "Đổi tên / Di chuyển"},
    "cli.sync.deleted": {"en": "Deleted", "vi": "Đã xóa"},
    "cli.sync.skipped": {"en": "Skipped", "vi": "Bỏ qua"},
    "cli.sync.unchanged": {"en": "Unchanged", "vi": "Không đổi"},
    "cli.sync.touched": {"en": "mtime changed only", "vi": "Chỉ đổi mtime"},
    "cli.sync.read_errors": {"en": "Read errors", "vi": "Lỗi đọc file"},
    "cli.sync.extracted": {"en": "Extracted", "vi": "Đã trích xuất"},
    "cli.sync.extract_skipped": {"en": "Skipped (extraction)", "vi": "Bỏ qua (trích xuất)"},
    "cli.sync.extract_errors": {"en": "Extraction errors", "vi": "Lỗi trích xuất"},
    "cli.sync.faiss_total": {
        "en": "+{added} / -{removed} (total: {total})",
        "vi": "+{added} / -{removed} (tổng: {total})",
    },
    "cli.sync.elapsed": {"en": "Elapsed", "vi": "Thời gian"},
    "cli.sync.pending_note": {
        "en": "[dim]{count} documents are pending extraction/indexing.[/dim]",
        "vi": "[dim]Có {count} tài liệu ở trạng thái pending chờ trích xuất/đánh chỉ mục.[/dim]",
    },
    # CLI search
    "cli.search.col_score": {"en": "Score", "vi": "Điểm"},
    "cli.search.col_title": {"en": "Title", "vi": "Tiêu đề"},
    "cli.search.col_authors": {"en": "Authors / Year", "vi": "Tác giả / Năm"},
    "cli.search.col_path": {"en": "Path", "vi": "Đường dẫn"},
    "cli.search.group_name": {"en": "Filename / Title Matches", "vi": "Khớp tên file / tiêu đề"},
    "cli.search.group_semantic": {"en": "Semantic Matches", "vi": "Tìm kiếm ngữ nghĩa"},
    "cli.search.hint_name_only": {
        "en": (
            "[dim]Tip: Use '--name-only' for fast offline filename/title search.[/dim]"
        ),
        "vi": (
            "[dim]Gợi ý: Dùng '--name-only' để tìm nhanh theo tên file/tiêu đề offline.[/dim]"
        ),
    },
    "cli.search.below_threshold": {
        "en": (
            "No results above score_threshold ({threshold:.2f}). "
            "{count} candidates were filtered out. "
            "Try re-running with [bold]--no-threshold[/bold]."
        ),
        "vi": (
            "Không có kết quả vượt ngưỡng score_threshold ({threshold:.2f}). "
            "Có {count} ứng viên bị lọc. "
            "Thử chạy lại với cờ [bold]--no-threshold[/bold]."
        ),
    },
    "cli.search.empty_index": {
        "en": "Index has no documents yet. Run 'findpaper add <folder>' and 'findpaper sync'.",
        "vi": "Chỉ mục chưa có tài liệu nào. Dùng 'findpaper add <thư_mục>' và 'findpaper sync'.",
    },
    "cli.search.no_results": {
        "en": "No matching documents found for: {query}",
        "vi": "Không tìm thấy tài liệu phù hợp cho: {query}",
    },
    "cli.search.elapsed": {
        "en": "Search time: {elapsed}",
        "vi": "Thời gian tìm kiếm: {elapsed}",
    },
    "cli.search.llm_fallback": {
        "en": "Local fallback (LLM error/timeout)",
        "vi": "Fallback local (LLM lỗi/timeout)",
    },
    # CLI similar
    "cli.similar.group": {
        "en": "Similar to: {source}",
        "vi": "Tương tự với: {source}",
    },
    "cli.similar.not_found": {
        "en": "Could not find a matching document or PDF file for: {target}",
        "vi": "Không tìm thấy tài liệu hoặc file PDF phù hợp cho: {target}",
    },
    "cli.similar.no_results": {
        "en": "No similar documents found for: {source}",
        "vi": "Không tìm thấy tài liệu tương tự cho: {source}",
    },
    # CLI enrich
    "cli.enrich.disabled": {
        "en": (
            "[red]✗[/red] LLM is not enabled in config. "
            "Configure [bold][llm][/bold] "
            "(provider = 'openrouter', 'gemini', or 'ollama', model = '...') "
            "in {path}."
        ),
        "vi": (
            "[red]✗[/red] LLM chưa được bật trong cấu hình. "
            "Hãy cấu hình [bold][llm][/bold] "
            "(provider = 'openrouter', 'gemini', hoặc 'ollama', model = '...') "
            "trong {path}."
        ),
    },
    "cli.enrich.title": {"en": "LLM Metadata Enrichment Results", "vi": "Kết quả LLM Enrichment"},
    "cli.enrich.enriched": {"en": "Enriched", "vi": "Đã làm giàu"},
    "cli.enrich.skipped": {"en": "Skipped", "vi": "Bỏ qua"},
    "cli.enrich.errors": {"en": "Errors", "vi": "Lỗi"},
    "cli.enrich.remaining": {"en": "Remaining pending", "vi": "Còn chờ"},
    "cli.enrich.vectors": {"en": "New FAISS vectors", "vi": "Vector FAISS mới"},
    "cli.enrich.stopped_reason": {"en": "Stopped reason", "vi": "Lý do dừng"},
    # CLI config
    "cli.config.title": {"en": "FindPaper Settings", "vi": "Cài đặt FindPaper"},
    "cli.config.col_key": {"en": "Key", "vi": "Khóa"},
    "cli.config.col_value": {"en": "Value", "vi": "Giá trị"},
    "cli.config.file_path": {
        "en": "[dim]Config file: {path}[/dim]",
        "vi": "[dim]Tệp cấu hình: {path}[/dim]",
    },
    "cli.config.updated": {
        "en": "[green]✓[/green] Updated [bold]{setting}[/bold] = {value}",
        "vi": "[green]✓[/green] Đã cập nhật [bold]{setting}[/bold] = {value}",
    },
    "cli.config.saved_at": {
        "en": "[dim]Saved to: {path}[/dim]",
        "vi": "[dim]Đã lưu tại: {path}[/dim]",
    },
    "cli.config.llm_choose": {
        "en": "Choose LLM provider: [bold]none[/bold], gemini, openrouter, ollama",
        "vi": "Chọn nhà cung cấp LLM: [bold]none[/bold], gemini, openrouter, ollama",
    },
    "cli.config.llm_suggestions": {
        "en": "[dim]Suggested models: {models}[/dim]",
        "vi": "[dim]Model gợi ý: {models}[/dim]",
    },
    "cli.config.llm_rerank_prompt": {
        "en": "Enable LLM reranking during search?",
        "vi": "Bật LLM Rerank khi tìm kiếm?",
    },
    "cli.config.llm_invalid": {
        "en": "[red]✗[/red] Invalid LLM configuration: {err}",
        "vi": "[red]✗[/red] Cấu hình LLM không hợp lệ: {err}",
    },
    "cli.config.llm_saved": {
        "en": "[green]✓[/green] Saved LLM config: [bold]{provider}[/bold]",
        "vi": "[green]✓[/green] Đã lưu cấu hình LLM: [bold]{provider}[/bold]",
    },
    "cli.config.reset_confirm": {
        "en": "Reset all settings to defaults?",
        "vi": "Đặt lại toàn bộ cài đặt về mặc định?",
    },
    "cli.config.reset_done": {
        "en": "[green]✓[/green] Reset settings to defaults at: {path}",
        "vi": "[green]✓[/green] Đã đặt lại cấu hình mặc định tại: {path}",
    },
    # TUI Preview & List
    "tui.preview.file": {"en": "File", "vi": "Tệp"},
    "tui.preview.authors": {"en": "Authors", "vi": "Tác giả"},
    "tui.preview.year": {"en": "Year", "vi": "Năm"},
    "tui.preview.pages": {"en": "Pages", "vi": "Số trang"},
    "tui.preview.path": {"en": "Path", "vi": "Đường dẫn"},
    "tui.preview.summary_llm": {"en": "Summary (LLM)", "vi": "Tóm tắt (LLM)"},
    "tui.preview.keywords": {"en": "Keywords", "vi": "Từ khóa"},
    "tui.badge_name": {"en": "[Name]", "vi": "[Tên]"},
    # TUI Main
    "tui.search_placeholder": {
        "en": "Type to filter names · Enter for semantic search (Vi ↔ En)...",
        "vi": "Gõ lọc tên · Enter tìm ngữ nghĩa (Vi ↔ En)...",
    },
    "tui.status_ready": {"en": "Ready", "vi": "Sẵn sàng"},
    "tui.pane_left": {"en": "[Ctrl+H/J] Results", "vi": "[Ctrl+H/J] Kết quả"},
    "tui.pane_right": {"en": "[Ctrl+L] Preview", "vi": "[Ctrl+L] Xem trước"},
    "tui.folder_all": {"en": "All", "vi": "Tất cả"},
    "tui.threshold_on": {"en": "Threshold: {val:.2f}", "vi": "Ngưỡng: {val:.2f}"},
    "tui.threshold_off": {"en": "Threshold: Off", "vi": "Ngưỡng: Tắt"},
    "tui.empty_preview": {
        "en": "[dim]No documents to display.[/dim]",
        "vi": "[dim]Không có tài liệu nào để hiển thị.[/dim]",
    },
    "tui.empty_index": {
        "en": (
            "[dim]No indexed documents yet.\n"
            "Run 'findpaper add <folder>' and 'findpaper sync' or press 'r'.[/dim]"
        ),
        "vi": (
            "[dim]Chưa có tài liệu nào được đánh chỉ mục.\n"
            "Chạy 'findpaper add <thư_mục>' và 'findpaper sync' hoặc nhấn 'r'.[/dim]"
        ),
    },
    "tui.doc_count": {"en": "{count} docs", "vi": "{count} tài liệu"},
    "tui.name_filter": {"en": "Name filter: {count}", "vi": "Lọc tên: {count}"},
    "tui.no_name_match": {
        "en": (
            "[dim]No filename/title match for '{query}'.\n"
            "Press Enter for semantic search.[/dim]"
        ),
        "vi": (
            "[dim]Không khớp tên file/tiêu đề cho '{query}'.\n"
            "Nhấn Enter để tìm kiếm ngữ nghĩa.[/dim]"
        ),
    },
    "tui.searching": {"en": "Running semantic search...", "vi": "Đang tìm kiếm ngữ nghĩa..."},
    "tui.onnx_error_meta": {"en": "ONNX load error", "vi": "Lỗi nạp model ONNX"},
    "tui.onnx_error_status": {"en": "ONNX model error: {msg}", "vi": "Lỗi model ONNX: {msg}"},
    "tui.below_threshold": {
        "en": (
            "[yellow]No results above threshold {threshold:.2f}.[/yellow]\n"
            "{count} candidates filtered out.\n\n"
            "Press [bold]t[/bold] to disable threshold filter."
        ),
        "vi": (
            "[yellow]Không có kết quả vượt ngưỡng {threshold:.2f}.[/yellow]\n"
            "Có {count} ứng viên bị lọc.\n\n"
            "Nhấn phím [bold]t[/bold] để tắt bộ lọc ngưỡng."
        ),
    },
    "tui.results_count": {
        "en": "{count} results ({ms:.0f} ms)",
        "vi": "{count} kết quả ({ms:.0f} ms)",
    },
    "tui.opened": {"en": "Opened: {name}", "vi": "Đã mở: {name}"},
    "tui.onnx_loading": {
        "en": "Loading ONNX models into RAM...",
        "vi": "Đang nạp model ONNX vào RAM...",
    },
    "tui.onnx_ready": {"en": "ONNX ready", "vi": "ONNX sẵn sàng"},
    "tui.onnx_failed": {"en": "ONNX unavailable: {msg}", "vi": "Chưa nạp được ONNX: {msg}"},
    "tui.sync_locked": {
        "en": "Another sync process is running",
        "vi": "Sync đang chạy ở tiến trình khác",
    },
    "tui.sync_running": {"en": "Syncing in background...", "vi": "Đang đồng bộ nền..."},
    "tui.sync_done": {
        "en": "Background sync done (+{count} docs)",
        "vi": "Đồng bộ nền xong (+{count} tài liệu)",
    },
    "tui.sync_paused": {"en": "Background sync paused: {msg}", "vi": "Đồng bộ nền tạm dừng: {msg}"},
    "tui.enrich_done": {
        "en": "LLM enriched +{count} docs",
        "vi": "LLM đã làm giàu +{count} tài liệu",
    },
    "tui.enrich_429": {
        "en": "LLM paused due to rate limit (429)",
        "vi": "LLM tạm dừng do giới hạn 429",
    },
    "tui.sync_checking": {"en": "Checking sync status...", "vi": "Đang kiểm tra đồng bộ..."},
    "tui.threshold_updating": {
        "en": "Updating threshold filter...",
        "vi": "Đang cập nhật theo ngưỡng...",
    },
    "tui.folder_updating": {"en": "Filtering by folder...", "vi": "Đang lọc theo thư mục..."},
    "tui.settings_saved": {
        "en": "Saved settings ({path})",
        "vi": "Đã lưu cài đặt ({path})",
    },
    # TUI Similar
    "tui.similar_searching": {
        "en": "Finding similar papers...",
        "vi": "Đang tìm bài tương tự...",
    },
    "tui.similar_meta": {
        "en": "Similar to '{source}': {count} ({ms:.0f} ms)",
        "vi": "Tương tự '{source}': {count} ({ms:.0f} ms)",
    },
    "tui.similar_status": {
        "en": "Showing papers similar to: {source}",
        "vi": "Đang hiện các bài tương tự: {source}",
    },
    "tui.similar_empty": {
        "en": "[dim]No similar papers found for '{source}'.[/dim]",
        "vi": "[dim]Không tìm thấy bài tương tự cho '{source}'.[/dim]",
    },
    "tui.similar_no_selection": {
        "en": "Select a paper first to find similar ones",
        "vi": "Hãy chọn một bài báo trước để tìm bài tương tự",
    },
    # TUI Settings Modal
    "tui.settings.title": {"en": "FindPaper Settings", "vi": "Cài đặt FindPaper"},
    "tui.settings.hint": {
        "en": (
            "[dim]Tab / Ctrl+J/K: Move · Enter / Space: Open or Toggle · "
            "Ctrl+S: Save · Esc: Close[/dim]"
        ),
        "vi": (
            "[dim]Tab / Ctrl+J/K: Di chuyển · Enter / Space: Mở hoặc Bật/Tắt · "
            "Ctrl+S: Lưu · Esc: Đóng[/dim]"
        ),
    },
    "tui.settings.sec_ui": {"en": "Interface", "vi": "Giao diện"},
    "tui.settings.language": {"en": "Language", "vi": "Ngôn ngữ"},
    "tui.settings.sec_llm": {"en": "Optional LLM", "vi": "Optional LLM"},
    "tui.settings.provider": {"en": "Provider", "vi": "Nhà cung cấp (Provider)"},
    "tui.settings.model_hint_off": {
        "en": "[dim]LLM disabled (100% offline).[/dim]",
        "vi": "[dim]LLM đang tắt (100% offline).[/dim]",
    },
    "tui.settings.model_hint": {
        "en": "[dim]Suggested: {models}[/dim]",
        "vi": "[dim]Gợi ý: {models}[/dim]",
    },
    "tui.settings.rerank": {
        "en": "Enable LLM reranking during search",
        "vi": "Bật LLM Rerank khi tìm kiếm",
    },
    "tui.settings.timeout": {
        "en": "LLM rerank timeout (seconds)",
        "vi": "Timeout LLM Rerank (giây)",
    },
    "tui.settings.key_none": {
        "en": "[dim]API key: Not required[/dim]",
        "vi": "[dim]API key: Không cần[/dim]",
    },
    "tui.settings.key_ok": {
        "en": "[green]✓ API key found in {env}[/green]",
        "vi": "[green]✓ Đã nhận API key từ {env}[/green]",
    },
    "tui.settings.key_missing": {
        "en": "[yellow]! Environment variable {env} not set[/yellow]",
        "vi": "[yellow]! Chưa thiết lập biến môi trường {env}[/yellow]",
    },
    "tui.settings.sec_search": {"en": "Search", "vi": "Tìm kiếm (Search)"},
    "tui.settings.fuzzy_enabled": {
        "en": "Enable Fuzzy Search",
        "vi": "Bật tìm kiếm mờ (Fuzzy Search)",
    },
    "tui.settings.sec_indexing": {"en": "Indexing", "vi": "Đánh chỉ mục (Indexing)"},
    "tui.settings.btn_cancel": {"en": "Cancel (Esc)", "vi": "Hủy (Esc)"},
    "tui.settings.btn_reset": {"en": "Defaults", "vi": "Mặc định"},
    "tui.settings.btn_save": {"en": "Save (Ctrl+S)", "vi": "Lưu (Ctrl+S)"},
    "tui.settings.invalid": {"en": "Invalid value: {err}", "vi": "Giá trị không hợp lệ: {err}"},
}


def tr(lang: str, key: str, **kwargs: object) -> str:
    """Translate a UI message key for the given language ('en' or 'vi')."""
    entry = _MESSAGES.get(key)
    if entry is None:
        return key
    template = entry.get(lang) or entry.get("en") or key
    return template.format(**kwargs) if kwargs else template
