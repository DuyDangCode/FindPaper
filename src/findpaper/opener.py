"""Detached PDF opener using xdg-open on Ubuntu/Linux."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


class OpenPdfError(Exception):
    """Raised when a PDF file cannot be opened with the system viewer."""


def open_pdf(file_path: Path) -> None:
    """Open a PDF file with xdg-open in a detached subprocess so the TUI stays intact."""
    if not file_path.exists() or not file_path.is_file():
        raise OpenPdfError(
            f"File không tồn tại trên đĩa: {file_path}. "
            "Nhấn 'r' hoặc chạy 'findpaper sync' để đồng bộ lại."
        )

    xdg_open = shutil.which("xdg-open")
    if xdg_open is None:
        raise OpenPdfError("Không tìm thấy lệnh 'xdg-open' trên hệ thống Ubuntu/Linux.")

    try:
        subprocess.Popen(
            [xdg_open, str(file_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
    except OSError as exc:
        raise OpenPdfError(f"Không thể mở file {file_path.name}: {exc}") from exc
