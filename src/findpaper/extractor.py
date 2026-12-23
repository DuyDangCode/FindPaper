"""Smart Script PDF extraction and input guardrails for FindPaper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pymupdf

from findpaper.db import DocumentSectionInput

DEFAULT_MAX_PAGES = 30
DEFAULT_MIN_MEANINGFUL_CHARS = 50

SKIP_REASON_ENCRYPTED = "encrypted"
SKIP_REASON_TOO_MANY_PAGES = "too_many_pages"
SKIP_REASON_NO_TEXT_LAYER = "no_text_layer"
SKIP_REASON_FILE_TOO_LARGE = "file_too_large"

ERROR_REASON_FILE_NOT_FOUND = "file_not_found"
ERROR_REASON_CORRUPT_PDF = "corrupt_pdf"

ExtractionStatus = Literal["ok", "skipped", "error"]


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Result of running Smart Script extraction on a single PDF file."""

    status: ExtractionStatus
    total_pages: int | None = None
    title: str | None = None
    authors: str | None = None
    year: int | None = None
    abstract: str | None = None
    conclusion: str | None = None
    sections: tuple[DocumentSectionInput, ...] = ()
    skip_reason: str | None = None
    error_reason: str | None = None
    error_message: str | None = None

    @property
    def is_ok(self) -> bool:
        return self.status == "ok"

    @property
    def is_skipped(self) -> bool:
        return self.status == "skipped"

    @property
    def is_error(self) -> bool:
        return self.status == "error"


def _count_meaningful_chars(text: str) -> int:
    """Count alphanumeric characters to distinguish real text from whitespace/noise."""
    return sum(1 for ch in text if ch.isalnum())


def _has_sufficient_text_layer(doc: pymupdf.Document, min_meaningful_chars: int) -> bool:
    """Return True if the document contains at least min_meaningful_chars alphanumeric chars."""
    if min_meaningful_chars <= 0:
        return True

    total = 0
    for page in doc:
        total += _count_meaningful_chars(page.get_text("text"))
        if total >= min_meaningful_chars:
            return True
    return False


def _extract_validated_document(doc: pymupdf.Document, file_path: Path) -> ExtractionResult:
    """Extract metadata and sections from a validated PDF document."""
    del file_path
    return ExtractionResult(
        status="ok",
        total_pages=doc.page_count,
    )


def extract_pdf(
    file_path: Path,
    *,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_file_size_mb: int | None = None,
    min_meaningful_chars: int = DEFAULT_MIN_MEANINGFUL_CHARS,
) -> ExtractionResult:
    """Validate and extract a PDF file without raising on corrupt, encrypted, or scan PDFs."""
    if max_pages < 1:
        raise ValueError(f"max_pages must be >= 1, got {max_pages}")
    if min_meaningful_chars < 0:
        raise ValueError(f"min_meaningful_chars must be >= 0, got {min_meaningful_chars}")

    if not file_path.exists() or not file_path.is_file():
        return ExtractionResult(
            status="error",
            error_reason=ERROR_REASON_FILE_NOT_FOUND,
            error_message=f"File không tồn tại hoặc không phải tệp: {file_path}",
        )

    if max_file_size_mb is not None:
        try:
            file_size = file_path.stat().st_size
        except OSError as exc:
            return ExtractionResult(
                status="error",
                error_reason=ERROR_REASON_FILE_NOT_FOUND,
                error_message=str(exc),
            )
        if file_size > max_file_size_mb * 1024 * 1024:
            return ExtractionResult(
                status="skipped",
                skip_reason=SKIP_REASON_FILE_TOO_LARGE,
            )

    try:
        with pymupdf.open(file_path, filetype="pdf") as doc:
            if doc.needs_pass:
                return ExtractionResult(
                    status="skipped",
                    skip_reason=SKIP_REASON_ENCRYPTED,
                )

            total_pages = doc.page_count
            if total_pages == 0:
                return ExtractionResult(
                    status="skipped",
                    total_pages=0,
                    skip_reason=SKIP_REASON_NO_TEXT_LAYER,
                )

            if total_pages > max_pages:
                return ExtractionResult(
                    status="skipped",
                    total_pages=total_pages,
                    skip_reason=SKIP_REASON_TOO_MANY_PAGES,
                )

            if not _has_sufficient_text_layer(doc, min_meaningful_chars):
                return ExtractionResult(
                    status="skipped",
                    total_pages=total_pages,
                    skip_reason=SKIP_REASON_NO_TEXT_LAYER,
                )

            return _extract_validated_document(doc, file_path)
    except (pymupdf.FileDataError, RuntimeError, OSError, ValueError) as exc:
        return ExtractionResult(
            status="error",
            error_reason=ERROR_REASON_CORRUPT_PDF,
            error_message=str(exc),
        )
