from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from findpaper.extractor import (
    ERROR_REASON_CORRUPT_PDF,
    ERROR_REASON_FILE_NOT_FOUND,
    SKIP_REASON_ENCRYPTED,
    SKIP_REASON_FILE_TOO_LARGE,
    SKIP_REASON_NO_TEXT_LAYER,
    SKIP_REASON_TOO_MANY_PAGES,
    extract_pdf,
)


def _create_text_pdf(
    path: Path,
    pages_text: list[str],
    *,
    encrypt: bool = False,
) -> Path:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)

    if encrypt:
        doc.save(
            path,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw="secret",
            owner_pw="owner",
        )
    else:
        doc.save(path)
    doc.close()
    return path


def test_extract_pdf_valid_multipage_returns_ok(tmp_path: Path) -> None:
    pdf_path = _create_text_pdf(
        tmp_path / "valid_paper.pdf",
        [
            "Title of a Valid Research Paper\nAbstract: This paper studies hybrid search.",
            "Conclusion: The proposed method achieves strong bilingual retrieval results.",
        ],
    )

    result = extract_pdf(pdf_path, max_pages=30)

    assert result.is_ok
    assert not result.is_skipped
    assert not result.is_error
    assert result.status == "ok"
    assert result.total_pages == 2
    assert result.skip_reason is None
    assert result.error_reason is None


def test_extract_pdf_exact_max_pages_boundary_is_ok(tmp_path: Path) -> None:
    pdf_path = _create_text_pdf(
        tmp_path / "boundary.pdf",
        [
            "Page 1 with enough meaningful alphanumeric text for validation.",
            "Page 2 with enough meaningful alphanumeric text for validation.",
            "Page 3 with enough meaningful alphanumeric text for validation.",
        ],
    )

    result = extract_pdf(pdf_path, max_pages=3)

    assert result.is_ok
    assert result.total_pages == 3


def test_extract_pdf_exceeding_max_pages_is_skipped(tmp_path: Path) -> None:
    pdf_path = _create_text_pdf(
        tmp_path / "too_long.pdf",
        [
            "Page 1 with enough text.",
            "Page 2 with enough text.",
            "Page 3 with enough text.",
            "Page 4 with enough text.",
        ],
    )

    result = extract_pdf(pdf_path, max_pages=3)

    assert result.is_skipped
    assert result.status == "skipped"
    assert result.skip_reason == SKIP_REASON_TOO_MANY_PAGES
    assert result.total_pages == 4


def test_extract_pdf_encrypted_is_skipped(tmp_path: Path) -> None:
    pdf_path = _create_text_pdf(
        tmp_path / "encrypted.pdf",
        ["Secret content that cannot be read without a password."],
        encrypt=True,
    )

    result = extract_pdf(pdf_path)

    assert result.is_skipped
    assert result.skip_reason == SKIP_REASON_ENCRYPTED


def test_extract_pdf_blank_or_scan_without_text_layer_is_skipped(tmp_path: Path) -> None:
    pdf_path = _create_text_pdf(
        tmp_path / "scan.pdf",
        ["", "   \n  "],
    )

    result = extract_pdf(pdf_path)

    assert result.is_skipped
    assert result.skip_reason == SKIP_REASON_NO_TEXT_LAYER
    assert result.total_pages == 2


def test_extract_pdf_sparse_text_below_threshold_is_skipped(tmp_path: Path) -> None:
    pdf_path = _create_text_pdf(
        tmp_path / "sparse.pdf",
        ["123"],
    )

    result = extract_pdf(pdf_path, min_meaningful_chars=50)

    assert result.is_skipped
    assert result.skip_reason == SKIP_REASON_NO_TEXT_LAYER
    assert result.total_pages == 1


def test_extract_pdf_corrupt_bytes_returns_error(tmp_path: Path) -> None:
    corrupt_path = tmp_path / "corrupt.pdf"
    corrupt_path.write_text("not a valid pdf file at all", encoding="utf-8")

    result = extract_pdf(corrupt_path)

    assert result.is_error
    assert result.status == "error"
    assert result.error_reason == ERROR_REASON_CORRUPT_PDF
    assert result.error_message


def test_extract_pdf_missing_file_and_directory_return_error(tmp_path: Path) -> None:
    missing_result = extract_pdf(tmp_path / "does_not_exist.pdf")
    dir_result = extract_pdf(tmp_path)

    assert missing_result.is_error
    assert missing_result.error_reason == ERROR_REASON_FILE_NOT_FOUND
    assert dir_result.is_error
    assert dir_result.error_reason == ERROR_REASON_FILE_NOT_FOUND


def test_extract_pdf_exceeding_max_file_size_mb_is_skipped(tmp_path: Path) -> None:
    pdf_path = _create_text_pdf(
        tmp_path / "small.pdf",
        ["Valid text content in a small PDF file."],
    )

    result = extract_pdf(pdf_path, max_file_size_mb=0)

    assert result.is_skipped
    assert result.skip_reason == SKIP_REASON_FILE_TOO_LARGE


def test_extract_pdf_invalid_caller_args_raise_value_error(tmp_path: Path) -> None:
    pdf_path = tmp_path / "any.pdf"

    with pytest.raises(ValueError, match="max_pages"):
        extract_pdf(pdf_path, max_pages=0)

    with pytest.raises(ValueError, match="min_meaningful_chars"):
        extract_pdf(pdf_path, min_meaningful_chars=-1)
