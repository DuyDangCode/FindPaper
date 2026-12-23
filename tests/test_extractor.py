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


def test_extract_pdf_two_column_reading_order(tmp_path: Path) -> None:
    pdf_path = tmp_path / "two_col.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    # Full-width title
    page.insert_text((60, 70), "Two Column Hybrid Retrieval Paper", fontsize=18)
    # Left column
    page.insert_text(
        (50, 140),
        "Abstract\nLEFT_COL_FIRST sentence about bilingual retrieval.",
        fontsize=11,
    )
    page.insert_text(
        (50, 220),
        "1. Introduction\nLEFT_COL_SECOND paragraph with more details.",
        fontsize=11,
    )
    # Right column
    page.insert_text(
        (320, 140),
        "2. Methodology\nRIGHT_COL_FIRST paragraph on dense indexing.",
        fontsize=11,
    )
    page.insert_text(
        (320, 220),
        "Conclusion\nRIGHT_COL_SECOND concluding remarks here.",
        fontsize=11,
    )
    doc.save(pdf_path)
    doc.close()

    result = extract_pdf(pdf_path)

    assert result.is_ok
    assert result.title == "Two Column Hybrid Retrieval Paper"
    assert result.abstract is not None
    assert "LEFT_COL_FIRST" in result.abstract
    assert "RIGHT_COL_FIRST" not in result.abstract
    assert result.conclusion is not None
    assert "RIGHT_COL_SECOND" in result.conclusion

    middle = next(
        (s.content for s in result.sections if s.section_type == "middle_filtered"),
        "",
    )
    assert "LEFT_COL_SECOND" in middle
    assert "RIGHT_COL_FIRST" in middle
    assert middle.index("LEFT_COL_SECOND") < middle.index("RIGHT_COL_FIRST")


def test_extract_pdf_removes_repeating_headers_footers_and_page_numbers(tmp_path: Path) -> None:
    pdf_path = tmp_path / "headers.pdf"
    doc = pymupdf.open()
    for i in range(1, 5):
        page = doc.new_page(width=595, height=842)
        page.insert_text((50, 30), "Proceedings of FindPaper 2026", fontsize=9)
        page.insert_text((290, 810), f"Page {i} of 4", fontsize=9)
        if i == 1:
            page.insert_text((50, 110), "Clean Body Extraction Study", fontsize=18)
            page.insert_text(
                (50, 160),
                "Abstract\nThis study removes repeating headers and footers cleanly.",
                fontsize=11,
            )
        else:
            page.insert_text(
                (50, 120),
                f"Section {i}\nMeaningful body content on page {i} with enough characters.",
                fontsize=11,
            )
    doc.save(pdf_path)
    doc.close()

    result = extract_pdf(pdf_path)

    assert result.is_ok
    combined = "\n".join(s.content for s in result.sections)
    assert "Proceedings of FindPaper" not in combined
    assert "Page 1 of 4" not in combined
    assert "Page 4 of 4" not in combined


def test_extract_pdf_dehyphenates_and_strips_references_and_appendix(tmp_path: Path) -> None:
    pdf_path = tmp_path / "english_paper.pdf"
    doc = pymupdf.open()
    doc.set_metadata({"author": "Alice Nguyen, Bob Tran", "creationDate": "D:20250501120000Z"})
    page = doc.new_page(width=595, height=842)
    page.insert_text((60, 70), "Efficient Cross-Lingual Paper Search", fontsize=18)
    page.insert_text(
        (60, 130),
        "Abstract\nWe propose a multi-\nlingual retrieval system for local PDFs.",
        fontsize=11,
    )
    page.insert_text(
        (60, 210),
        "1. Introduction\nLocal search requires fast indexing and low memory.",
        fontsize=11,
    )
    page.insert_text(
        (60, 290),
        "Conclusion\nOur approach achieves sub-second latency on CPU.",
        fontsize=11,
    )
    page.insert_text(
        (60, 360),
        "References\n[1] Someone et al. Should not appear in indexed sections.",
        fontsize=11,
    )
    page.insert_text(
        (60, 420),
        "Appendix\nExtra derivation that should also be excluded.",
        fontsize=11,
    )
    doc.save(pdf_path)
    doc.close()

    result = extract_pdf(pdf_path)

    assert result.is_ok
    assert result.title == "Efficient Cross-Lingual Paper Search"
    assert result.authors == "Alice Nguyen, Bob Tran"
    assert result.year == 2025
    assert result.abstract is not None
    assert "multilingual" in result.abstract
    assert result.conclusion is not None
    assert "sub-second latency" in result.conclusion

    by_type = {s.section_type: s.content for s in result.sections}
    assert set(by_type) == {"title_meta", "abstract", "conclusion", "middle_filtered"}
    assert "Should not appear" not in "\n".join(by_type.values())
    assert "Extra derivation" not in "\n".join(by_type.values())


def test_extract_pdf_vietnamese_headings(tmp_path: Path) -> None:
    pdf_path = tmp_path / "vietnamese_paper.pdf"
    dejavu = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if not dejavu.exists():
        pytest.skip("DejaVuSans.ttf not found on system")

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_font(fontname="dejavu", fontfile=str(dejavu))
    page.insert_text(
        (60, 80),
        "Tìm kiếm tài liệu khoa học song ngữ",
        fontsize=18,
        fontname="dejavu",
    )
    page.insert_text(
        (60, 140),
        "Tóm tắt: Hệ thống hỗ trợ truy vấn tiếng Việt và tiếng Anh trên CPU.",
        fontsize=11,
        fontname="dejavu",
    )
    page.insert_text(
        (60, 210),
        "1. Giới thiệu\nKho tài liệu cá nhân thường có hàng trăm tệp PDF.",
        fontsize=11,
        fontname="dejavu",
    )
    page.insert_text(
        (60, 280),
        "Kết luận\nGiải pháp hoạt động hoàn toàn offline với độ trễ thấp.",
        fontsize=11,
        fontname="dejavu",
    )
    page.insert_text(
        (60, 350),
        "Tài liệu tham khảo\n[1] Nguyễn Văn A (2024).",
        fontsize=11,
        fontname="dejavu",
    )
    doc.save(pdf_path)
    doc.close()

    result = extract_pdf(pdf_path)

    assert result.is_ok
    assert result.title == "Tìm kiếm tài liệu khoa học song ngữ"
    assert result.abstract is not None
    assert "truy vấn tiếng Việt" in result.abstract
    assert result.conclusion is not None
    assert "hoạt động hoàn toàn offline" in result.conclusion
    assert "Nguyễn Văn A" not in "\n".join(s.content for s in result.sections)


def test_extract_pdf_fallback_head_and_tail_without_standard_headings(tmp_path: Path) -> None:
    pdf_path = tmp_path / "notes.pdf"
    long_body = " ".join(f"word{i}" for i in range(900))
    doc = pymupdf.open()
    page1 = doc.new_page(width=595, height=842)
    page1.insert_text((60, 80), "Technical Design Notes", fontsize=16)
    page1.insert_textbox(pymupdf.Rect(60, 110, 535, 780), long_body[:2800], fontsize=10)
    page2 = doc.new_page(width=595, height=842)
    page2.insert_textbox(pymupdf.Rect(60, 80, 535, 450), long_body[2800:], fontsize=10)
    page2.insert_text((60, 500), "References\n[1] Excluded ref.", fontsize=10)
    doc.save(pdf_path)
    doc.close()

    result = extract_pdf(pdf_path)

    assert result.is_ok
    assert result.abstract is None
    assert result.conclusion is None
    by_type = {s.section_type: s.content for s in result.sections}
    assert "fallback_head" in by_type
    assert "fallback_tail" in by_type
    assert "Excluded ref" not in "\n".join(by_type.values())


def test_background_sync_worker_with_extraction_processor(tmp_path: Path) -> None:
    from findpaper.db import Database
    from findpaper.extractor import make_extraction_processor
    from findpaper.sync import BackgroundSyncWorker

    papers = tmp_path / "papers"
    papers.mkdir()
    _create_text_pdf(
        papers / "good.pdf",
        [
            "Good Paper Title\nAbstract: This paper has valid extractable text.",
            "Conclusion: Everything works cleanly.",
        ],
    )
    _create_text_pdf(papers / "scan.pdf", ["", " "])
    (papers / "corrupt.pdf").write_text("not a pdf", encoding="utf-8")

    db_path = tmp_path / "findpaper.db"
    lock_path = tmp_path / "sync.lock"
    with Database(db_path) as db:
        db.add_folder(papers)

    worker = BackgroundSyncWorker(
        db_path=db_path,
        lock_path=lock_path,
        on_process_pending=make_extraction_processor(max_pages=30),
    )
    worker.start()
    bg_result = worker.wait(timeout=10.0)

    assert bg_result is not None
    assert bg_result.status == "completed"
    assert bg_result.processed_count == 3

    with Database(db_path) as db:
        docs = {d.file_name: d for d in db.list_documents()}
        assert docs["good.pdf"].index_status == "indexed"
        assert docs["scan.pdf"].index_status == "skipped"
        assert docs["scan.pdf"].skip_reason == SKIP_REASON_NO_TEXT_LAYER
        assert docs["corrupt.pdf"].index_status == "error"
        assert docs["corrupt.pdf"].skip_reason == ERROR_REASON_CORRUPT_PDF
        assert len(db.get_document_sections(docs["good.pdf"].id)) >= 2


def test_extract_pdf_elsevier_highlights_and_spaced_abstract(tmp_path: Path) -> None:
    pdf_path = tmp_path / "elsevier_paper.pdf"
    doc = pymupdf.open()

    # Page 0: Highlights cover page
    p0 = doc.new_page(width=595, height=794)
    p0.insert_text((51, 65), "Highlights", fontsize=14)
    p0.insert_text((51, 90), "Agentic RAG for Financial Document QA", fontsize=12)
    p0.insert_text((66, 130), "- Bullet one about agentic retrieval.", fontsize=10)

    # Page 1: Main title, spaced-out A R T I C L E I N F O & A B S T R A C T
    p1 = doc.new_page(width=595, height=794)
    p1.insert_text((51, 70), "Agentic RAG for Financial Document QA", fontsize=17)
    p1.insert_text((51, 105), "Alice Nguyen, Bob Tran", fontsize=11)
    p1.insert_text((51, 160), "A R T I C L E I N F O", fontsize=10)
    p1.insert_text((224, 160), "A B S T R A C T", fontsize=10)
    p1.insert_text(
        (224, 185),
        "Financial document QA demands multi-step numerical reasoning.",
        fontsize=9,
    )
    p1.insert_text((51, 185), "Keywords: RAG, Finance", fontsize=9)
    p1.insert_text((51, 410), "1. Introduction\nWe introduce FinAgent-RAG.", fontsize=10)
    p1.insert_text((306, 410), "Conclusion\nFinAgent-RAG improves accuracy.", fontsize=10)

    doc.save(pdf_path)
    doc.close()

    result = extract_pdf(pdf_path)

    assert result.is_ok
    assert result.title == "Agentic RAG for Financial Document QA"
    assert result.abstract is not None
    assert "multi-step numerical reasoning" in result.abstract
    assert result.conclusion is not None
    assert "FinAgent-RAG improves accuracy" in result.conclusion
