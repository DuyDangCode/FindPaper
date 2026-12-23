"""Smart Script PDF extraction and input guardrails for FindPaper."""

from __future__ import annotations

import math
import re
import statistics
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pymupdf

from findpaper.db import Database, DocumentRecord, DocumentSectionInput

DEFAULT_MAX_PAGES = 30
DEFAULT_MIN_MEANINGFUL_CHARS = 50
DEFAULT_MAX_SECTION_CHARS = 4000
DEFAULT_MAX_MIDDLE_CHARS = 12000
DEFAULT_FALLBACK_CHUNK_CHARS = 2500

SKIP_REASON_ENCRYPTED = "encrypted"
SKIP_REASON_TOO_MANY_PAGES = "too_many_pages"
SKIP_REASON_NO_TEXT_LAYER = "no_text_layer"
SKIP_REASON_FILE_TOO_LARGE = "file_too_large"

ERROR_REASON_FILE_NOT_FOUND = "file_not_found"
ERROR_REASON_CORRUPT_PDF = "corrupt_pdf"
ERROR_REASON_EXTRACTION_FAILED = "extraction_failed"

ExtractionStatus = Literal["ok", "skipped", "error"]

_PAGE_NUM_RE = re.compile(
    r"^(?:[-–—]?\s*\d{1,4}\s*[-–—]?|(?:page|trang)\s+\d{1,4}(?:\s*(?:/|of|trên)\s*\d{1,4})?)$",
    re.IGNORECASE,
)
_DEHYPHEN_RE = re.compile(r"([A-Za-zÀ-ỹ])-\n([a-zà-ỹ])")
_YEAR_ARXIV_RE = re.compile(r"\barXiv:\s*(\d{2})\d{2}\.\d{4,5}", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_PDF_CREATION_YEAR_RE = re.compile(r"^D:(\d{4})")
_GENERIC_TITLE_RE = re.compile(r"^(?:untitled|microsoft word|document\d*)$", re.IGNORECASE)
_GENERIC_AUTHOR_RE = re.compile(r"^(?:user|admin|administrator|unknown|latex)$", re.IGNORECASE)
_NOISE_TITLE_LINE_RE = re.compile(
    r"^(?:arXiv:|preprint|proceedings|http[s]?://|www\.|doi:|©|\d+$)",
    re.IGNORECASE,
)

_HEADING_PREFIX_RE = re.compile(
    r"^(?:(?:chương|chapter|section|phần)\s+\d+(?:\.\d+)*\s*[:.\-–—]?\s*|"
    r"(?:\d+(?:\.\d+)*|[IVXLCDM]+)\s*[.)\-–—:]\s*)",
    re.IGNORECASE,
)
_NUMBERED_HEADING_RE = re.compile(
    r"^(?:[1-9]\d?(?:\.\d+)*\.?|[IVXLCDM]+\.)\s+[A-ZÀ-Ỹ]"
)

_ABSTRACT_HEADINGS = frozenset({"abstract", "tóm tắt"})
_CONCLUSION_HEADINGS = frozenset(
    {
        "conclusion",
        "conclusions",
        "concluding remarks",
        "conclusion and future work",
        "conclusions and future work",
        "discussion and conclusion",
        "discussion and conclusions",
        "kết luận",
        "kết luận và hướng phát triển",
        "kết luận và kiến nghị",
        "tổng kết",
    }
)
_CUTOFF_HEADINGS = frozenset(
    {
        "references",
        "bibliography",
        "works cited",
        "tài liệu tham khảo",
        "danh mục tài liệu tham khảo",
        "appendix",
        "appendices",
        "phụ lục",
    }
)
_OTHER_HEADINGS = frozenset(
    {
        "introduction",
        "giới thiệu",
        "background",
        "related work",
        "methodology",
        "methods",
        "experiments",
        "results",
        "discussion",
        "keywords",
        "từ khóa",
        "index terms",
        "acknowledgments",
        "acknowledgements",
        "lời cảm ơn",
        "highlights",
        "graphical abstract",
        "article info",
        "articleinfo",
    }
)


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


@dataclass(frozen=True, slots=True)
class _TextLine:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    max_font_size: float


@dataclass(frozen=True, slots=True)
class _TextBlock:
    page_index: int
    x0: float
    y0: float
    x1: float
    y1: float
    lines: tuple[_TextLine, ...]
    text: str
    max_font_size: float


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


def _normalize_line_text(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text)
    return re.sub(r"[ \t\r\f\v]+", " ", nfc).strip()


def _normalize_text(text: str) -> str:
    """Normalize Unicode to NFC, de-hyphenate line breaks, and clean excessive whitespace."""
    nfc = unicodedata.normalize("NFC", text)
    dehyphenated = _DEHYPHEN_RE.sub(r"\1\2", nfc)
    cleaned_lines = [line.rstrip() for line in dehyphenated.splitlines()]
    joined = "\n".join(cleaned_lines)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _extract_page_blocks(page: pymupdf.Page, page_index: int) -> list[_TextBlock]:
    """Extract normalized text blocks with bounding boxes and font sizes from a PDF page."""
    raw = page.get_text("dict", sort=False)
    blocks: list[_TextBlock] = []

    for raw_block in raw.get("blocks", ()):
        if raw_block.get("type") != 0:
            continue

        parsed_lines: list[_TextLine] = []
        for raw_line in raw_block.get("lines", ()):
            spans = raw_line.get("spans", ())
            if not spans:
                continue
            line_text = _normalize_line_text("".join(str(s.get("text", "")) for s in spans))
            if not line_text:
                continue
            bbox = raw_line.get("bbox", raw_block.get("bbox", (0.0, 0.0, 0.0, 0.0)))
            max_fs = max((float(s.get("size", 0.0)) for s in spans), default=0.0)
            parsed_lines.append(
                _TextLine(
                    text=line_text,
                    x0=float(bbox[0]),
                    y0=float(bbox[1]),
                    x1=float(bbox[2]),
                    y1=float(bbox[3]),
                    max_font_size=max_fs,
                )
            )

        if not parsed_lines:
            continue

        bbox = raw_block.get("bbox", (0.0, 0.0, 0.0, 0.0))
        block_text = "\n".join(line.text for line in parsed_lines)
        block_max_fs = max(line.max_font_size for line in parsed_lines)
        blocks.append(
            _TextBlock(
                page_index=page_index,
                x0=float(bbox[0]),
                y0=float(bbox[1]),
                x1=float(bbox[2]),
                y1=float(bbox[3]),
                lines=tuple(parsed_lines),
                text=block_text,
                max_font_size=block_max_fs,
            )
        )

    return blocks


def _header_footer_signature(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", text.strip().lower())
    return re.sub(r"\d+", "#", collapsed)


def _remove_headers_and_footers(
    pages_blocks: list[list[_TextBlock]],
    page_heights: list[float],
) -> list[list[_TextBlock]]:
    """Remove standalone page numbers and repeating headers/footers across pages."""
    total_pages = len(pages_blocks)
    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()

    if total_pages >= 3:
        for blocks, height in zip(pages_blocks, page_heights, strict=True):
            if height <= 0:
                continue
            seen_top: set[str] = set()
            seen_bottom: set[str] = set()
            for block in blocks:
                if len(block.text) > 160:
                    continue
                sig = _header_footer_signature(block.text)
                if not sig:
                    continue
                if block.y1 <= height * 0.10 or block.y0 <= height * 0.06:
                    seen_top.add(sig)
                if block.y0 >= height * 0.90:
                    seen_bottom.add(sig)
            top_counts.update(seen_top)
            bottom_counts.update(seen_bottom)

    min_repeat = max(2, math.ceil(total_pages * 0.5)) if total_pages >= 3 else total_pages + 1
    repeating_top = {sig for sig, cnt in top_counts.items() if cnt >= min_repeat}
    repeating_bottom = {sig for sig, cnt in bottom_counts.items() if cnt >= min_repeat}

    cleaned_pages: list[list[_TextBlock]] = []
    for blocks, height in zip(pages_blocks, page_heights, strict=True):
        kept: list[_TextBlock] = []
        for block in blocks:
            in_top_num_band = height > 0 and block.y1 <= height * 0.08
            in_bottom_band = height > 0 and block.y0 >= height * 0.90
            in_top_band = height > 0 and (block.y1 <= height * 0.10 or block.y0 <= height * 0.06)

            if (in_top_num_band or in_bottom_band) and _PAGE_NUM_RE.match(block.text.strip()):
                continue

            if total_pages >= 3 and len(block.text) <= 160:
                sig = _header_footer_signature(block.text)
                if in_top_band and sig in repeating_top:
                    continue
                if in_bottom_band and sig in repeating_bottom:
                    continue

            kept.append(block)
        cleaned_pages.append(kept)

    return cleaned_pages


def _order_page_blocks(blocks: list[_TextBlock], page_width: float) -> list[_TextBlock]:
    """Order blocks in reading order, handling both 1-column and 2-column layouts."""
    if not blocks:
        return []

    if page_width <= 0:
        return sorted(blocks, key=lambda b: (round(b.y0, 1), round(b.x0, 1)))

    mid_x = page_width / 2.0
    full_width: list[_TextBlock] = []
    left: list[_TextBlock] = []
    right: list[_TextBlock] = []

    for block in blocks:
        if block.x0 < mid_x - 0.08 * page_width and block.x1 > mid_x + 0.08 * page_width:
            full_width.append(block)
        elif block.x1 <= mid_x + 0.05 * page_width:
            left.append(block)
        elif block.x0 >= mid_x - 0.05 * page_width:
            right.append(block)
        else:
            full_width.append(block)

    is_two_col = False
    if left and right:
        left_chars = sum(len(b.text) for b in left)
        right_chars = sum(len(b.text) for b in right)
        vertical_overlap = min(b.y0 for b in right) < max(b.y1 for b in left) and min(
            b.y0 for b in left
        ) < max(b.y1 for b in right)
        is_two_col = vertical_overlap and left_chars >= 20 and right_chars >= 20

    if not is_two_col:
        return sorted(blocks, key=lambda b: (round(b.y0, 1), round(b.x0, 1)))

    full_sorted = sorted(full_width, key=lambda b: (round(b.y0, 1), round(b.x0, 1)))
    left_sorted = sorted(left, key=lambda b: (round(b.y0, 1), round(b.x0, 1)))
    right_sorted = sorted(right, key=lambda b: (round(b.y0, 1), round(b.x0, 1)))

    ordered: list[_TextBlock] = []
    used_left: set[int] = set()
    used_right: set[int] = set()

    for fw in full_sorted:
        band_left = [
            b for i, b in enumerate(left_sorted) if i not in used_left and b.y0 < fw.y0
        ]
        band_right = [
            b for i, b in enumerate(right_sorted) if i not in used_right and b.y0 < fw.y0
        ]
        for i, b in enumerate(left_sorted):
            if b.y0 < fw.y0:
                used_left.add(i)
        for i, b in enumerate(right_sorted):
            if b.y0 < fw.y0:
                used_right.add(i)
        ordered.extend(band_left)
        ordered.extend(band_right)
        ordered.append(fw)

    ordered.extend(b for i, b in enumerate(left_sorted) if i not in used_left)
    ordered.extend(b for i, b in enumerate(right_sorted) if i not in used_right)
    return ordered


def _classify_heading(line: str) -> tuple[str | None, str | None]:
    """Return (heading_kind, inline_remainder) if line is a recognized section heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return None, None

    # Check inline forms like "Abstract: ..." or the Vietnamese equivalent "Tom tat..."
    inline_match = re.match(
        r"^(?:(?:\d+(?:\.\d+)*|[IVXLCDM]+)\s*[.)\-–—:]\s*)?"
        r"([A-Za-zÀ-ỹ\s]+?)\s*[:\-–—]\s+(.+)$",
        stripped,
    )
    if inline_match:
        cand = _HEADING_PREFIX_RE.sub("", inline_match.group(1)).strip().lower()
        remainder = inline_match.group(2).strip()
        if cand in _ABSTRACT_HEADINGS:
            return "abstract", remainder
        if cand in _CONCLUSION_HEADINGS:
            return "conclusion", remainder
        if cand in _CUTOFF_HEADINGS:
            return "cutoff", remainder
        if cand in _OTHER_HEADINGS:
            return "other", remainder

    normalized = _HEADING_PREFIX_RE.sub("", stripped).strip().rstrip(":").lower()
    if re.fullmatch(r"[a-z](?:\s+[a-z]){3,}", normalized):
        normalized = re.sub(r"\s+", "", normalized)
    if normalized in _ABSTRACT_HEADINGS:
        return "abstract", None
    if normalized in _CONCLUSION_HEADINGS:
        return "conclusion", None
    if normalized in _CUTOFF_HEADINGS:
        return "cutoff", None
    if normalized in _OTHER_HEADINGS:
        return "other", None
    if _NUMBERED_HEADING_RE.match(stripped) and len(stripped.split()) <= 10:
        return "other", None

    return None, None


def _clean_filename_title(file_path: Path) -> str:
    cleaned = re.sub(r"[_\-]+", " ", file_path.stem).strip()
    return re.sub(r"\s+", " ", cleaned) or file_path.name


def _extract_metadata(
    doc: pymupdf.Document,
    ordered_pages: list[list[_TextBlock]],
    page_heights: list[float],
    file_path: Path,
) -> tuple[str | None, str | None, int | None]:
    """Extract title, authors, and publication year from page 1 and PDF metadata."""
    all_font_sizes = [
        line.max_font_size
        for blocks in ordered_pages
        for block in blocks
        for line in block.lines
        if line.max_font_size > 0
    ]
    body_font_size = statistics.median(all_font_sizes) if all_font_sizes else 11.0

    page0_blocks = ordered_pages[0] if ordered_pages else []
    page0_height = page_heights[0] if page_heights else 842.0
    upper_lines = [
        line
        for block in page0_blocks
        if block.y0 <= page0_height * 0.55
        for line in block.lines
    ]

    title: str | None = None
    title_end_y = 0.0

    candidate_title_lines = [
        line
        for line in upper_lines
        if 8 <= len(line.text) <= 300
        and not _NOISE_TITLE_LINE_RE.match(line.text)
        and _classify_heading(line.text)[0] is None
    ]
    if len(ordered_pages) > 1 and page0_blocks:
        first_line_lower = page0_blocks[0].lines[0].text.strip().lower()
        if first_line_lower in {"highlights", "graphical abstract"} or not any(
            line.max_font_size >= max(body_font_size * 1.15, 13.0)
            for line in candidate_title_lines
        ):
            page1_height = page_heights[1] if len(page_heights) > 1 else 842.0
            page1_upper = [
                line
                for block in ordered_pages[1]
                if block.y0 <= page1_height * 0.55
                for line in block.lines
                if 8 <= len(line.text) <= 300
                and not _NOISE_TITLE_LINE_RE.match(line.text)
                and _classify_heading(line.text)[0] is None
            ]
            if page1_upper:
                p0_max = max((line.max_font_size for line in candidate_title_lines), default=0.0)
                p1_max = max(line.max_font_size for line in page1_upper)
                if p1_max > p0_max:
                    candidate_title_lines = page1_upper

    if candidate_title_lines:
        max_fs = max(line.max_font_size for line in candidate_title_lines)
        if max_fs >= max(body_font_size * 1.15, 13.0):
            picked: list[_TextLine] = []
            for line in candidate_title_lines:
                if line.max_font_size >= max_fs * 0.92:
                    if picked and line.y0 - picked[-1].y1 > max_fs * 2.5:
                        break
                    picked.append(line)
                elif picked:
                    break
            if picked:
                title = " ".join(line.text for line in picked)
                title_end_y = picked[-1].y1

    pdf_meta = doc.metadata or {}
    if not title:
        meta_title = _normalize_line_text(str(pdf_meta.get("title") or ""))
        if (
            meta_title
            and not _GENERIC_TITLE_RE.match(meta_title)
            and not meta_title.lower().endswith((".pdf", ".docx", ".tex"))
        ):
            title = meta_title

    if not title and candidate_title_lines:
        title = candidate_title_lines[0].text
        title_end_y = candidate_title_lines[0].y1

    if not title:
        title = _clean_filename_title(file_path)

    authors: str | None = None
    meta_author = _normalize_line_text(str(pdf_meta.get("author") or ""))
    if meta_author and not _GENERIC_AUTHOR_RE.match(meta_author):
        authors = meta_author[:300]
    elif upper_lines:
        author_lines: list[str] = []
        for line in upper_lines:
            if line.y0 <= title_end_y:
                continue
            heading_kind, _ = _classify_heading(line.text)
            if heading_kind is not None:
                break
            if "@" in line.text or line.text.lower().startswith(("http", "university", "trường")):
                continue
            if 3 <= len(line.text) <= 120:
                author_lines.append(line.text)
            if len(author_lines) >= 2:
                break
        if author_lines:
            authors = ", ".join(author_lines)[:300]

    current_year = datetime.now(UTC).year
    year: int | None = None
    page0_text = "\n".join(block.text for block in page0_blocks)
    arxiv_match = _YEAR_ARXIV_RE.search(page0_text)
    if arxiv_match:
        cand_year = 2000 + int(arxiv_match.group(1))
        if 1950 <= cand_year <= current_year + 1:
            year = cand_year

    if year is None:
        for source in (page0_text, file_path.stem):
            for m in _YEAR_RE.finditer(source):
                cand_year = int(m.group(1))
                if 1950 <= cand_year <= current_year + 1:
                    year = cand_year
                    break
            if year is not None:
                break

    if year is None:
        creation_date = str(pdf_meta.get("creationDate") or "")
        date_match = _PDF_CREATION_YEAR_RE.match(creation_date)
        if date_match:
            cand_year = int(date_match.group(1))
            if 1950 <= cand_year <= current_year + 1:
                year = cand_year

    return title, authors, year


def _trim_word_boundary(text: str, max_chars: int, *, from_end: bool = False) -> str:
    if len(text) <= max_chars:
        return text
    if not from_end:
        sliced = text[:max_chars]
        last_space = sliced.rfind(" ")
        return sliced[:last_space].rstrip() if last_space > max_chars // 2 else sliced.rstrip()
    sliced = text[-max_chars:]
    first_space = sliced.find(" ")
    if 0 <= first_space < max_chars // 2:
        return sliced[first_space + 1 :].lstrip()
    return sliced.lstrip()


def _segment_sections(
    full_text: str,
    *,
    title: str | None,
    authors: str | None,
    year: int | None,
) -> tuple[str | None, str | None, tuple[DocumentSectionInput, ...]]:
    """Segment normalized document text into Abstract, Conclusion, middle_filtered, or fallbacks."""
    lines = full_text.splitlines()
    body_lines: list[str] = []
    for line in lines:
        kind, _ = _classify_heading(line)
        if kind == "cutoff":
            break
        body_lines.append(line)

    body_without_ref = "\n".join(body_lines).strip()

    abstract_lines: list[str] = []
    conclusion_lines: list[str] = []
    middle_lines: list[str] = []

    current_section: Literal["preamble", "abstract", "conclusion", "middle"] = "preamble"
    found_abstract = False

    for line in body_lines:
        kind, remainder = _classify_heading(line)
        if kind == "abstract" and not found_abstract:
            found_abstract = True
            current_section = "abstract"
            if remainder:
                abstract_lines.append(remainder)
            continue
        if kind == "conclusion":
            current_section = "conclusion"
            if remainder:
                conclusion_lines.append(remainder)
            continue
        if kind in ("other", "abstract"):
            current_section = "middle"
            middle_lines.append(line)
            continue

        if current_section == "abstract":
            abstract_lines.append(line)
        elif current_section == "conclusion":
            conclusion_lines.append(line)
        elif current_section == "middle":
            middle_lines.append(line)

    abstract = (
        _trim_word_boundary("\n".join(abstract_lines).strip(), DEFAULT_MAX_SECTION_CHARS)
        if abstract_lines
        else None
    )
    conclusion = (
        _trim_word_boundary("\n".join(conclusion_lines).strip(), DEFAULT_MAX_SECTION_CHARS)
        if conclusion_lines
        else None
    )

    sections: list[DocumentSectionInput] = []
    meta_parts: list[str] = []
    if title:
        meta_parts.append(f"Title: {title}")
    if authors:
        meta_parts.append(f"Authors: {authors}")
    if year is not None:
        meta_parts.append(f"Year: {year}")
    if meta_parts:
        sections.append(
            DocumentSectionInput(section_type="title_meta", content="\n".join(meta_parts))
        )

    if abstract or conclusion:
        if abstract:
            sections.append(DocumentSectionInput(section_type="abstract", content=abstract))
        if conclusion:
            sections.append(DocumentSectionInput(section_type="conclusion", content=conclusion))
        middle_text = _trim_word_boundary(
            "\n".join(middle_lines).strip(), DEFAULT_MAX_MIDDLE_CHARS
        )
        if middle_text:
            sections.append(
                DocumentSectionInput(section_type="middle_filtered", content=middle_text)
            )
    elif body_without_ref:
        if len(body_without_ref) <= DEFAULT_FALLBACK_CHUNK_CHARS:
            sections.append(
                DocumentSectionInput(section_type="fallback_head", content=body_without_ref)
            )
        else:
            head = _trim_word_boundary(body_without_ref, DEFAULT_FALLBACK_CHUNK_CHARS)
            tail_source = body_without_ref[DEFAULT_FALLBACK_CHUNK_CHARS:]
            tail = _trim_word_boundary(
                tail_source, DEFAULT_FALLBACK_CHUNK_CHARS, from_end=True
            )
            if head:
                sections.append(DocumentSectionInput(section_type="fallback_head", content=head))
            if tail:
                sections.append(DocumentSectionInput(section_type="fallback_tail", content=tail))

    return abstract, conclusion, tuple(sections)


def _extract_validated_document(doc: pymupdf.Document, file_path: Path) -> ExtractionResult:
    """Extract metadata and sections from a validated PDF document."""
    pages_blocks: list[list[_TextBlock]] = []
    page_heights: list[float] = []
    page_widths: list[float] = []

    for page_index, page in enumerate(doc):
        rect = page.rect
        page_heights.append(float(rect.height))
        page_widths.append(float(rect.width))
        pages_blocks.append(_extract_page_blocks(page, page_index))

    cleaned_pages = _remove_headers_and_footers(pages_blocks, page_heights)
    ordered_pages = [
        _order_page_blocks(blocks, width)
        for blocks, width in zip(cleaned_pages, page_widths, strict=True)
    ]

    title, authors, year = _extract_metadata(doc, ordered_pages, page_heights, file_path)
    raw_full_text = "\n\n".join(
        block.text for page_blocks in ordered_pages for block in page_blocks
    )
    normalized_text = _normalize_text(raw_full_text)
    abstract, conclusion, sections = _segment_sections(
        normalized_text,
        title=title,
        authors=authors,
        year=year,
    )

    return ExtractionResult(
        status="ok",
        total_pages=doc.page_count,
        title=title,
        authors=authors,
        year=year,
        abstract=abstract,
        conclusion=conclusion,
        sections=sections,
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


def extract_pending_document(
    db: Database,
    doc: DocumentRecord,
    *,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_file_size_mb: int | None = None,
) -> ExtractionResult:
    """Extract a pending DocumentRecord and persist its metadata/sections or status in SQLite."""
    result = extract_pdf(
        doc.file_path,
        max_pages=max_pages,
        max_file_size_mb=max_file_size_mb,
    )
    if result.is_ok:
        db.save_extraction_result(
            doc.id,
            total_pages=result.total_pages,
            title=result.title,
            authors=result.authors,
            year=result.year,
            abstract=result.abstract,
            conclusion=result.conclusion,
            sections=result.sections,
            index_status="indexed",
        )
    elif result.is_skipped:
        db.mark_document_skipped(
            doc.id,
            skip_reason=result.skip_reason or "skipped",
            total_pages=result.total_pages,
        )
    else:
        db.mark_document_error(
            doc.id,
            error_reason=result.error_reason or ERROR_REASON_EXTRACTION_FAILED,
            total_pages=result.total_pages,
        )
    return result


def make_extraction_processor(
    *,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_file_size_mb: int | None = None,
) -> Callable[[Database, DocumentRecord], None]:
    """Create a PendingDocProcessor callback for BackgroundSyncWorker."""

    def _processor(db: Database, doc: DocumentRecord) -> None:
        extract_pending_document(
            db,
            doc,
            max_pages=max_pages,
            max_file_size_mb=max_file_size_mb,
        )

    return _processor
