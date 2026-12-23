"""Phase 2 resumable LLM Metadata Enrichment & automatic FTS5/FAISS re-indexing."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, field_validator

from findpaper.config import AppConfig
from findpaper.db import Database, DocumentRecord, DocumentSectionRecord
from findpaper.llm_client import (
    LLMAuthError,
    LLMConfigError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    OpenAICompatibleLLMClient,
)
from findpaper.models import EmbeddingModel, ModelLoadError
from findpaper.sync import index_vectors_for_db

logger = logging.getLogger(__name__)

_ENRICH_SYSTEM_PROMPT = (
    "You are an academic paper metadata assistant. "
    "Given excerpts from a PDF paper (in English or Vietnamese), return a JSON object with:\n"
    '- "summary": concise 2-3 sentence summary of the problem, method, and key result '
    "(in the same language as the paper, or clear Vietnamese/English).\n"
    '- "keywords": array of 4 to 8 concise technical keywords/phrases.\n'
    "Return valid JSON only."
)


class EnrichmentPayload(BaseModel):
    summary: str
    keywords: list[str]

    @field_validator("summary")
    @classmethod
    def _validate_summary(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("summary must not be empty")
        return cleaned

    @field_validator("keywords")
    @classmethod
    def _validate_keywords(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        cleaned_list: list[str] = []
        for item in values:
            cleaned = item.strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            cleaned_list.append(cleaned)
            if len(cleaned_list) >= 12:
                break
        return cleaned_list


@dataclass(frozen=True, slots=True)
class EnrichmentProgress:
    completed: int
    total: int
    doc_id: int
    file_name: str
    status: Literal["done", "skipped", "error", "rate_limited"]


@dataclass(frozen=True, slots=True)
class EnrichmentReport:
    processed: int
    enriched: int
    skipped: int
    errors: int
    remaining_pending: int
    stopped_reason: str | None = None
    reindexed_vectors: int = 0
    duration_ms: float = 0.0


def build_enrichment_prompt(
    doc: DocumentRecord,
    sections: Sequence[DocumentSectionRecord],
    *,
    max_chars: int = 8000,
) -> str:
    """Build a compact high-signal prompt from Smart Script extracted sections."""
    by_type = {sec.section_type: sec.content.strip() for sec in sections if sec.content.strip()}
    parts: list[str] = []

    title = doc.title.strip() if doc.title else ""
    if title:
        parts.append(f"Title: {title}")
    elif doc.file_name:
        parts.append(f"File: {doc.file_name}")

    if abstract := by_type.get("abstract"):
        parts.append(f"Abstract:\n{abstract}")
    if middle := by_type.get("middle_filtered"):
        parts.append(f"Main Content:\n{middle}")
    if conclusion := by_type.get("conclusion"):
        parts.append(f"Conclusion:\n{conclusion}")

    if not abstract and not middle and not conclusion:
        if head := by_type.get("fallback_head"):
            parts.append(f"Excerpt (Start):\n{head}")
        if tail := by_type.get("fallback_tail"):
            parts.append(f"Excerpt (End):\n{tail}")

    combined = "\n\n".join(parts).strip()
    if len(combined) <= max_chars:
        return combined
    sliced = combined[:max_chars]
    last_space = sliced.rfind(" ")
    if last_space > max_chars // 2:
        return sliced[:last_space].rstrip()
    return sliced.rstrip()


def format_enrichment_section(summary: str, keywords: Sequence[str]) -> str:
    """Format LLM summary and keywords into an indexable llm_enrichment section."""
    lines = [f"Summary: {summary.strip()}"]
    if keywords:
        lines.append(f"Keywords: {', '.join(keywords)}")
    return "\n".join(lines)


def enrich_pending_documents(
    db: Database,
    config: AppConfig,
    *,
    client: OpenAICompatibleLLMClient | None = None,
    folder_id: int | None = None,
    limit: int | None = None,
    include_errors: bool = True,
    reindex_vectors: bool = True,
    embedder_factory: Callable[[], EmbeddingModel] | None = None,
    on_progress: Callable[[EnrichmentProgress], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> EnrichmentReport:
    """Run resumable Phase 2 LLM metadata enrichment and re-index updated sections."""
    start = time.perf_counter()

    if not config.llm.is_enabled:
        remaining = len(
            db.list_enrichment_candidates(folder_id=folder_id, include_errors=include_errors)
        )
        return EnrichmentReport(
            processed=0,
            enriched=0,
            skipped=0,
            errors=0,
            remaining_pending=remaining,
            stopped_reason="llm_disabled",
            duration_ms=(time.perf_counter() - start) * 1000.0,
        )

    candidates = db.list_enrichment_candidates(
        folder_id=folder_id,
        include_errors=include_errors,
        limit=limit,
    )
    total = len(candidates)
    processed = 0
    enriched = 0
    skipped = 0
    errors = 0
    stopped_reason: str | None = None

    owns_client = client is None
    llm_client = client if client is not None else OpenAICompatibleLLMClient(config.llm)

    try:
        for idx, doc in enumerate(candidates, start=1):
            if cancel_event is not None and cancel_event.is_set():
                stopped_reason = "cancelled"
                break

            sections = db.get_document_sections(doc.id)
            prompt = build_enrichment_prompt(doc, sections)
            if not prompt:
                db.mark_enrichment_status(doc.id, "skipped")
                skipped += 1
                processed += 1
                if on_progress is not None:
                    on_progress(
                        EnrichmentProgress(
                            completed=idx,
                            total=total,
                            doc_id=doc.id,
                            file_name=doc.file_name,
                            status="skipped",
                        )
                    )
                continue

            try:
                payload = llm_client.chat_json(
                    system_prompt=_ENRICH_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    response_model=EnrichmentPayload,
                    timeout=config.llm.enrich_timeout_seconds,
                    use_rate_limiter=True,
                )
            except LLMRateLimitError:
                stopped_reason = "rate_limited"
                if on_progress is not None:
                    on_progress(
                        EnrichmentProgress(
                            completed=idx,
                            total=total,
                            doc_id=doc.id,
                            file_name=doc.file_name,
                            status="rate_limited",
                        )
                    )
                break
            except LLMAuthError:
                stopped_reason = "auth_error"
                break
            except LLMConfigError:
                stopped_reason = "config_error"
                break
            except LLMTimeoutError:
                stopped_reason = "timeout"
                break
            except LLMResponseError as exc:
                logger.warning("Lỗi LLM enrich cho %s: %s", doc.file_name, exc)
                db.mark_enrichment_status(doc.id, "error")
                errors += 1
                processed += 1
                if on_progress is not None:
                    on_progress(
                        EnrichmentProgress(
                            completed=idx,
                            total=total,
                            doc_id=doc.id,
                            file_name=doc.file_name,
                            status="error",
                        )
                    )
                continue

            section_text = format_enrichment_section(payload.summary, payload.keywords)
            db.save_enrichment_result(
                doc.id,
                llm_summary=payload.summary,
                keywords=", ".join(payload.keywords),
                section_content=section_text,
            )
            enriched += 1
            processed += 1
            if on_progress is not None:
                on_progress(
                    EnrichmentProgress(
                        completed=idx,
                        total=total,
                        doc_id=doc.id,
                        file_name=doc.file_name,
                        status="done",
                    )
                )
    finally:
        if owns_client:
            llm_client.close()

    reindexed_vectors = 0
    if enriched > 0 and reindex_vectors and embedder_factory is not None:
        try:
            idx_summary = index_vectors_for_db(
                db,
                faiss_path=config.paths.faiss_path,
                embedder_factory=embedder_factory,
            )
            reindexed_vectors = idx_summary.added_vectors
        except ModelLoadError as exc:
            logger.warning("Không thể cập nhật FAISS sau LLM enrich: %s", exc)

    remaining_pending = len(
        db.list_enrichment_candidates(folder_id=folder_id, include_errors=False)
    )
    return EnrichmentReport(
        processed=processed,
        enriched=enriched,
        skipped=skipped,
        errors=errors,
        remaining_pending=remaining_pending,
        stopped_reason=stopped_reason,
        reindexed_vectors=reindexed_vectors,
        duration_ms=(time.perf_counter() - start) * 1000.0,
    )
