"""Optional LLM reranking with hard timeout and instant fallback to local Cross-Encoder."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field

from findpaper.config import LLMConfig
from findpaper.db import DocumentRecord
from findpaper.llm_client import LLMError, OpenAICompatibleLLMClient

logger = logging.getLogger(__name__)

_RERANK_SYSTEM_PROMPT = (
    "You are a bilingual (Vietnamese and English) academic paper reranker. "
    "Score each candidate paper's relevance to the user query on a scale from 0.0 to 1.0. "
    'Return ONLY a JSON object: {"results": [{"doc_id": <int>, "score": <float>}]}.'
)


class LLMRerankItem(BaseModel):
    doc_id: int
    score: float = Field(ge=0.0, le=1.0)


class LLMRerankPayload(BaseModel):
    results: list[LLMRerankItem]


@dataclass(frozen=True, slots=True)
class LLMRerankOutcome:
    scored_docs: tuple[tuple[DocumentRecord, float], ...]
    used_llm: bool
    fallback_reason: str | None = None


def build_compact_candidate_summary(
    doc: DocumentRecord,
    *,
    max_abstract_chars: int = 350,
) -> dict[str, object]:
    """Build a compact JSON-serializable candidate summary for LLM reranking."""
    summary_source = doc.llm_summary or doc.abstract or ""
    summary = summary_source.strip()
    if len(summary) > max_abstract_chars:
        summary = summary[:max_abstract_chars].rstrip() + "..."

    item: dict[str, object] = {
        "doc_id": doc.id,
        "title": doc.title.strip() if doc.title else doc.file_name,
    }
    if doc.year is not None:
        item["year"] = doc.year
    if summary:
        item["summary"] = summary
    if doc.keywords:
        item["keywords"] = doc.keywords
    return item


class LLMReranker:
    """Reranks top Cross-Encoder candidates via LLM with instant local fallback."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        client: OpenAICompatibleLLMClient | None = None,
    ) -> None:
        self.config = config
        self._client = client

    def rerank(
        self,
        query: str,
        candidates: Sequence[tuple[DocumentRecord, float]],
    ) -> LLMRerankOutcome:
        if (
            not self.config.is_enabled
            or not self.config.rerank_enabled
            or len(candidates) <= 1
        ):
            return LLMRerankOutcome(scored_docs=tuple(candidates), used_llm=False)

        top_k = self.config.rerank_top_k
        head = list(candidates[:top_k])
        tail = list(candidates[top_k:])

        compact_candidates = [build_compact_candidate_summary(doc) for doc, _ in head]
        user_prompt = json.dumps(
            {"query": query, "candidates": compact_candidates},
            ensure_ascii=False,
        )

        owns_client = self._client is None
        llm_client = (
            self._client if self._client is not None else OpenAICompatibleLLMClient(self.config)
        )
        try:
            payload = llm_client.chat_json(
                system_prompt=_RERANK_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                response_model=LLMRerankPayload,
                timeout=self.config.timeout_seconds,
                use_rate_limiter=False,
            )
        except LLMError as exc:
            logger.warning("LLM rerank fallback về local Cross-Encoder: %s", exc)
            return LLMRerankOutcome(
                scored_docs=tuple(candidates),
                used_llm=False,
                fallback_reason=str(exc),
            )
        finally:
            if owns_client:
                llm_client.close()

        valid_ids = {doc.id for doc, _ in head}
        llm_scores: dict[int, float] = {}
        for item in payload.results:
            if item.doc_id in valid_ids and item.doc_id not in llm_scores:
                llm_scores[item.doc_id] = float(item.score)

        if not llm_scores:
            return LLMRerankOutcome(
                scored_docs=tuple(candidates),
                used_llm=False,
                fallback_reason="empty_llm_rerank",
            )

        reranked_head = sorted(
            ((doc, llm_scores.get(doc.id, orig_score), orig_score) for doc, orig_score in head),
            key=lambda item: (-item[1], -item[2], item[0].file_name.lower()),
        )
        final_docs = [(doc, score) for doc, score, _ in reranked_head] + tail
        return LLMRerankOutcome(scored_docs=tuple(final_docs), used_llm=True)
