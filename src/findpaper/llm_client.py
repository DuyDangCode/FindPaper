"""OpenAI-compatible async/sync LLM HTTP client with rate limiting for OpenRouter & Ollama."""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from findpaper.config import LLMConfig

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


class LLMError(Exception):
    """Base exception for optional LLM client errors."""


class LLMConfigError(LLMError):
    """Raised when LLM provider/model/API key configuration is invalid."""


class LLMAuthError(LLMError):
    """Raised on HTTP 401/403 authentication failures."""


class LLMRateLimitError(LLMError):
    """Raised on HTTP 429 rate-limit responses."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class LLMTimeoutError(LLMError):
    """Raised when an LLM request exceeds the configured timeout."""


class LLMResponseError(LLMError):
    """Raised when an LLM endpoint returns an unexpected HTTP or JSON payload."""


class RateLimiter:
    """Thread-safe minimum-interval rate limiter for free-tier APIs."""

    def __init__(
        self,
        requests_per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if requests_per_minute < 1:
            raise ValueError("requests_per_minute must be >= 1")
        self._min_interval = 60.0 / float(requests_per_minute)
        self._clock = clock
        self._sleeper = sleeper
        self._lock = threading.Lock()
        self._last_request_at: float | None = None

    def acquire(self) -> None:
        with self._lock:
            now = self._clock()
            if self._last_request_at is not None:
                elapsed = now - self._last_request_at
                wait_seconds = self._min_interval - elapsed
                if wait_seconds > 0:
                    self._sleeper(wait_seconds)
                    now = self._clock()
            self._last_request_at = now


def _extract_json_text(raw: str) -> str:
    stripped = raw.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        parsed = float(header_value.strip())
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


class OpenAICompatibleLLMClient:
    """Minimal OpenAI-compatible `/chat/completions` client for OpenRouter and Ollama."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self.config = config
        self._client = httpx.Client(transport=transport)
        if rate_limiter is not None:
            self._rate_limiter: RateLimiter | None = rate_limiter
        elif config.provider in ("openrouter", "gemini"):
            self._rate_limiter = RateLimiter(config.enrich_requests_per_minute)
        else:
            self._rate_limiter = None

    def __enter__(self) -> OpenAICompatibleLLMClient:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def chat_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        timeout: float | None = None,
        temperature: float = 0.0,
        use_rate_limiter: bool = False,
    ) -> T:
        if not self.config.is_enabled or not self.config.resolved_base_url:
            raise LLMConfigError("LLM chưa được bật hoặc thiếu model trong cấu hình.")

        api_key = self.config.resolve_api_key()
        if self.config.provider in ("openrouter", "gemini") and not api_key:
            raise LLMConfigError(
                f"Thiếu API key trong biến môi trường {self.config.resolved_api_key_env}"
            )

        if use_rate_limiter and self._rate_limiter is not None:
            self._rate_limiter.acquire()

        use_vertex_express = (
            self.config.provider == "gemini"
            and not self.config.base_url.strip()
            and api_key is not None
            and api_key.startswith("AQ.")
        )

        if use_vertex_express:
            url = (
                "https://aiplatform.googleapis.com/v1/publishers/google/models/"
                f"{self.config.model}:generateContent"
            )
            headers: dict[str, str] = {
                "Content-Type": "application/json",
                "x-goog-api-key": api_key or "",
            }
            payload: dict[str, object] = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": temperature,
                    "responseMimeType": "application/json",
                },
            }
        else:
            url = f"{self.config.resolved_base_url}/chat/completions"
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            if self.config.provider == "openrouter":
                headers["X-Title"] = "FindPaper"
            payload = {
                "model": self.config.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "response_format": {"type": "json_object"},
            }

        effective_timeout = timeout if timeout is not None else self.config.timeout_seconds

        try:
            response = self._client.post(
                url,
                headers=headers,
                json=payload,
                timeout=effective_timeout,
            )
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"LLM request timeout sau {effective_timeout:.1f}s") from exc
        except httpx.HTTPError as exc:
            raise LLMResponseError(f"Lỗi kết nối LLM: {exc}") from exc

        if response.status_code in (401, 403):
            raise LLMAuthError(f"Lỗi xác thực LLM (HTTP {response.status_code})")
        if response.status_code == 429:
            retry_after = _parse_retry_after(response.headers.get("Retry-After"))
            raise LLMRateLimitError(
                "LLM vượt giới hạn tốc độ (HTTP 429)",
                retry_after=retry_after,
            )
        if response.status_code >= 400:
            raise LLMResponseError(f"LLM trả về lỗi HTTP {response.status_code}")

        try:
            body = response.json()
            if use_vertex_express:
                raw_content = body["candidates"][0]["content"]["parts"][0]["text"]
            else:
                raw_content = body["choices"][0]["message"]["content"]
            if not isinstance(raw_content, str):
                raise TypeError("message.content is not a string")
            parsed_json = json.loads(_extract_json_text(raw_content))
            return response_model.model_validate(parsed_json)
        except (
            KeyError,
            IndexError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
            ValidationError,
        ) as exc:
            raise LLMResponseError(f"LLM trả về JSON không hợp lệ: {exc}") from exc
