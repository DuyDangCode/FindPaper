from __future__ import annotations

import json

import httpx
import pytest
from pydantic import BaseModel

from findpaper.config import LLMConfig
from findpaper.llm_client import (
    LLMAuthError,
    LLMConfigError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    OpenAICompatibleLLMClient,
    RateLimiter,
)


class _SampleOutput(BaseModel):
    answer: str
    score: float


def test_rate_limiter_enforces_spacing() -> None:
    now = 100.0
    slept: list[float] = []

    def fake_clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        slept.append(seconds)
        now += seconds

    limiter = RateLimiter(12, clock=fake_clock, sleeper=fake_sleep)
    limiter.acquire()
    limiter.acquire()
    assert slept == [pytest.approx(5.0)]


def test_llm_client_openrouter_success_and_fenced_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-token")
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["title"] = request.headers.get("X-Title")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '```json\n{"answer": "ok", "score": 0.9}\n```'
                        }
                    }
                ]
            },
        )

    cfg = LLMConfig(provider="openrouter", model="test/model:free")
    with OpenAICompatibleLLMClient(cfg, transport=httpx.MockTransport(handler)) as client:
        res = client.chat_json(
            system_prompt="sys",
            user_prompt="usr",
            response_model=_SampleOutput,
        )

    assert res.answer == "ok"
    assert res.score == pytest.approx(0.9)
    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["auth"] == "Bearer secret-token"
    assert captured["title"] == "FindPaper"


def test_llm_client_missing_api_key_raises_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cfg = LLMConfig(provider="openrouter", model="test/model:free")
    with OpenAICompatibleLLMClient(cfg) as client, pytest.raises(LLMConfigError):
        client.chat_json(system_prompt="s", user_prompt="u", response_model=_SampleOutput)


@pytest.mark.parametrize(
    ("status_code", "headers", "exc_type"),
    [
        (401, {}, LLMAuthError),
        (429, {"Retry-After": "12"}, LLMRateLimitError),
        (500, {}, LLMResponseError),
    ],
)
def test_llm_client_http_errors(
    status_code: int,
    headers: dict[str, str],
    exc_type: type[Exception],
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, headers=headers, json={"error": "fail"})

    cfg = LLMConfig(provider="ollama", model="qwen2.5:7b")
    with OpenAICompatibleLLMClient(cfg, transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(exc_type) as exc_info:
            client.chat_json(system_prompt="s", user_prompt="u", response_model=_SampleOutput)
        if status_code == 429:
            assert isinstance(exc_info.value, LLMRateLimitError)
            assert exc_info.value.retry_after == 12.0


def test_llm_client_timeout_raises_timeout_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    cfg = LLMConfig(provider="ollama", model="qwen2.5:7b", timeout_seconds=1.5)
    with (
        OpenAICompatibleLLMClient(cfg, transport=httpx.MockTransport(handler)) as client,
        pytest.raises(LLMTimeoutError),
    ):
        client.chat_json(system_prompt="s", user_prompt="u", response_model=_SampleOutput)


def test_llm_client_gemini_endpoint_and_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cfg = LLMConfig(provider="gemini", model="gemini-2.5-flash")
    with OpenAICompatibleLLMClient(cfg) as client, pytest.raises(LLMConfigError):
        client.chat_json(system_prompt="s", user_prompt="u", response_model=_SampleOutput)

    monkeypatch.setenv("GEMINI_API_KEY", "gem-secret")
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"answer": "ok", "score": 0.8}'}}]},
        )

    with OpenAICompatibleLLMClient(cfg, transport=httpx.MockTransport(handler)) as client:
        res = client.chat_json(system_prompt="s", user_prompt="u", response_model=_SampleOutput)

    assert res.answer == "ok"
    assert (
        captured["url"]
        == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )
    assert captured["auth"] == "Bearer gem-secret"


def test_llm_client_gemini_vertex_express_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.fake-express-key")
    cfg = LLMConfig(provider="gemini", model="gemini-2.5-flash")
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["goog_key"] = request.headers.get("x-goog-api-key")
        captured["auth"] = request.headers.get("Authorization")
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": '{"answer": "ok", "score": 0.9}'}]}}
                ]
            },
        )

    with OpenAICompatibleLLMClient(cfg, transport=httpx.MockTransport(handler)) as client:
        res = client.chat_json(system_prompt="s", user_prompt="u", response_model=_SampleOutput)

    assert res.answer == "ok"
    assert res.score == pytest.approx(0.9)
    assert (
        captured["url"]
        == "https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.5-flash:generateContent"
    )
    assert captured["goog_key"] == "AQ.fake-express-key"
    assert captured["auth"] is None
