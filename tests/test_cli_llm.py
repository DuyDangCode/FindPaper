from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from findpaper.cli import app
from findpaper.config import AppConfig, AppPaths, LLMConfig
from findpaper.enricher import EnrichmentReport

runner = CliRunner()


def test_cli_enrich_exits_when_llm_disabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    result = runner.invoke(app, ["enrich"])
    assert result.exit_code == 1
    assert "LLM chưa được bật" in result.output


def test_cli_enrich_runs_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = AppPaths(
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
    )
    paths.ensure_dirs()
    cfg = AppConfig(paths=paths, llm=LLMConfig(provider="ollama", model="qwen2.5:7b"))

    monkeypatch.setattr("findpaper.cli._load_config_or_exit", lambda: cfg)
    monkeypatch.setattr(
        "findpaper.cli.enrich_pending_documents",
        lambda *args, **kwargs: EnrichmentReport(
            processed=2,
            enriched=2,
            skipped=0,
            errors=0,
            remaining_pending=0,
            reindexed_vectors=2,
            duration_ms=12.5,
        ),
    )

    result = runner.invoke(app, ["enrich", "--limit", "2"])
    assert result.exit_code == 0
    assert "Đã làm giàu" in result.output
    assert "Vector FAISS mới" in result.output
