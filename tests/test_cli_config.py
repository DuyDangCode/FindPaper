from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from findpaper.cli import app
from findpaper.config import load_config

runner = CliRunner()


def _set_xdg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


def test_cli_config_path_set_show_reset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _set_xdg(monkeypatch, tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "never-print-this-secret")

    path_res = runner.invoke(app, ["config", "path"])
    assert path_res.exit_code == 0
    assert "config.toml" in path_res.output

    set_res = runner.invoke(app, ["config", "set", "search.score_threshold", "0.42"])
    assert set_res.exit_code == 0
    assert load_config().search.score_threshold == pytest.approx(0.42)

    bad_res = runner.invoke(app, ["config", "set", "search.score_threshold", "2.0"])
    assert bad_res.exit_code == 1

    llm_res = runner.invoke(
        app,
        ["config", "llm", "--provider", "gemini", "--model", "gemini-2.5-flash", "--no-rerank"],
    )
    assert llm_res.exit_code == 0
    cfg = load_config()
    assert cfg.llm.provider == "gemini"
    assert cfg.llm.model == "gemini-2.5-flash"
    assert cfg.llm.rerank_enabled is False

    show_res = runner.invoke(app, ["config", "show"])
    assert show_res.exit_code == 0
    assert "gemini-2.5-flash" in show_res.output
    assert "Configured" in show_res.output
    assert "never-print-this-secret" not in show_res.output

    vi_res = runner.invoke(app, ["config", "set", "ui.language", "vi"])
    assert vi_res.exit_code == 0
    vi_show = runner.invoke(app, ["config", "show"])
    assert "Đã thiết lập" in vi_show.output

    reset_res = runner.invoke(app, ["config", "reset", "--yes"])
    assert reset_res.exit_code == 0
    reset_cfg = load_config()
    assert reset_cfg.ui.language == "en"
    assert reset_cfg.search.score_threshold == 0.35
    assert reset_cfg.llm.provider == "none"
