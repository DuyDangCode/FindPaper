from __future__ import annotations

from pathlib import Path

import pytest

from findpaper.config import AppPaths, ConfigError, load_config


def _clear_xdg_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(var, raising=False)


def test_app_paths_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_xdg_env(monkeypatch)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    paths = AppPaths.from_env()

    assert paths.config_dir == tmp_path / ".config" / "findpaper"
    assert paths.data_dir == tmp_path / ".local" / "share" / "findpaper"
    assert paths.cache_dir == tmp_path / ".cache" / "findpaper"
    assert paths.config_path == tmp_path / ".config" / "findpaper" / "config.toml"
    assert paths.db_path == tmp_path / ".local" / "share" / "findpaper" / "findpaper.db"
    assert paths.faiss_path == tmp_path / ".local" / "share" / "findpaper" / "vectors.faiss"
    assert paths.sync_lock_path == tmp_path / ".local" / "share" / "findpaper" / "sync.lock"
    assert paths.models_cache_dir == tmp_path / ".cache" / "findpaper" / "models"


def test_app_paths_xdg_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = tmp_path / "custom_cfg"
    data = tmp_path / "custom_data"
    cache = tmp_path / "custom_cache"

    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg))
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))

    paths = AppPaths.from_env()

    assert paths.config_dir == cfg / "findpaper"
    assert paths.data_dir == data / "findpaper"
    assert paths.cache_dir == cache / "findpaper"


def test_app_paths_ignores_relative_or_empty_xdg(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", "relative/path")
    monkeypatch.setenv("XDG_DATA_HOME", "   ")
    monkeypatch.setenv("XDG_CACHE_HOME", "")

    paths = AppPaths.from_env()

    assert paths.config_dir == tmp_path / ".config" / "findpaper"
    assert paths.data_dir == tmp_path / ".local" / "share" / "findpaper"
    assert paths.cache_dir == tmp_path / ".cache" / "findpaper"


def test_app_paths_ensure_dirs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_xdg_env(monkeypatch)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    paths = AppPaths.from_env()
    paths.ensure_dirs()

    assert paths.config_dir.is_dir()
    assert paths.data_dir.is_dir()
    assert paths.models_cache_dir.is_dir()


def test_load_config_defaults_when_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_xdg_env(monkeypatch)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    config = load_config()

    assert config.indexing.max_pages == 30
    assert config.indexing.max_file_size_mb == 50
    assert config.search.score_threshold == 0.35
    assert config.search.rerank_top_k == 30
    assert config.llm.provider == "none"
    assert config.llm.api_key_env == "OPENROUTER_API_KEY"
    assert config.llm.timeout_seconds == 4.0


def test_load_config_merges_partial_toml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_xdg_env(monkeypatch)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        '[indexing]\nmax_pages = 45\n\n[llm]\nprovider = "ollama"\nmodel = "qwen2.5:7b"\n',
        encoding="utf-8",
    )

    config = load_config(cfg_file)

    assert config.indexing.max_pages == 45
    assert config.indexing.max_file_size_mb == 50
    assert config.search.score_threshold == 0.35
    assert config.llm.provider == "ollama"
    assert config.llm.model == "qwen2.5:7b"


def test_load_config_invalid_toml_syntax(tmp_path: Path) -> None:
    cfg_file = tmp_path / "broken.toml"
    cfg_file.write_text("[indexing\nmax_pages = 30\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="Lỗi cú pháp TOML"):
        load_config(cfg_file)


@pytest.mark.parametrize(
    "toml_content",
    [
        "[indexing]\nmax_pages = 0\n",
        '[llm]\nprovider = "invalid_provider"\n',
        "[unknown_section]\nfoo = 1\n",
        '[paths]\nconfig_dir = "/tmp"\n',
    ],
)
def test_load_config_invalid_values(tmp_path: Path, toml_content: str) -> None:
    cfg_file = tmp_path / "invalid.toml"
    cfg_file.write_text(toml_content, encoding="utf-8")

    with pytest.raises(ConfigError, match="Cấu hình không hợp lệ"):
        load_config(cfg_file)
