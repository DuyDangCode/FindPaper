from __future__ import annotations

import os
from pathlib import Path

import pytest

from findpaper.config import (
    AppConfig,
    AppPaths,
    ConfigError,
    IndexingConfig,
    LLMConfig,
    SearchConfig,
    _load_dotenv_file,
    load_config,
    save_config,
    update_config_field,
)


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


def test_llm_config_helpers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_xdg_env(monkeypatch)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    default_cfg = load_config()
    assert not default_cfg.llm.is_enabled
    assert default_cfg.llm.resolved_base_url == ""

    cfg_file = tmp_path / "llm.toml"
    cfg_file.write_text(
        '[llm]\nprovider = "openrouter"\nmodel = "meta-llama/llama-3.3-70b-instruct:free"\n',
        encoding="utf-8",
    )
    openrouter_cfg = load_config(cfg_file)
    assert openrouter_cfg.llm.is_enabled
    assert openrouter_cfg.llm.resolved_base_url == "https://openrouter.ai/api/v1"

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-123")
    assert openrouter_cfg.llm.resolve_api_key() == "test-key-123"

    gemini_file = tmp_path / "gemini.toml"
    gemini_file.write_text(
        '[llm]\nprovider = "gemini"\nmodel = "gemini-2.5-flash"\n',
        encoding="utf-8",
    )
    gemini_cfg = load_config(gemini_file)
    assert gemini_cfg.llm.is_enabled
    assert (
        gemini_cfg.llm.resolved_base_url
        == "https://generativelanguage.googleapis.com/v1beta/openai"
    )
    assert gemini_cfg.llm.resolved_api_key_env == "GEMINI_API_KEY"
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key-456")
    assert gemini_cfg.llm.resolve_api_key() == "gem-key-456"


def test_load_dotenv_file_parses_and_respects_existing_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("FP_TEST_KEY_1", raising=False)
    monkeypatch.setenv("FP_TEST_EXISTING", "from-shell")

    fixture = tmp_path / "dotenv_fixture"
    fixture.write_text(
        '# comment\n\nFP_TEST_KEY_1=val1\nexport FP_TEST_QUOTED="hello world"\n'
        "FP_TEST_EXISTING=from-file\n",
        encoding="utf-8",
    )
    _load_dotenv_file(fixture)

    assert os.environ.get("FP_TEST_KEY_1") == "val1"
    assert os.environ.get("FP_TEST_QUOTED") == "hello world"
    assert os.environ.get("FP_TEST_EXISTING") == "from-shell"


def test_save_config_round_trip_without_paths_or_secrets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-value")

    paths = AppPaths.from_env()
    cfg = AppConfig(
        indexing=IndexingConfig(max_pages=42, max_file_size_mb=80),
        search=SearchConfig(score_threshold=0.45, rerank_top_k=20),
        llm=LLMConfig(
            provider="gemini",
            model="gemini-2.5-flash",
            rerank_enabled=False,
            timeout_seconds=6.5,
        ),
        paths=paths,
    )

    saved = save_config(cfg)
    assert saved == paths.config_path
    raw = saved.read_text(encoding="utf-8")
    assert "[paths]" not in raw
    assert "super-secret-value" not in raw

    reloaded = load_config(saved)
    assert reloaded.indexing == cfg.indexing
    assert reloaded.search == cfg.search
    assert reloaded.llm == cfg.llm


def test_update_config_field_types_and_errors(tmp_path: Path) -> None:
    paths = AppPaths(
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
    )
    cfg = AppConfig(paths=paths)

    cfg = update_config_field(cfg, "ui.language", "vi")
    assert cfg.ui.language == "vi"

    cfg = update_config_field(cfg, "indexing.max_pages", "50")
    assert cfg.indexing.max_pages == 50

    cfg = update_config_field(cfg, "search.score_threshold", "0.42")
    assert cfg.search.score_threshold == pytest.approx(0.42)

    cfg = update_config_field(cfg, "llm.rerank_enabled", "false")
    assert cfg.llm.rerank_enabled is False

    cfg = update_config_field(cfg, "llm.provider", "gemini")
    assert cfg.llm.provider == "gemini"

    with pytest.raises(ConfigError):
        update_config_field(cfg, "badkey", "1")
    with pytest.raises(ConfigError):
        update_config_field(cfg, "unknown.field", "1")
    with pytest.raises(ConfigError):
        update_config_field(cfg, "indexing.unknown", "1")
    with pytest.raises(ConfigError):
        update_config_field(cfg, "search.score_threshold", "1.5")
    with pytest.raises(ConfigError):
        update_config_field(cfg, "llm.rerank_enabled", "maybe")


def test_fuzzy_config_defaults_and_validation(tmp_path: Path) -> None:
    paths = AppPaths(
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
    )
    cfg = AppConfig(paths=paths)
    assert cfg.search.fuzzy_enabled is True
    assert cfg.search.fuzzy_max_edits == 1
    assert cfg.search.fuzzy_min_score == 75
    assert cfg.search.fuzzy_min_term_length == 4

    cfg = update_config_field(cfg, "search.fuzzy_enabled", "false")
    assert cfg.search.fuzzy_enabled is False
    cfg = update_config_field(cfg, "search.fuzzy_max_edits", "2")
    assert cfg.search.fuzzy_max_edits == 2
    cfg = update_config_field(cfg, "search.fuzzy_min_score", "80")
    assert cfg.search.fuzzy_min_score == 80
    cfg = update_config_field(cfg, "search.fuzzy_min_term_length", "5")
    assert cfg.search.fuzzy_min_term_length == 5

    with pytest.raises(ConfigError):
        update_config_field(cfg, "search.fuzzy_max_edits", "3")
    with pytest.raises(ConfigError):
        update_config_field(cfg, "search.fuzzy_min_score", "20")
