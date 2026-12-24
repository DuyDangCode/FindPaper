from __future__ import annotations

import json
import os
import tomllib
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

APP_NAME = "findpaper"

SUGGESTED_LLM_MODELS: dict[str, tuple[str, ...]] = {
    "gemini": ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.5-pro"),
    "openrouter": (
        "meta-llama/llama-3.3-70b-instruct:free",
        "google/gemma-3-27b-it:free",
        "qwen/qwen3-32b:free",
    ),
    "ollama": ("qwen2.5:7b", "llama3.2:latest", "gemma3:4b"),
}


class ConfigError(Exception):
    """Raised when configuration file cannot be parsed or fails validation."""


def _resolve_xdg_dir(env_var: str, fallback: Path) -> Path:
    """Resolve an XDG base directory, ignoring empty or relative values per spec."""
    raw = os.environ.get(env_var, "").strip()
    if raw:
        candidate = Path(raw)
        if candidate.is_absolute():
            return candidate
    return fallback


@dataclass(frozen=True, slots=True)
class AppPaths:
    """Resolved XDG directories and runtime file paths for FindPaper."""

    config_dir: Path
    data_dir: Path
    cache_dir: Path

    @property
    def config_path(self) -> Path:
        return self.config_dir / "config.toml"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "findpaper.db"

    @property
    def faiss_path(self) -> Path:
        return self.data_dir / "vectors.faiss"

    @property
    def sync_lock_path(self) -> Path:
        return self.data_dir / "sync.lock"

    @property
    def models_cache_dir(self) -> Path:
        return self.cache_dir / "models"

    def ensure_dirs(self) -> None:
        """Create required XDG runtime directories if they do not exist."""
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_cache_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> AppPaths:
        home = Path.home()
        config_dir = _resolve_xdg_dir("XDG_CONFIG_HOME", home / ".config") / APP_NAME
        data_dir = _resolve_xdg_dir("XDG_DATA_HOME", home / ".local" / "share") / APP_NAME
        cache_dir = _resolve_xdg_dir("XDG_CACHE_HOME", home / ".cache") / APP_NAME
        return cls(config_dir=config_dir, data_dir=data_dir, cache_dir=cache_dir)


class UIConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    language: Literal["en", "vi"] = "en"


class IndexingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_pages: int = Field(default=30, ge=1)
    max_file_size_mb: int = Field(default=50, ge=1)


class SearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    rerank_top_k: int = Field(default=30, ge=1)
    embedding_model: str = "intfloat/multilingual-e5-small"
    reranker_model: str = "jinaai/jina-reranker-v2-base-multilingual"
    rrf_k: int = Field(default=60, ge=1)
    retrieval_top_k: int = Field(default=50, ge=1)
    fuzzy_enabled: bool = True
    fuzzy_max_edits: int = Field(default=1, ge=1, le=2)
    fuzzy_min_score: int = Field(default=75, ge=50, le=100)
    fuzzy_min_term_length: int = Field(default=4, ge=2, le=10)


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["none", "openrouter", "ollama", "gemini"] = "none"
    model: str = ""
    base_url: str = ""
    api_key_env: str = "OPENROUTER_API_KEY"
    timeout_seconds: float = Field(default=4.0, gt=0.0)
    enrich_timeout_seconds: float = Field(default=30.0, gt=0.0)
    enrich_requests_per_minute: int = Field(default=15, ge=1)
    rerank_enabled: bool = True
    rerank_top_k: int = Field(default=15, ge=1, le=50)

    @property
    def is_enabled(self) -> bool:
        return self.provider != "none" and bool(self.model.strip())

    @property
    def resolved_api_key_env(self) -> str:
        if self.provider == "gemini" and self.api_key_env == "OPENROUTER_API_KEY":
            return "GEMINI_API_KEY"
        return self.api_key_env

    @property
    def resolved_base_url(self) -> str:
        custom = self.base_url.strip().rstrip("/")
        if custom:
            return custom
        if self.provider == "openrouter":
            return "https://openrouter.ai/api/v1"
        if self.provider == "gemini":
            return "https://generativelanguage.googleapis.com/v1beta/openai"
        if self.provider == "ollama":
            return "http://localhost:11434/v1"
        return ""

    def resolve_api_key(self) -> str | None:
        return os.environ.get(self.resolved_api_key_env, "").strip() or None


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ui: UIConfig = Field(default_factory=UIConfig)
    indexing: IndexingConfig = Field(default_factory=IndexingConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    paths: AppPaths = Field(default_factory=AppPaths.from_env)


def _load_dotenv_file(path: Path) -> None:
    """Load simple KEY=VALUE pairs from a .env file without overriding existing env vars."""
    if not path.is_file():
        return
    with suppress(OSError):
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, raw_val = line.split("=", 1)
            key = key.strip()
            raw_val = raw_val.strip()
            if not key:
                continue
            if len(raw_val) >= 2 and raw_val[0] == raw_val[-1] and raw_val[0] in ("'", '"'):
                raw_val = raw_val[1:-1]
            os.environ.setdefault(key, raw_val)


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load and validate configuration from TOML, falling back to defaults if missing."""
    paths = AppPaths.from_env()
    _load_dotenv_file(paths.config_dir / ".env")
    if config_path is None:
        _load_dotenv_file(Path.cwd() / ".env")
    target_path = config_path if config_path is not None else paths.config_path

    if not target_path.exists():
        return AppConfig(paths=paths)

    try:
        with target_path.open("rb") as f:
            raw = tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Lỗi cú pháp TOML trong {target_path}: {exc}") from exc

    if "paths" in raw:
        raise ConfigError(f"Cấu hình không hợp lệ trong {target_path}: không hỗ trợ mục 'paths'")

    try:
        return AppConfig.model_validate({**raw, "paths": paths})
    except ValidationError as exc:
        raise ConfigError(f"Cấu hình không hợp lệ trong {target_path}: {exc}") from exc


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def render_config_toml(config: AppConfig) -> str:
    """Render AppConfig to TOML without writing runtime paths or API key values."""
    sections = (
        ("ui", config.ui.model_dump()),
        ("indexing", config.indexing.model_dump()),
        ("search", config.search.model_dump()),
        ("llm", config.llm.model_dump()),
    )
    blocks: list[str] = []
    for name, values in sections:
        lines = [f"[{name}]"]
        for key, val in values.items():
            lines.append(f"{key} = {_toml_value(val)}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def save_config(config: AppConfig, config_path: Path | None = None) -> Path:
    """Validate and atomically persist AppConfig to config.toml."""
    validated = AppConfig.model_validate(
        {
            "ui": config.ui.model_dump(),
            "indexing": config.indexing.model_dump(),
            "search": config.search.model_dump(),
            "llm": config.llm.model_dump(),
            "paths": config.paths,
        }
    )
    target = config_path if config_path is not None else validated.paths.config_path
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp")
    content = render_config_toml(validated)
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


_BOOL_TRUE = {"true", "1", "yes", "on"}
_BOOL_FALSE = {"false", "0", "no", "off"}


def update_config_field(config: AppConfig, dotted_key: str, raw_value: str) -> AppConfig:
    """Return a validated copy of AppConfig with one dotted key updated."""
    parts = dotted_key.strip().split(".")
    if len(parts) != 2:
        raise ConfigError(
            f"Khóa cấu hình không hợp lệ: '{dotted_key}' (dùng dạng section.field, "
            "VD: search.score_threshold)"
        )
    section, field = parts
    section_map: dict[str, tuple[type[BaseModel], dict[str, object]]] = {
        "ui": (UIConfig, config.ui.model_dump()),
        "indexing": (IndexingConfig, config.indexing.model_dump()),
        "search": (SearchConfig, config.search.model_dump()),
        "llm": (LLMConfig, config.llm.model_dump()),
    }
    if section not in section_map:
        raise ConfigError(
            f"Mục cấu hình không hợp lệ: '{section}' (chỉ hỗ trợ ui, indexing, search, llm)"
        )
    model_cls, section_data = section_map[section]
    if field not in model_cls.model_fields:
        valid_fields = ", ".join(model_cls.model_fields.keys())
        raise ConfigError(
            f"Trường '{field}' không tồn tại trong [{section}] (hỗ trợ: {valid_fields})"
        )

    coerced: object = raw_value
    current_val = section_data[field]
    if isinstance(current_val, bool):
        low = raw_value.strip().lower()
        if low in _BOOL_TRUE:
            coerced = True
        elif low in _BOOL_FALSE:
            coerced = False
        else:
            raise ConfigError(
                f"Giá trị boolean không hợp lệ cho '{dotted_key}': '{raw_value}' "
                "(dùng true/false)"
            )

    payload: dict[str, object] = {
        "ui": config.ui.model_dump(),
        "indexing": config.indexing.model_dump(),
        "search": config.search.model_dump(),
        "llm": config.llm.model_dump(),
        "paths": config.paths,
    }
    updated_section = dict(section_data)
    updated_section[field] = coerced
    payload[section] = updated_section

    try:
        return AppConfig.model_validate(payload)
    except ValidationError as exc:
        raise ConfigError(f"Giá trị không hợp lệ cho '{dotted_key}': {exc}") from exc
