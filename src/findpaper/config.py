from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

APP_NAME = "findpaper"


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


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["none", "openrouter", "ollama"] = "none"
    model: str = ""
    base_url: str = ""
    api_key_env: str = "OPENROUTER_API_KEY"
    timeout_seconds: float = Field(default=4.0, gt=0.0)


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    indexing: IndexingConfig = Field(default_factory=IndexingConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    paths: AppPaths = Field(default_factory=AppPaths.from_env)


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load and validate configuration from TOML, falling back to defaults if missing."""
    paths = AppPaths.from_env()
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
