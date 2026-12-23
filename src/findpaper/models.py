"""ONNX CPU embedding and cross-encoder reranker management for FindPaper."""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from findpaper.config import AppConfig

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
DEFAULT_EMBEDDING_ONNX = "onnx/model.onnx"
DEFAULT_EMBEDDING_DIM = 384

DEFAULT_RERANKER_MODEL = "jinaai/jina-reranker-v2-base-multilingual"
DEFAULT_RERANKER_ONNX = "onnx/model_int8.onnx"

DEFAULT_TOKENIZER_FILE = "tokenizer.json"
DEFAULT_MAX_LENGTH = 512


class ModelLoadError(Exception):
    """Raised when an ONNX model or tokenizer cannot be located, downloaded, or loaded."""


@runtime_checkable
class EmbeddingModel(Protocol):
    """Protocol for dense text embedding models (injectable for offline tests)."""

    @property
    def dim(self) -> int: ...

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray: ...


@runtime_checkable
class RerankerModel(Protocol):
    """Protocol for cross-encoder reranking models (injectable for offline tests)."""

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]: ...


def _repo_slug(repo_id: str) -> str:
    return repo_id.replace("/", "--")


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _create_cpu_session(model_path: Path) -> Any:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ModelLoadError("Chưa cài đặt 'onnxruntime'. Chạy 'uv sync' để cài đặt.") from exc

    opts = ort.SessionOptions()
    cpu_count = os.cpu_count() or 1
    opts.intra_op_num_threads = min(4, cpu_count)
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    try:
        return ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:
        raise ModelLoadError(f"Không thể nạp model ONNX tại {model_path}: {exc}") from exc


def _resolve_model_file(
    *,
    repo_id: str,
    filename: str,
    cache_dir: Path,
    optional: bool = False,
) -> Path | None:
    """Resolve a HuggingFace model file from local XDG cache, downloading if missing."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ModelLoadError(
            "Chưa cài đặt 'huggingface-hub'. Chạy 'uv sync' để cài đặt."
        ) from exc

    local_dir = cache_dir / _repo_slug(repo_id)
    local_dir.mkdir(parents=True, exist_ok=True)

    direct_path = local_dir / filename
    if direct_path.is_file():
        return direct_path

    try:
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(local_dir),
            local_files_only=True,
        )
        return Path(downloaded)
    except Exception:
        pass

    try:
        logger.info("Đang tải %s/%s vào %s...", repo_id, filename, local_dir)
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(local_dir),
            local_files_only=False,
        )
        return Path(downloaded)
    except Exception as exc:
        if optional:
            return None
        raise ModelLoadError(
            f"Không thể tải '{filename}' từ HuggingFace repo '{repo_id}' vào {local_dir}. "
            f"Kiểm tra kết nối mạng hoặc cache model. Chi tiết: {exc}"
        ) from exc


def _load_tokenizer(tokenizer_path: Path, max_length: int) -> Any:
    try:
        import tokenizers
    except ImportError as exc:
        raise ModelLoadError("Chưa cài đặt 'tokenizers'. Chạy 'uv sync' để cài đặt.") from exc

    try:
        tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    except Exception as exc:
        raise ModelLoadError(f"Không thể nạp tokenizer tại {tokenizer_path}: {exc}") from exc

    if hasattr(tokenizer, "enable_truncation"):
        # Legacy tokenizers < 1.0
        tokenizer.enable_truncation(max_length=max_length)
        pad_id = 0
        for candidate in ("<pad>", "[PAD]"):
            token_id = tokenizer.token_to_id(candidate)
            if token_id is not None:
                pad_id = int(token_id)
                break
        tokenizer.enable_padding(pad_id=pad_id)
        return tokenizer

    # tokenizers >= 1.0 API
    initial_compiled = tokenizer.compile()
    pad_id = 0
    for candidate in ("<pad>", "[PAD]"):
        token_id = initial_compiled.token_to_id(candidate)
        if token_id is not None:
            pad_id = int(token_id)
            break
    tokenizer.truncation = tokenizers.Truncation(max_length=max_length)
    tokenizer.padding = tokenizers.Padding(pad_id=pad_id)
    return tokenizer.compile()


def _build_ort_inputs(
    session_input_names: set[str],
    encodings: Sequence[Any],
) -> dict[str, np.ndarray]:
    input_ids = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
    attention_mask = np.asarray([enc.attention_mask for enc in encodings], dtype=np.int64)
    feed: dict[str, np.ndarray] = {}
    if "input_ids" in session_input_names:
        feed["input_ids"] = input_ids
    if "attention_mask" in session_input_names:
        feed["attention_mask"] = attention_mask
    if "token_type_ids" in session_input_names:
        token_type_ids = np.asarray([enc.type_ids for enc in encodings], dtype=np.int64)
        feed["token_type_ids"] = token_type_ids
    return feed


def _mean_pool(last_hidden_state: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    mask = attention_mask.astype(np.float32)[..., np.newaxis]
    summed = np.sum(last_hidden_state * mask, axis=1)
    counts = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)
    return summed / counts


def _pick_onnx_filename(repo_id: str, default_filename: str) -> str:
    """Use configured default ONNX filename for known repos, falling back cleanly."""
    if repo_id == DEFAULT_RERANKER_MODEL:
        return DEFAULT_RERANKER_ONNX
    if repo_id == DEFAULT_EMBEDDING_MODEL:
        return DEFAULT_EMBEDDING_ONNX
    return default_filename


class OnnxEmbeddingModel:
    """CPU ONNX bi-encoder embedding model (default: intfloat/multilingual-e5-small)."""

    def __init__(
        self,
        *,
        repo_id: str = DEFAULT_EMBEDDING_MODEL,
        cache_dir: Path,
        onnx_filename: str | None = None,
        tokenizer_filename: str = DEFAULT_TOKENIZER_FILE,
        dim: int = DEFAULT_EMBEDDING_DIM,
        max_length: int = DEFAULT_MAX_LENGTH,
        batch_size: int = 32,
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
    ) -> None:
        self.repo_id = repo_id
        self._dim = dim
        self.max_length = max_length
        self.batch_size = max(1, batch_size)
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix

        resolved_onnx = onnx_filename or _pick_onnx_filename(repo_id, DEFAULT_EMBEDDING_ONNX)
        model_path = _resolve_model_file(
            repo_id=repo_id,
            filename=resolved_onnx,
            cache_dir=cache_dir,
        )
        assert model_path is not None
        if model_path.is_file() and repo_id != DEFAULT_EMBEDDING_MODEL:
            # Check optional external data file only for custom overridden repos.
            data_path = model_path.parent / f"{model_path.name}_data"
            if not data_path.is_file():
                _resolve_model_file(
                    repo_id=repo_id,
                    filename=f"{resolved_onnx}_data",
                    cache_dir=cache_dir,
                    optional=True,
                )
        tokenizer_path = _resolve_model_file(
            repo_id=repo_id,
            filename=tokenizer_filename,
            cache_dir=cache_dir,
        )
        assert tokenizer_path is not None

        self._tokenizer = _load_tokenizer(tokenizer_path, max_length=max_length)
        self._session = _create_cpu_session(model_path)
        self._input_names = {inp.name for inp in self._session.get_inputs()}

    @property
    def dim(self) -> int:
        return self._dim

    def _encode(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)

        prefixed = [f"{prefix}{t}" for t in texts]
        batches: list[np.ndarray] = []
        for start in range(0, len(prefixed), self.batch_size):
            chunk = prefixed[start : start + self.batch_size]
            encodings = self._tokenizer.encode_batch(chunk)
            feed = _build_ort_inputs(self._input_names, encodings)
            outputs = self._session.run(None, feed)
            hidden = np.asarray(outputs[0], dtype=np.float32)
            if hidden.ndim == 2:
                pooled = hidden
            else:
                attn_mask = feed.get("attention_mask")
                if attn_mask is None:
                    attn_mask = np.ones(hidden.shape[:2], dtype=np.int64)
                pooled = _mean_pool(hidden, attn_mask)
            batches.append(_l2_normalize(pooled))

        result = np.vstack(batches).astype(np.float32, copy=False)
        if result.shape[1] != self._dim:
            raise ModelLoadError(
                f"Kích thước vector không khớp: mong đợi {self._dim}, nhận được {result.shape[1]}"
            )
        return np.ascontiguousarray(result, dtype=np.float32)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, self.query_prefix)

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, self.passage_prefix)


class OnnxRerankerModel:
    """CPU ONNX INT8 cross-encoder reranker (default: jina-reranker-v2-base-multilingual)."""

    def __init__(
        self,
        *,
        repo_id: str = DEFAULT_RERANKER_MODEL,
        cache_dir: Path,
        onnx_filename: str | None = None,
        tokenizer_filename: str = DEFAULT_TOKENIZER_FILE,
        max_length: int = DEFAULT_MAX_LENGTH,
        batch_size: int = 16,
    ) -> None:
        self.repo_id = repo_id
        self.max_length = max_length
        self.batch_size = max(1, batch_size)

        resolved_onnx = onnx_filename or _pick_onnx_filename(repo_id, DEFAULT_RERANKER_ONNX)
        model_path = _resolve_model_file(
            repo_id=repo_id,
            filename=resolved_onnx,
            cache_dir=cache_dir,
        )
        assert model_path is not None
        if model_path.is_file() and repo_id != DEFAULT_RERANKER_MODEL:
            data_path = model_path.parent / f"{model_path.name}_data"
            if not data_path.is_file():
                _resolve_model_file(
                    repo_id=repo_id,
                    filename=f"{resolved_onnx}_data",
                    cache_dir=cache_dir,
                    optional=True,
                )
        tokenizer_path = _resolve_model_file(
            repo_id=repo_id,
            filename=tokenizer_filename,
            cache_dir=cache_dir,
        )
        assert tokenizer_path is not None

        self._tokenizer = _load_tokenizer(tokenizer_path, max_length=max_length)
        self._session = _create_cpu_session(model_path)
        self._input_names = {inp.name for inp in self._session.get_inputs()}

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []

        scores: list[float] = []
        pairs = [(query, passage) for passage in passages]
        for start in range(0, len(pairs), self.batch_size):
            chunk = pairs[start : start + self.batch_size]
            encodings = self._tokenizer.encode_batch(chunk)
            feed = _build_ort_inputs(self._input_names, encodings)
            outputs = self._session.run(None, feed)
            logits = np.asarray(outputs[0], dtype=np.float32)
            flat = logits.reshape(len(chunk), -1)[:, 0]
            scores.extend(_sigmoid(float(val)) for val in flat)
        return scores


class ModelManager:
    """Lazy-loading manager for local ONNX CPU embedding and reranker models."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._embedder: EmbeddingModel | None = None
        self._reranker: RerankerModel | None = None

    def get_embedder(self) -> EmbeddingModel:
        if self._embedder is None:
            self._embedder = OnnxEmbeddingModel(
                repo_id=self.config.search.embedding_model,
                cache_dir=self.config.paths.models_cache_dir,
            )
        return self._embedder

    def get_reranker(self) -> RerankerModel:
        if self._reranker is None:
            self._reranker = OnnxRerankerModel(
                repo_id=self.config.search.reranker_model,
                cache_dir=self.config.paths.models_cache_dir,
            )
        return self._reranker

    def preload(self) -> None:
        """Load both embedding and reranker models into RAM (for TUI startup)."""
        self.get_embedder()
        self.get_reranker()
