"""FAISS IndexIDMap2(IndexFlatIP) vector store mapped 1-1 to document_sections.id."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from findpaper.db import Database
from findpaper.models import DEFAULT_EMBEDDING_DIM, EmbeddingModel

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class VectorSearchHit:
    section_id: int
    score: float


@dataclass(frozen=True, slots=True)
class VectorSyncStats:
    added_count: int = 0
    removed_count: int = 0
    total_vectors: int = 0


def _l2_normalize_matrix(vectors: np.ndarray, dim: int) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != dim:
        raise ValueError(f"Expected embeddings shape (N, {dim}), got {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


def _create_empty_index(dim: int) -> faiss.IndexIDMap2:
    return faiss.IndexIDMap2(faiss.IndexFlatIP(dim))


class FaissVectorStore:
    """Persistent FAISS cosine-similarity store keyed by SQLite document_sections.id."""

    def __init__(self, path: Path, index: faiss.IndexIDMap2, *, dim: int) -> None:
        self.path = path
        self.dim = dim
        self._index = index

    @property
    def ntotal(self) -> int:
        return int(self._index.ntotal)

    @classmethod
    def load_or_create(
        cls,
        path: Path,
        *,
        dim: int = DEFAULT_EMBEDDING_DIM,
    ) -> FaissVectorStore:
        """Load an existing FAISS index or create an empty one if missing/corrupted."""
        if not path.exists():
            return cls(path=path, index=_create_empty_index(dim), dim=dim)

        try:
            loaded = faiss.read_index(str(path))
            if loaded.d != dim or not isinstance(loaded, faiss.IndexIDMap2):
                logger.warning(
                    "FAISS index tại %s không tương thích (dim=%s, expected=%s); tạo lại rỗng.",
                    path,
                    loaded.d,
                    dim,
                )
                return cls(path=path, index=_create_empty_index(dim), dim=dim)
            return cls(path=path, index=loaded, dim=dim)
        except Exception as exc:
            logger.warning("FAISS index tại %s bị lỗi (%s); tạo lại rỗng.", path, exc)
            return cls(path=path, index=_create_empty_index(dim), dim=dim)

    def existing_ids(self) -> set[int]:
        """Return the set of SQLite section IDs currently stored in the FAISS index."""
        if self._index.ntotal == 0:
            return set()
        id_arr = faiss.vector_to_array(self._index.id_map)
        return {int(val) for val in id_arr}

    def get_vectors(self, section_ids: Sequence[int]) -> dict[int, np.ndarray]:
        """Reconstruct stored float32 vectors for the given SQLite section IDs."""
        if not section_ids or self._index.ntotal == 0:
            return {}
        present = self.existing_ids()
        result: dict[int, np.ndarray] = {}
        for raw_sid in section_ids:
            sid = int(raw_sid)
            if sid in result or sid not in present:
                continue
            result[sid] = np.asarray(self._index.reconstruct(sid), dtype=np.float32)
        return result

    def remove_ids(self, section_ids: Sequence[int]) -> int:
        """Remove the given section IDs from the index if present."""
        if not section_ids or self._index.ntotal == 0:
            return 0
        present = self.existing_ids()
        to_remove = [int(sid) for sid in set(section_ids) if int(sid) in present]
        if not to_remove:
            return 0
        id_arr = np.asarray(to_remove, dtype=np.int64)
        return int(self._index.remove_ids(id_arr))

    def upsert_sections(self, section_ids: Sequence[int], embeddings: np.ndarray) -> int:
        """Insert or replace vectors for the specified section IDs."""
        if not section_ids:
            return 0
        vecs = _l2_normalize_matrix(embeddings, self.dim)
        if vecs.shape[0] != len(section_ids):
            raise ValueError(
                f"Số lượng section_ids ({len(section_ids)}) không khớp embeddings ({vecs.shape[0]})"
            )
        self.remove_ids(section_ids)
        id_arr = np.asarray([int(sid) for sid in section_ids], dtype=np.int64)
        self._index.add_with_ids(vecs, id_arr)
        return len(section_ids)

    def search(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 100,
        allowed_ids: set[int] | None = None,
    ) -> list[VectorSearchHit]:
        """Return top_k closest sections by cosine similarity (inner product of L2 vectors)."""
        if self._index.ntotal == 0 or top_k <= 0:
            return []
        if allowed_ids is not None and not allowed_ids:
            return []

        q = _l2_normalize_matrix(query_vector, self.dim)
        if q.shape[0] != 1:
            raise ValueError(f"Expected a single query vector, got shape {q.shape}")

        ntotal = int(self._index.ntotal)
        if allowed_ids is None:
            fetch_k = min(ntotal, top_k)
        elif ntotal <= 5000:
            fetch_k = ntotal
        else:
            fetch_k = min(ntotal, max(top_k * 4, 256))

        distances, indices = self._index.search(q, fetch_k)
        hits: list[VectorSearchHit] = []
        for score, raw_id in zip(distances[0], indices[0], strict=True):
            sid = int(raw_id)
            if sid == -1:
                continue
            if allowed_ids is not None and sid not in allowed_ids:
                continue
            hits.append(VectorSearchHit(section_id=sid, score=float(score)))
            if len(hits) >= top_k:
                break
        return hits

    def save(self) -> None:
        """Atomically persist the FAISS index using a temporary file and os.replace."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_name(f"{self.path.name}.tmp")
        try:
            faiss.write_index(self._index, str(tmp_path))
            os.replace(tmp_path, self.path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def sync_with_db(self, db: Database, embedder: EmbeddingModel) -> VectorSyncStats:
        """Incrementally reconcile FAISS vectors against indexable SQLite sections."""
        db_sections = db.list_indexable_sections()
        db_ids = {sec.id for sec in db_sections}
        store_ids = self.existing_ids()

        stale_ids = store_ids - db_ids
        missing_sections = [sec for sec in db_sections if sec.id not in store_ids]

        removed_count = self.remove_ids(list(stale_ids)) if stale_ids else 0
        added_count = 0

        if missing_sections:
            texts = [sec.content for sec in missing_sections]
            embeddings = embedder.encode_passages(texts)
            added_count = self.upsert_sections([sec.id for sec in missing_sections], embeddings)

        changed = added_count > 0 or removed_count > 0
        if changed or (not self.path.exists() and self.ntotal > 0):
            self.save()

        return VectorSyncStats(
            added_count=added_count,
            removed_count=removed_count,
            total_vectors=self.ntotal,
        )
