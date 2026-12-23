from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from findpaper.db import Database, DocumentSectionInput
from findpaper.vector_store import FaissVectorStore


class _FakeEmbedder:
    def __init__(self, dim: int = 4) -> None:
        self._dim = dim
        self.passage_calls: list[list[str]] = []

    @property
    def dim(self) -> int:
        return self._dim

    def _vec(self, text: str) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        v = rng.standard_normal(self._dim).astype(np.float32)
        return v / np.linalg.norm(v)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        self.passage_calls.append(list(texts))
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)


def test_upsert_search_remove_and_allowed_ids(tmp_path: Path) -> None:
    faiss_path = tmp_path / "vectors.faiss"
    store = FaissVectorStore.load_or_create(faiss_path, dim=4)

    vecs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    assert store.upsert_sections([101, 102, 103], vecs) == 3
    assert store.ntotal == 3
    assert store.existing_ids() == {101, 102, 103}

    hits = store.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=2)
    assert [h.section_id for h in hits] == [101, 103]
    assert abs(hits[0].score - 1.0) < 1e-5

    filtered = store.search(
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        top_k=2,
        allowed_ids={102, 103},
    )
    assert [h.section_id for h in filtered] == [103, 102]

    # Updating an existing ID replaces rather than duplicates
    store.upsert_sections([101], np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32))
    assert store.ntotal == 3
    hits_after_update = store.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=1)
    assert hits_after_update[0].section_id == 103

    # Remove IDs (ignore missing)
    assert store.remove_ids([103, 999]) == 1
    assert store.existing_ids() == {101, 102}


def test_atomic_save_reload_and_corrupt_recovery(tmp_path: Path) -> None:
    faiss_path = tmp_path / "vectors.faiss"
    store = FaissVectorStore.load_or_create(faiss_path, dim=4)
    store.upsert_sections([7], np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32))
    store.save()

    assert faiss_path.exists()
    assert not faiss_path.with_name("vectors.faiss.tmp").exists()

    reloaded = FaissVectorStore.load_or_create(faiss_path, dim=4)
    assert reloaded.ntotal == 1
    assert reloaded.existing_ids() == {7}

    # Corrupt index recovers cleanly to empty
    faiss_path.write_bytes(b"not a valid faiss index")
    recovered = FaissVectorStore.load_or_create(faiss_path, dim=4)
    assert recovered.ntotal == 0


def test_sync_with_db_incremental_and_skips_when_up_to_date(tmp_path: Path) -> None:
    db_path = tmp_path / "findpaper.db"
    faiss_path = tmp_path / "vectors.faiss"
    papers = tmp_path / "papers"
    papers.mkdir()
    embedder = _FakeEmbedder(dim=4)

    with Database(db_path) as db:
        fid = db.add_folder(papers).folder.id
        doc1 = db.insert_document(
            folder_id=fid, file_path=papers / "a.pdf", mtime=1.0, file_size=10
        )
        db.save_extraction_result(
            doc1.id,
            total_pages=2,
            title="Doc A",
            authors=None,
            year=2025,
            abstract="Alpha beta gamma.",
            conclusion=None,
            sections=[
                DocumentSectionInput("title_meta", "Title: Doc A"),
                DocumentSectionInput("abstract", "Alpha beta gamma."),
                DocumentSectionInput("middle_filtered", "Middle ignored by FAISS."),
            ],
        )

        store = FaissVectorStore.load_or_create(faiss_path, dim=4)
        stats1 = store.sync_with_db(db, embedder)
        assert stats1.added_count == 2  # title_meta + abstract (not middle_filtered)
        assert stats1.removed_count == 0
        assert stats1.total_vectors == 2
        assert len(embedder.passage_calls) == 1
        assert faiss_path.exists()

        # Re-sync without changes does NOT invoke embedder
        stats2 = store.sync_with_db(db, embedder)
        assert stats2.added_count == 0
        assert stats2.removed_count == 0
        assert len(embedder.passage_calls) == 1

        # Delete document removes stale vectors without invoking embedder
        db.delete_documents([doc1.id])
        stats3 = store.sync_with_db(db, embedder)
        assert stats3.added_count == 0
        assert stats3.removed_count == 2
        assert stats3.total_vectors == 0
        assert len(embedder.passage_calls) == 1


def test_get_vectors_reconstructs_and_ignores_missing(tmp_path: Path) -> None:
    faiss_path = tmp_path / "vectors.faiss"
    store = FaissVectorStore.load_or_create(faiss_path, dim=4)
    assert store.get_vectors([1, 2]) == {}

    vecs = np.array(
        [
            [3.0, 4.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    store.upsert_sections([10, 20], vecs)
    store.save()

    reloaded = FaissVectorStore.load_or_create(faiss_path, dim=4)
    got = reloaded.get_vectors([10, 20, 999, 10])
    assert set(got) == {10, 20}
    np.testing.assert_allclose(got[10], np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32), atol=1e-5)
    np.testing.assert_allclose(got[20], np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), atol=1e-5)

    reloaded.remove_ids([10])
    assert set(reloaded.get_vectors([10, 20])) == {20}
