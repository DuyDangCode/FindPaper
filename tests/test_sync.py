from __future__ import annotations

import hashlib
import os
import threading
import time
from pathlib import Path

import pytest

from findpaper.db import Database, FolderNotFoundError
from findpaper.sync import (
    SKIP_REASON_FILE_TOO_LARGE,
    SyncLockError,
    acquire_sync_lock,
    compute_file_hash,
    compute_sync_diff,
    scan_folder_pdfs,
    sync_folders,
)


def _write_pdf(path: Path, content: bytes = b"%PDF-1.4\n%%EOF\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_acquire_sync_lock_create_release_and_reuse(tmp_path: Path) -> None:
    lock_path = tmp_path / "nested" / "sync.lock"

    with acquire_sync_lock(lock_path):
        assert lock_path.exists()

    with acquire_sync_lock(lock_path):
        assert lock_path.exists()


def test_acquire_sync_lock_raises_immediately_when_held(tmp_path: Path) -> None:
    lock_path = tmp_path / "sync.lock"

    with (
        acquire_sync_lock(lock_path),
        pytest.raises(SyncLockError),
        acquire_sync_lock(lock_path, timeout=0.0),
    ):
        pass


def test_acquire_sync_lock_times_out_when_still_held(tmp_path: Path) -> None:
    lock_path = tmp_path / "sync.lock"

    with (
        acquire_sync_lock(lock_path),
        pytest.raises(SyncLockError),
        acquire_sync_lock(lock_path, timeout=0.12, poll_interval=0.03),
    ):
        pass


def test_acquire_sync_lock_succeeds_after_other_thread_releases(tmp_path: Path) -> None:
    lock_path = tmp_path / "sync.lock"
    locked_event = threading.Event()

    def holder() -> None:
        with acquire_sync_lock(lock_path):
            locked_event.set()
            time.sleep(0.1)

    thread = threading.Thread(target=holder)
    thread.start()
    assert locked_event.wait(timeout=1.0)

    with acquire_sync_lock(lock_path, timeout=1.0, poll_interval=0.02):
        assert lock_path.exists()

    thread.join(timeout=1.0)


def test_acquire_sync_lock_releases_on_exception(tmp_path: Path) -> None:
    lock_path = tmp_path / "sync.lock"

    with pytest.raises(RuntimeError), acquire_sync_lock(lock_path):
        raise RuntimeError("boom")

    with acquire_sync_lock(lock_path):
        assert lock_path.exists()


def test_scan_folder_pdfs_recursive_case_insensitive_and_safe_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "papers"
    pdf_a = _write_pdf(root / "a.pdf")
    pdf_b = _write_pdf(root / "sub" / "B.PDF")
    _write_pdf(root / "notes.txt", b"not a pdf")
    (root / "fake.pdf").mkdir(parents=True, exist_ok=True)
    (root / "broken.pdf").symlink_to(root / "does_not_exist.pdf")
    (root / "sub" / "loop").symlink_to(root)

    with Database(tmp_path / "findpaper.db") as db:
        folder = db.add_folder(root).folder

    found = scan_folder_pdfs(folder)
    found_paths = {item.file_path for item in found}

    assert found_paths == {pdf_a, pdf_b}


def test_compute_sync_diff_added_unchanged_modified_deleted_and_missing_folder(
    tmp_path: Path,
) -> None:
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()

    unchanged_pdf = _write_pdf(dir_a / "unchanged.pdf", b"%PDF-1.4\nunchanged\n")
    skipped_pdf = _write_pdf(dir_a / "skipped.pdf", b"%PDF-1.4\nskipped\n")
    modified_pdf = _write_pdf(dir_a / "modified.pdf", b"%PDF-1.4\nv1\n")
    deleted_pdf = dir_a / "deleted.pdf"
    missing_folder_pdf = _write_pdf(dir_b / "keep_me.pdf", b"%PDF-1.4\nkeep\n")

    with Database(tmp_path / "findpaper.db") as db:
        folder_a = db.add_folder(dir_a).folder
        folder_b = db.add_folder(dir_b).folder

        # Empty DB -> all existing files on disk are candidates_added
        initial_diff = compute_sync_diff(db)
        assert initial_diff.has_changes is True
        assert {c.file_path for c in initial_diff.candidates_added} == {
            unchanged_pdf,
            skipped_pdf,
            modified_pdf,
            missing_folder_pdf,
        }

        u_stat = unchanged_pdf.stat()
        s_stat = skipped_pdf.stat()
        m_stat = modified_pdf.stat()
        b_stat = missing_folder_pdf.stat()

        u_doc = db.insert_document(
            folder_id=folder_a.id,
            file_path=unchanged_pdf,
            mtime=u_stat.st_mtime,
            file_size=u_stat.st_size,
            index_status="indexed",
        )
        s_doc = db.insert_document(
            folder_id=folder_a.id,
            file_path=skipped_pdf,
            mtime=s_stat.st_mtime,
            file_size=s_stat.st_size,
            index_status="skipped",
            skip_reason="too_many_pages",
        )
        m_doc = db.insert_document(
            folder_id=folder_a.id,
            file_path=modified_pdf,
            mtime=m_stat.st_mtime,
            file_size=m_stat.st_size,
            index_status="indexed",
        )
        d_doc = db.insert_document(
            folder_id=folder_a.id,
            file_path=deleted_pdf,
            mtime=100.0,
            file_size=123,
            index_status="indexed",
        )
        db.insert_document(
            folder_id=folder_b.id,
            file_path=missing_folder_pdf,
            mtime=b_stat.st_mtime,
            file_size=b_stat.st_size,
            index_status="indexed",
        )

        # Modify modified_pdf and remove dir_b from disk
        modified_pdf.write_bytes(b"%PDF-1.4\nv2_longer\n")
        os.utime(modified_pdf, (m_stat.st_atime, m_stat.st_mtime + 5.0))
        added_pdf = _write_pdf(dir_a / "added.pdf", b"%PDF-1.4\nnew\n")
        missing_folder_pdf.unlink()
        dir_b.rmdir()

        diff = compute_sync_diff(db)
        assert diff.has_changes is True
        assert [f.id for f in diff.scanned_folders] == [folder_a.id]
        assert [f.id for f in diff.missing_folders] == [folder_b.id]
        assert {doc.id for doc in diff.unchanged} == {u_doc.id, s_doc.id}
        assert [c.file_path for c in diff.candidates_added] == [added_pdf]
        assert [(c.existing.id, c.disk_file.file_path) for c in diff.candidates_modified] == [
            (m_doc.id, modified_pdf)
        ]
        # Only deleted_pdf from scanned folder_a is marked deleted; folder_b's doc is untouched
        assert [doc.id for doc in diff.candidates_deleted] == [d_doc.id]


def test_compute_sync_diff_unchanged_has_no_changes(tmp_path: Path) -> None:
    root = tmp_path / "papers"
    pdf = _write_pdf(root / "paper.pdf")
    stat = pdf.stat()

    with Database(tmp_path / "findpaper.db") as db:
        folder = db.add_folder(root).folder
        db.insert_document(
            folder_id=folder.id,
            file_path=pdf,
            mtime=stat.st_mtime,
            file_size=stat.st_size,
            index_status="indexed",
        )

        diff = compute_sync_diff(db)
        assert diff.has_changes is False
        assert len(diff.unchanged) == 1
        assert diff.candidates_added == ()
        assert diff.candidates_modified == ()
        assert diff.candidates_deleted == ()


def test_compute_sync_diff_filter_by_folder_id_and_not_found(tmp_path: Path) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    pdf_a = _write_pdf(dir_a / "a.pdf")
    _write_pdf(dir_b / "b.pdf")

    with Database(tmp_path / "findpaper.db") as db:
        folder_a = db.add_folder(dir_a).folder
        db.add_folder(dir_b)

        diff = compute_sync_diff(db, folder_id=folder_a.id)
        assert [f.id for f in diff.scanned_folders] == [folder_a.id]
        assert [c.file_path for c in diff.candidates_added] == [pdf_a]

        with pytest.raises(FolderNotFoundError):
            compute_sync_diff(db, folder_id=9999)


def test_compute_sync_diff_200_files_fast(tmp_path: Path) -> None:
    root = tmp_path / "bulk"
    root.mkdir()
    for i in range(200):
        _write_pdf(root / f"paper_{i:03d}.pdf")

    with Database(tmp_path / "findpaper.db") as db:
        db.add_folder(root)
        diff = compute_sync_diff(db)

    assert len(diff.candidates_added) == 200
    assert diff.duration_ms >= 0.0


def test_compute_file_hash_matches_sha256_across_chunks(tmp_path: Path) -> None:
    payload = b"FindPaper-PDF-chunk-" * 20
    pdf = _write_pdf(tmp_path / "hash_test.pdf", payload)
    expected = hashlib.sha256(payload).hexdigest()

    assert compute_file_hash(pdf, chunk_size=16) == expected


def test_sync_folders_adds_new_files_and_skips_oversized(tmp_path: Path) -> None:
    root = tmp_path / "papers"
    small_pdf = _write_pdf(root / "small.pdf", b"%PDF-1.4\nsmall\n")
    big_pdf = _write_pdf(root / "big.pdf", b"x" * (1024 * 1024 + 10))
    lock_path = tmp_path / "sync.lock"

    with Database(tmp_path / "findpaper.db") as db:
        folder = db.add_folder(root).folder
        report = sync_folders(db, lock_path=lock_path, max_file_size_mb=1)

        assert [d.file_path for d in report.added] == [small_pdf]
        assert report.added[0].index_status == "pending"
        assert report.added[0].content_hash == compute_file_hash(small_pdf)
        assert [d.file_path for d in report.skipped] == [big_pdf]
        assert report.skipped[0].index_status == "skipped"
        assert report.skipped[0].skip_reason == SKIP_REASON_FILE_TOO_LARGE
        assert report.skipped[0].content_hash is None
        assert [d.id for d in report.pending_documents] == [report.added[0].id]

        refreshed = db.get_folder_by_id(folder.id)
        assert refreshed is not None
        assert refreshed.last_synced_at is not None


def test_sync_folders_detects_rename_and_move_preserving_metadata(tmp_path: Path) -> None:
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    old_pdf = _write_pdf(dir_a / "old_name.pdf", b"%PDF-1.4\nunique-paper-content\n")
    lock_path = tmp_path / "sync.lock"

    with Database(tmp_path / "findpaper.db") as db:
        db.add_folder(dir_a)
        folder_b = db.add_folder(dir_b).folder
        first_report = sync_folders(db, lock_path=lock_path)
        doc_id = first_report.added[0].id

        with db._conn:
            db._conn.execute(
                """
                UPDATE documents
                SET title = ?, authors = ?, llm_summary = ?,
                    index_status = 'indexed', enrichment_status = 'done'
                WHERE id = ?
                """,
                ("Attention Is All You Need", "Vaswani et al.", "Transformer summary", doc_id),
            )

        new_pdf = dir_b / "moved_name.pdf"
        old_pdf.rename(new_pdf)

        second_report = sync_folders(db, lock_path=lock_path)
        assert second_report.added == ()
        assert second_report.deleted == ()
        assert len(second_report.renamed) == 1

        relocated = second_report.renamed[0]
        assert relocated.id == doc_id
        assert relocated.folder_id == folder_b.id
        assert relocated.file_path == new_pdf
        assert relocated.file_name == "moved_name.pdf"
        assert relocated.title == "Attention Is All You Need"
        assert relocated.authors == "Vaswani et al."
        assert relocated.llm_summary == "Transformer summary"
        assert relocated.index_status == "indexed"
        assert relocated.enrichment_status == "done"


def test_sync_folders_modified_same_hash_vs_changed_hash_and_oversized(tmp_path: Path) -> None:
    root = tmp_path / "papers"
    pdf = _write_pdf(root / "paper.pdf", b"%PDF-1.4\nversion-1\n")
    lock_path = tmp_path / "sync.lock"

    with Database(tmp_path / "findpaper.db") as db:
        db.add_folder(root)
        first = sync_folders(db, lock_path=lock_path, max_file_size_mb=1)
        doc_id = first.added[0].id

        with db._conn:
            db._conn.execute(
                "UPDATE documents SET index_status = 'indexed', enrichment_status = 'done' "
                "WHERE id = ?",
                (doc_id,),
            )

        # 1) Touch mtime only (same content) -> touched, preserves indexed/done
        stat = pdf.stat()
        os.utime(pdf, (stat.st_atime, stat.st_mtime + 10.0))
        touch_report = sync_folders(db, lock_path=lock_path, max_file_size_mb=1)
        assert len(touch_report.touched) == 1
        assert touch_report.modified == ()
        assert touch_report.touched[0].index_status == "indexed"
        assert touch_report.touched[0].enrichment_status == "done"

        # 2) Change content -> modified, resets to pending
        pdf.write_bytes(b"%PDF-1.4\nversion-2-updated\n")
        os.utime(pdf, (stat.st_atime, stat.st_mtime + 20.0))
        mod_report = sync_folders(db, lock_path=lock_path, max_file_size_mb=1)
        assert len(mod_report.modified) == 1
        assert mod_report.modified[0].index_status == "pending"
        assert mod_report.modified[0].enrichment_status == "pending"
        assert mod_report.modified[0].content_hash == compute_file_hash(pdf)

        # 3) Change content to exceed max_file_size_mb -> skipped
        pdf.write_bytes(b"y" * (1024 * 1024 + 10))
        os.utime(pdf, (stat.st_atime, stat.st_mtime + 30.0))
        skip_report = sync_folders(db, lock_path=lock_path, max_file_size_mb=1)
        assert len(skip_report.skipped) == 1
        assert skip_report.skipped[0].index_status == "skipped"
        assert skip_report.skipped[0].skip_reason == SKIP_REASON_FILE_TOO_LARGE


def test_sync_folders_deletes_removed_files_and_preserves_missing_folders(
    tmp_path: Path,
) -> None:
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    pdf_a = _write_pdf(dir_a / "a.pdf", b"%PDF-1.4\na\n")
    pdf_b = _write_pdf(dir_b / "b.pdf", b"%PDF-1.4\nb\n")
    lock_path = tmp_path / "sync.lock"

    with Database(tmp_path / "findpaper.db") as db:
        db.add_folder(dir_a)
        folder_b = db.add_folder(dir_b).folder
        sync_folders(db, lock_path=lock_path)
        prev_b_synced = db.get_folder_by_id(folder_b.id)
        assert prev_b_synced is not None

        pdf_a.unlink()
        pdf_b.unlink()
        dir_b.rmdir()

        report = sync_folders(db, lock_path=lock_path)
        assert [d.file_path for d in report.deleted] == [pdf_a]
        assert [f.id for f in report.missing_folders] == [folder_b.id]
        assert db.get_document_by_path(pdf_a) is None
        assert db.get_document_by_path(pdf_b) is not None

        after_b = db.get_folder_by_id(folder_b.id)
        assert after_b is not None
        assert after_b.last_synced_at == prev_b_synced.last_synced_at


def test_sync_folders_respects_lock_and_is_idempotent(tmp_path: Path) -> None:
    root = tmp_path / "papers"
    _write_pdf(root / "paper.pdf", b"%PDF-1.4\nstable\n")
    lock_path = tmp_path / "sync.lock"

    with Database(tmp_path / "findpaper.db") as db:
        db.add_folder(root)

        with (
            acquire_sync_lock(lock_path),
            pytest.raises(SyncLockError),
        ):
            sync_folders(db, lock_path=lock_path, lock_timeout=0.0)

        first = sync_folders(db, lock_path=lock_path)
        assert len(first.added) == 1

        second = sync_folders(db, lock_path=lock_path)
        assert second.added == ()
        assert second.modified == ()
        assert second.touched == ()
        assert second.renamed == ()
        assert second.deleted == ()
        assert second.skipped == ()
        assert second.unchanged_count == 1
