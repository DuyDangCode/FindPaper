from __future__ import annotations

import hashlib
import os
import threading
import time
from pathlib import Path

import pytest

from findpaper.db import Database, DocumentRecord, FolderNotFoundError
from findpaper.sync import (
    SKIP_REASON_FILE_TOO_LARGE,
    BackgroundSyncResult,
    BackgroundSyncWorker,
    SyncLockError,
    SyncProgress,
    acquire_sync_lock,
    compute_file_hash,
    compute_sync_diff,
    run_fast_sync,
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


def test_run_fast_sync_deletes_and_renames_immediately_leaving_added_modified_pending(
    tmp_path: Path,
) -> None:
    root = tmp_path / "papers"
    renamed_old = _write_pdf(root / "old_name.pdf", b"%PDF-1.4\nrename-me-unique\n")
    deleted_pdf = _write_pdf(root / "deleted.pdf", b"%PDF-1.4\ndelete-me\n")
    modified_pdf = _write_pdf(root / "modified.pdf", b"%PDF-1.4\nmod-v1\n")
    lock_path = tmp_path / "sync.lock"
    db_path = tmp_path / "findpaper.db"

    with Database(db_path) as db:
        db.add_folder(root)
        initial = sync_folders(db, lock_path=lock_path)
        by_name = {d.file_name: d for d in initial.added}

        with db._conn:
            db._conn.execute(
                "UPDATE documents SET title = ?, llm_summary = ?, index_status = 'indexed' "
                "WHERE id = ?",
                ("Kept Title", "Kept Summary", by_name["old_name.pdf"].id),
            )

        renamed_new = root / "new_name.pdf"
        renamed_old.rename(renamed_new)
        deleted_pdf.unlink()
        m_stat = modified_pdf.stat()
        modified_pdf.write_bytes(b"%PDF-1.4\nmod-v2-changed\n")
        os.utime(modified_pdf, (m_stat.st_atime, m_stat.st_mtime + 5.0))
        added_pdf = _write_pdf(root / "brand_new.pdf", b"%PDF-1.4\nbrand-new\n")

        fast = run_fast_sync(db, lock_path=lock_path)

        assert [d.file_path for d in fast.renamed] == [renamed_new]
        assert fast.renamed[0].title == "Kept Title"
        assert fast.renamed[0].llm_summary == "Kept Summary"
        assert [d.file_path for d in fast.deleted] == [deleted_pdf]
        assert db.get_document_by_path(deleted_pdf) is None
        assert [d.file_path for d in fast.pending_added] == [added_pdf]
        assert [c.disk_file.file_path for c in fast.pending_modified] == [modified_pdf]
        assert fast.has_background_work is True
        assert db.get_document_by_path(added_pdf) is None


def test_run_fast_sync_does_not_hash_unrelated_added_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "papers"
    _write_pdf(root / "new_a.pdf", b"%PDF-1.4\na\n")
    _write_pdf(root / "new_b.pdf", b"%PDF-1.4\nb\n")
    lock_path = tmp_path / "sync.lock"

    hash_calls = 0

    def counting_hash(path: Path, *, chunk_size: int = 65536) -> str:
        nonlocal hash_calls
        hash_calls += 1
        return compute_file_hash(path, chunk_size=chunk_size)

    monkeypatch.setattr("findpaper.sync.compute_file_hash", counting_hash)

    with Database(tmp_path / "findpaper.db") as db:
        db.add_folder(root)
        fast = run_fast_sync(db, lock_path=lock_path)

    assert len(fast.pending_added) == 2
    assert hash_calls == 0


def test_background_sync_worker_processes_fast_result_and_invokes_hooks(tmp_path: Path) -> None:
    root = tmp_path / "papers"
    pdf_a = _write_pdf(root / "a.pdf", b"%PDF-1.4\na\n")
    pdf_b = _write_pdf(root / "b.pdf", b"%PDF-1.4\nb\n")
    lock_path = tmp_path / "sync.lock"
    db_path = tmp_path / "findpaper.db"

    with Database(db_path) as db:
        db.add_folder(root)
        fast = run_fast_sync(db, lock_path=lock_path)

    main_tid = threading.get_ident()
    worker_tids: set[int] = set()
    progress_events: list[SyncProgress] = []
    completed_results: list[BackgroundSyncResult] = []

    def processor(bg_db: Database, doc: DocumentRecord) -> None:
        worker_tids.add(threading.get_ident())
        with bg_db._conn:
            bg_db._conn.execute(
                "UPDATE documents SET index_status = 'indexed' WHERE id = ?",
                (doc.id,),
            )

    worker = BackgroundSyncWorker(
        db_path=db_path,
        lock_path=lock_path,
        fast_result=fast,
        on_process_pending=processor,
        on_progress=progress_events.append,
        on_complete=completed_results.append,
    )
    worker.start()
    result = worker.wait(timeout=5.0)

    assert result is not None
    assert result.status == "completed"
    assert result.processed_count == 2
    assert result.process_errors == ()
    assert result.report is not None
    assert {d.file_path for d in result.report.added} == {pdf_a, pdf_b}
    assert worker_tids and main_tid not in worker_tids
    assert len(completed_results) == 1
    assert any(p.phase == "syncing" for p in progress_events)
    assert any(p.phase == "processing" for p in progress_events)
    assert progress_events[-1].phase == "done"

    with Database(db_path) as db:
        docs = db.list_documents()
        assert len(docs) == 2
        assert all(d.index_status == "indexed" for d in docs)


def test_background_sync_worker_standalone_and_resumes_existing_pending(tmp_path: Path) -> None:
    root = tmp_path / "papers"
    existing_pdf = _write_pdf(root / "existing_pending.pdf", b"%PDF-1.4\nexisting\n")
    lock_path = tmp_path / "sync.lock"
    db_path = tmp_path / "findpaper.db"

    with Database(db_path) as db:
        folder = db.add_folder(root).folder
        stat = existing_pdf.stat()
        db.insert_document(
            folder_id=folder.id,
            file_path=existing_pdf,
            mtime=stat.st_mtime,
            file_size=stat.st_size,
            content_hash=compute_file_hash(existing_pdf),
            index_status="pending",
        )

    new_pdf = _write_pdf(root / "new_file.pdf", b"%PDF-1.4\nnew\n")
    seen_paths: list[Path] = []

    def processor(bg_db: Database, doc: DocumentRecord) -> None:
        seen_paths.append(doc.file_path)
        with bg_db._conn:
            bg_db._conn.execute(
                "UPDATE documents SET index_status = 'indexed' WHERE id = ?",
                (doc.id,),
            )

    worker = BackgroundSyncWorker(
        db_path=db_path,
        lock_path=lock_path,
        fast_result=None,
        on_process_pending=processor,
    )
    worker.start()
    result = worker.wait(timeout=5.0)

    assert result is not None
    assert result.status == "completed"
    assert result.processed_count == 2
    assert set(seen_paths) == {existing_pdf, new_pdf}


def test_background_sync_worker_continues_on_processor_error(tmp_path: Path) -> None:
    root = tmp_path / "papers"
    bad_pdf = _write_pdf(root / "bad.pdf", b"%PDF-1.4\nbad\n")
    good_pdf = _write_pdf(root / "good.pdf", b"%PDF-1.4\ngood\n")
    lock_path = tmp_path / "sync.lock"
    db_path = tmp_path / "findpaper.db"

    with Database(db_path) as db:
        db.add_folder(root)

    def processor(bg_db: Database, doc: DocumentRecord) -> None:
        if doc.file_path == bad_pdf:
            raise ValueError("corrupt pdf")
        with bg_db._conn:
            bg_db._conn.execute(
                "UPDATE documents SET index_status = 'indexed' WHERE id = ?",
                (doc.id,),
            )

    worker = BackgroundSyncWorker(
        db_path=db_path,
        lock_path=lock_path,
        on_process_pending=processor,
    )
    worker.start()
    result = worker.wait(timeout=5.0)

    assert result is not None
    assert result.status == "completed"
    assert result.processed_count == 1
    assert len(result.process_errors) == 1
    assert "corrupt pdf" in result.process_errors[0][1]

    with Database(db_path) as db:
        good_doc = db.get_document_by_path(good_pdf)
        assert good_doc is not None
        assert good_doc.index_status == "indexed"


def test_background_sync_worker_supports_cancel(tmp_path: Path) -> None:
    root = tmp_path / "papers"
    _write_pdf(root / "p1.pdf", b"%PDF-1.4\n1\n")
    _write_pdf(root / "p2.pdf", b"%PDF-1.4\n2\n")
    _write_pdf(root / "p3.pdf", b"%PDF-1.4\n3\n")
    lock_path = tmp_path / "sync.lock"
    db_path = tmp_path / "findpaper.db"

    with Database(db_path) as db:
        db.add_folder(root)

    started_first = threading.Event()
    release_first = threading.Event()
    processed_ids: list[int] = []

    def processor(_bg_db: Database, doc: DocumentRecord) -> None:
        processed_ids.append(doc.id)
        if len(processed_ids) == 1:
            started_first.set()
            assert release_first.wait(timeout=2.0)

    worker = BackgroundSyncWorker(
        db_path=db_path,
        lock_path=lock_path,
        on_process_pending=processor,
    )
    worker.start()
    assert started_first.wait(timeout=2.0)
    worker.cancel()
    release_first.set()

    result = worker.wait(timeout=5.0)
    assert result is not None
    assert result.status == "cancelled"
    assert worker.is_cancelled is True
    assert len(processed_ids) == 1


def test_background_sync_worker_reports_locked_when_lock_held(tmp_path: Path) -> None:
    root = tmp_path / "papers"
    _write_pdf(root / "p.pdf", b"%PDF-1.4\np\n")
    lock_path = tmp_path / "sync.lock"
    db_path = tmp_path / "findpaper.db"

    with Database(db_path) as db:
        db.add_folder(root)

    with acquire_sync_lock(lock_path):
        worker = BackgroundSyncWorker(
            db_path=db_path,
            lock_path=lock_path,
            lock_timeout=0.0,
        )
        worker.start()
        result = worker.wait(timeout=5.0)

    assert result is not None
    assert result.status == "locked"
    assert isinstance(result.error, SyncLockError)


def test_sync_records_read_errors_and_ignores_vanished_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    root = tmp_path / "papers"
    ok_pdf = _write_pdf(root / "ok.pdf", b"%PDF-1.4\nok\n")
    denied_pdf = _write_pdf(root / "denied.pdf", b"%PDF-1.4\ndenied\n")
    vanished_pdf = _write_pdf(root / "vanished.pdf", b"%PDF-1.4\ngone\n")
    lock_path = tmp_path / "sync.lock"

    real_hash = compute_file_hash

    def fake_hash(path: Path, *, chunk_size: int = 65536) -> str:
        if path == denied_pdf:
            raise PermissionError("permission denied")
        if path == vanished_pdf:
            raise FileNotFoundError("gone")
        return real_hash(path, chunk_size=chunk_size)

    monkeypatch.setattr("findpaper.sync.compute_file_hash", fake_hash)

    with Database(tmp_path / "findpaper.db") as db:
        db.add_folder(root)
        with caplog.at_level("WARNING"):
            report = sync_folders(db, lock_path=lock_path)

    assert [d.file_path for d in report.added] == [ok_pdf]
    assert len(report.read_errors) == 1
    assert report.read_errors[0][0] == denied_pdf
    assert "permission denied" in report.read_errors[0][1]
    assert "denied.pdf" in caplog.text


def test_background_sync_worker_propagates_read_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "papers"
    ok_pdf = _write_pdf(root / "ok.pdf", b"%PDF-1.4\nok\n")
    denied_pdf = _write_pdf(root / "denied.pdf", b"%PDF-1.4\ndenied\n")
    lock_path = tmp_path / "sync.lock"
    db_path = tmp_path / "findpaper.db"

    real_hash = compute_file_hash

    def fake_hash(path: Path, *, chunk_size: int = 65536) -> str:
        if path == denied_pdf:
            raise PermissionError("permission denied")
        return real_hash(path, chunk_size=chunk_size)

    monkeypatch.setattr("findpaper.sync.compute_file_hash", fake_hash)

    with Database(db_path) as db:
        db.add_folder(root)
        fast = run_fast_sync(db, lock_path=lock_path)

    worker = BackgroundSyncWorker(
        db_path=db_path,
        lock_path=lock_path,
        fast_result=fast,
    )
    worker.start()
    result = worker.wait(timeout=5.0)

    assert result is not None
    assert result.status == "completed"
    assert result.report is not None
    assert [d.file_path for d in result.report.added] == [ok_pdf]
    assert len(result.report.read_errors) == 1
    assert result.report.read_errors[0][0] == denied_pdf
