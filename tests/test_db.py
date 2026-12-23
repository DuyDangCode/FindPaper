from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from findpaper.db import (
    Database,
    FolderAlreadyWatchedError,
    FolderNotFoundError,
    InvalidFolderError,
    NestedFolderError,
)


def _insert_dummy_doc(
    db: Database,
    folder_id: int,
    file_path: Path,
    *,
    index_status: str = "indexed",
    enrichment_status: str = "pending",
) -> None:
    now = "2026-12-21T00:00:00+00:00"
    with db._conn:
        db._conn.execute(
            """
            INSERT INTO documents (
                folder_id, file_path, file_name, mtime, file_size,
                index_status, enrichment_status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                folder_id,
                str(file_path),
                file_path.name,
                1.0,
                100,
                index_status,
                enrichment_status,
                now,
                now,
            ),
        )


def test_db_initializes_wal_and_foreign_keys(tmp_path: Path) -> None:
    db_path = tmp_path / "findpaper.db"
    with Database(db_path) as db:
        mode = db._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        fk = db._conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert int(fk) == 1


def test_add_folder_registers_and_counts_pdfs_recursively(tmp_path: Path) -> None:
    papers = tmp_path / "papers"
    sub = papers / "2026"
    sub.mkdir(parents=True)
    (papers / "a.pdf").write_bytes(b"%PDF-1.4")
    (sub / "b.PDF").write_bytes(b"%PDF-1.4")
    (sub / "notes.txt").write_text("ignore", encoding="utf-8")

    with Database(tmp_path / "findpaper.db") as db:
        res = db.add_folder(papers)
        assert res.folder.path == papers.resolve()
        assert res.absorbed_children == ()
        assert res.pdf_count == 2
        assert res.folder.exists_on_disk is True


def test_add_folder_normalizes_symlink(tmp_path: Path) -> None:
    real_dir = tmp_path / "real_papers"
    real_dir.mkdir()
    link_dir = tmp_path / "papers_link"
    link_dir.symlink_to(real_dir)

    with Database(tmp_path / "findpaper.db") as db:
        res = db.add_folder(link_dir)
        assert res.folder.path == real_dir.resolve()


def test_add_folder_invalid_paths(tmp_path: Path) -> None:
    regular_file = tmp_path / "file.pdf"
    regular_file.write_bytes(b"%PDF")

    with Database(tmp_path / "findpaper.db") as db:
        with pytest.raises(InvalidFolderError, match="không tồn tại"):
            db.add_folder(tmp_path / "missing")
        with pytest.raises(InvalidFolderError, match="không phải là thư mục"):
            db.add_folder(regular_file)


def test_add_folder_duplicate_raises(tmp_path: Path) -> None:
    papers = tmp_path / "papers"
    papers.mkdir()

    with Database(tmp_path / "findpaper.db") as db:
        db.add_folder(papers)
        with pytest.raises(FolderAlreadyWatchedError) as exc_info:
            db.add_folder(papers)
        assert exc_info.value.folder.path == papers.resolve()


def test_add_folder_nested_child_rejected_but_sibling_allowed(tmp_path: Path) -> None:
    papers = tmp_path / "papers"
    child = papers / "sub"
    sibling = tmp_path / "papers_2026"
    child.mkdir(parents=True)
    sibling.mkdir()

    with Database(tmp_path / "findpaper.db") as db:
        parent_res = db.add_folder(papers)
        with pytest.raises(NestedFolderError) as exc_info:
            db.add_folder(child)
        assert exc_info.value.parent.id == parent_res.folder.id

        sibling_res = db.add_folder(sibling)
        assert sibling_res.folder.path == sibling.resolve()


def test_add_folder_auto_absorbs_children_and_reassigns_docs(tmp_path: Path) -> None:
    parent = tmp_path / "papers"
    child_a = parent / "2025"
    child_b = parent / "2026"
    child_a.mkdir(parents=True)
    child_b.mkdir(parents=True)

    with Database(tmp_path / "findpaper.db") as db:
        res_a = db.add_folder(child_a)
        res_b = db.add_folder(child_b)
        _insert_dummy_doc(db, res_a.folder.id, child_a / "a.pdf")
        _insert_dummy_doc(db, res_b.folder.id, child_b / "b.pdf")

        res_parent = db.add_folder(parent)
        assert {c.id for c in res_parent.absorbed_children} == {
            res_a.folder.id,
            res_b.folder.id,
        }

        folders = db.list_folders()
        assert len(folders) == 1
        assert folders[0].id == res_parent.folder.id
        assert folders[0].doc_count == 2


def test_remove_folder_by_id_path_and_missing_disk_dir(tmp_path: Path) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    real_pdf = dir_a / "keep_me.pdf"
    real_pdf.write_bytes(b"%PDF")

    with Database(tmp_path / "findpaper.db") as db:
        res_a = db.add_folder(dir_a)
        res_b = db.add_folder(dir_b)
        _insert_dummy_doc(db, res_a.folder.id, real_pdf)

        removed_a = db.remove_folder(str(res_a.folder.id))
        assert removed_a.folder.id == res_a.folder.id
        assert removed_a.removed_doc_count == 1
        assert real_pdf.exists()

        dir_b.rmdir()
        removed_b = db.remove_folder(dir_b)
        assert removed_b.folder.id == res_b.folder.id
        assert removed_b.removed_doc_count == 0
        assert db.list_folders() == []


def test_remove_folder_not_found(tmp_path: Path) -> None:
    with Database(tmp_path / "findpaper.db") as db, pytest.raises(FolderNotFoundError):
        db.remove_folder("999")


def test_status_summary_aggregates_all_states(tmp_path: Path) -> None:
    ok_dir = tmp_path / "ok"
    missing_dir = tmp_path / "gone"
    ok_dir.mkdir()
    missing_dir.mkdir()
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("", encoding="utf-8")

    with Database(tmp_path / "findpaper.db") as db:
        res_ok = db.add_folder(ok_dir)
        db.add_folder(missing_dir)
        missing_dir.rmdir()

        _insert_dummy_doc(
            db, res_ok.folder.id, ok_dir / "1.pdf", index_status="indexed", enrichment_status="done"
        )
        _insert_dummy_doc(db, res_ok.folder.id, ok_dir / "2.pdf", index_status="skipped")
        _insert_dummy_doc(db, res_ok.folder.id, ok_dir / "3.pdf", index_status="error")
        _insert_dummy_doc(db, res_ok.folder.id, ok_dir / "4.pdf", index_status="pending")

        summary = db.get_status_summary(cfg_path)
        assert summary.folder_count == 2
        assert summary.missing_folder_count == 1
        assert summary.total_docs == 4
        assert summary.indexed_docs == 1
        assert summary.skipped_docs == 1
        assert summary.error_docs == 1
        assert summary.pending_docs == 1
        assert summary.enriched_docs == 1
        assert summary.db_size_bytes > 0
        assert summary.config_exists is True
        assert isinstance(db._conn, sqlite3.Connection)


def test_db_creates_content_hash_index(tmp_path: Path) -> None:
    with Database(tmp_path / "findpaper.db") as db:
        row = db._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND name = ?",
            ("idx_documents_content_hash",),
        ).fetchone()
        assert row is not None


def test_document_crud_and_sync_helpers(tmp_path: Path) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()

    with Database(tmp_path / "findpaper.db") as db:
        folder_a = db.add_folder(dir_a).folder
        folder_b = db.add_folder(dir_b).folder

        doc_a = db.insert_document(
            folder_id=folder_a.id,
            file_path=dir_a / "paper1.pdf",
            mtime=100.0,
            file_size=1024,
            content_hash="hash1",
        )
        doc_b = db.insert_document(
            folder_id=folder_b.id,
            file_path=dir_b / "paper2.pdf",
            mtime=200.0,
            file_size=2048,
            content_hash="hash2",
            index_status="skipped",
            skip_reason="file_too_large",
        )

        assert doc_a.file_name == "paper1.pdf"
        assert doc_a.index_status == "pending"
        assert doc_b.index_status == "skipped"
        assert doc_b.skip_reason == "file_too_large"

        assert len(db.list_documents()) == 2
        assert [d.id for d in db.list_documents(folder_id=folder_a.id)] == [doc_a.id]
        assert db.get_document_by_id(doc_a.id) == doc_a
        assert db.get_document_by_path(dir_a / "paper1.pdf") == doc_a

        # Populate metadata/LLM fields to verify relocate & touch preserve them
        with db._conn:
            db._conn.execute(
                """
                UPDATE documents
                SET title = ?, llm_summary = ?, keywords = ?,
                    index_status = 'indexed', enrichment_status = 'done'
                WHERE id = ?
                """,
                ("Attention Is All You Need", "Transformer summary", "attention,nlp", doc_a.id),
            )

        relocated = db.relocate_document(
            doc_a.id,
            folder_id=folder_b.id,
            new_path=dir_b / "renamed.pdf",
            mtime=150.0,
            file_size=1024,
        )
        assert relocated is not None
        assert relocated.folder_id == folder_b.id
        assert relocated.file_path == dir_b / "renamed.pdf"
        assert relocated.file_name == "renamed.pdf"
        assert relocated.title == "Attention Is All You Need"
        assert relocated.llm_summary == "Transformer summary"
        assert relocated.keywords == "attention,nlp"
        assert relocated.content_hash == "hash1"
        assert relocated.index_status == "indexed"
        assert relocated.enrichment_status == "done"

        touched = db.touch_document_stat(doc_a.id, mtime=160.0, file_size=1024)
        assert touched is not None
        assert touched.mtime == 160.0
        assert touched.content_hash == "hash1"
        assert touched.index_status == "indexed"
        assert touched.enrichment_status == "done"

        modified = db.mark_document_modified(
            doc_a.id,
            mtime=300.0,
            file_size=4096,
            content_hash="hash1_v2",
        )
        assert modified is not None
        assert modified.mtime == 300.0
        assert modified.file_size == 4096
        assert modified.content_hash == "hash1_v2"
        assert modified.index_status == "pending"
        assert modified.enrichment_status == "pending"

        assert db.delete_documents([]) == 0
        assert db.delete_documents([doc_a.id, doc_b.id]) == 2
        assert db.list_documents() == []


def test_update_folder_last_synced(tmp_path: Path) -> None:
    papers = tmp_path / "papers"
    papers.mkdir()
    cfg_path = tmp_path / "config.toml"

    with Database(tmp_path / "findpaper.db") as db:
        folder = db.add_folder(papers).folder
        assert folder.last_synced_at is None

        ts = "2026-12-22T09:00:00+00:00"
        db.update_folder_last_synced(folder.id, synced_at=ts)

        updated = db.get_folder_by_id(folder.id)
        assert updated is not None
        assert updated.last_synced_at == ts
        assert db.get_status_summary(cfg_path).last_synced_at == ts


def test_document_check_constraints_reject_invalid_values(tmp_path: Path) -> None:
    papers = tmp_path / "papers"
    papers.mkdir()

    with Database(tmp_path / "findpaper.db") as db:
        folder = db.add_folder(papers).folder

        with pytest.raises(sqlite3.IntegrityError):
            db.insert_document(
                folder_id=folder.id,
                file_path=papers / "neg.pdf",
                mtime=1.0,
                file_size=-1,
            )

        with pytest.raises(sqlite3.IntegrityError):
            db.insert_document(
                folder_id=folder.id,
                file_path=papers / "bad_idx.pdf",
                mtime=1.0,
                file_size=100,
                index_status="invalid",  # type: ignore[arg-type]
            )

        with pytest.raises(sqlite3.IntegrityError):
            db.insert_document(
                folder_id=folder.id,
                file_path=papers / "bad_enrich.pdf",
                mtime=1.0,
                file_size=100,
                enrichment_status="invalid",  # type: ignore[arg-type]
            )
