from __future__ import annotations

import sqlite3
from pathlib import Path

from findpaper.db import Database, DocumentSectionInput, build_fts5_query


def _make_folder(db: Database, tmp_path: Path, name: str = "papers") -> tuple[int, Path]:
    folder_dir = tmp_path / name
    folder_dir.mkdir(parents=True, exist_ok=True)
    return db.add_folder(folder_dir).folder.id, folder_dir


def _add_indexed_doc(
    db: Database,
    folder_id: int,
    file_path: Path,
    *,
    title: str,
    abstract: str,
    middle: str | None = None,
) -> int:
    doc = db.insert_document(
        folder_id=folder_id,
        file_path=file_path,
        mtime=1.0,
        file_size=100,
    )
    sections = [
        DocumentSectionInput("title_meta", f"Title: {title}"),
        DocumentSectionInput("abstract", abstract),
    ]
    if middle:
        sections.append(DocumentSectionInput("middle_filtered", middle))
    db.save_extraction_result(
        doc.id,
        total_pages=5,
        title=title,
        authors="Author A",
        year=2025,
        abstract=abstract,
        conclusion=None,
        sections=sections,
    )
    return doc.id


def test_fts5_trigger_sync_insert_update_delete(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    with Database(db_path) as db:
        fid, p = _make_folder(db, tmp_path)
        doc_id = _add_indexed_doc(
            db,
            fid,
            p / "quantum.pdf",
            title="Quantum Computing Survey",
            abstract="Quantum entanglement enables speedup in optimization.",
            middle="Hidden middle token xylophone_unique.",
        )

        # Default excludes middle_filtered
        assert len(db.search_sections_bm25("xylophone_unique")) == 0
        assert len(db.search_sections_bm25("xylophone_unique", include_middle=True)) == 1

        hits = db.search_sections_bm25("entanglement")
        assert len(hits) == 1
        assert hits[0].document_id == doc_id
        assert hits[0].score > 0.0

        # Update section via save_extraction_result
        db.save_extraction_result(
            doc_id,
            total_pages=5,
            title="Quantum Computing Survey",
            authors="Author A",
            year=2025,
            abstract="Photonic qubits replace trapped ions.",
            conclusion=None,
            sections=[
                DocumentSectionInput("title_meta", "Title: Quantum Computing Survey"),
                DocumentSectionInput("abstract", "Photonic qubits replace trapped ions."),
            ],
        )
        assert db.search_sections_bm25("entanglement") == []
        assert len(db.search_sections_bm25("photonic")) == 1

        # Delete document removes FTS5 entries
        db.delete_documents([doc_id])
        assert db.search_sections_bm25("photonic") == []
        assert (
            db._conn.execute("SELECT COUNT(*) FROM document_sections_fts_docsize").fetchone()[0]
            == 0
        )


def test_fts5_cascade_on_remove_folder(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    with Database(db_path) as db:
        fid, p = _make_folder(db, tmp_path)
        _add_indexed_doc(
            db,
            fid,
            p / "transformers.pdf",
            title="Attention Is All You Need",
            abstract="Self-attention replaces recurrence for sequence transduction.",
        )
        assert len(db.search_sections_bm25("transduction")) == 1

        db.remove_folder(fid)
        assert db.search_sections_bm25("transduction") == []
        assert (
            db._conn.execute("SELECT COUNT(*) FROM document_sections_fts_docsize").fetchone()[0]
            == 0
        )


def test_fts5_backfill_on_existing_db(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    folder_dir = tmp_path / "papers"
    folder_dir.mkdir()
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE watched_folders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT NOT NULL UNIQUE,
            added_at TEXT NOT NULL,
            last_synced_at TEXT
        );
        CREATE TABLE documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            folder_id INTEGER NOT NULL,
            file_path TEXT NOT NULL UNIQUE,
            file_name TEXT NOT NULL,
            mtime REAL NOT NULL,
            file_size INTEGER NOT NULL,
            content_hash TEXT,
            total_pages INTEGER,
            title TEXT,
            authors TEXT,
            year INTEGER,
            abstract TEXT,
            conclusion TEXT,
            llm_summary TEXT,
            keywords TEXT,
            index_status TEXT NOT NULL DEFAULT 'pending',
            skip_reason TEXT,
            enrichment_status TEXT NOT NULL DEFAULT 'pending',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE document_sections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id INTEGER NOT NULL,
            section_type TEXT NOT NULL,
            content TEXT NOT NULL,
            char_count INTEGER NOT NULL,
            updated_at TEXT NOT NULL
        );
        INSERT INTO watched_folders (path, added_at) VALUES ('/tmp/papers', '2026-01-01T00:00:00');
        INSERT INTO documents (
            folder_id, file_path, file_name, mtime, file_size,
            index_status, enrichment_status, created_at, updated_at
        ) VALUES (
            1, '/tmp/papers/old.pdf', 'old.pdf', 1.0, 100,
            'indexed', 'pending', '2026-01-01T00:00:00', '2026-01-01T00:00:00'
        );
        INSERT INTO document_sections (document_id, section_type, content, char_count, updated_at)
        VALUES (1, 'abstract', 'Legacy hybrid retrieval vector index.', 37, '2026-01-01T00:00:00');
        """
    )
    conn.commit()
    conn.close()

    with Database(db_path) as db:
        hits = db.search_sections_bm25("hybrid retrieval")
        assert len(hits) == 1
        assert hits[0].document_id == 1


def test_build_fts5_query_escapes_special_chars() -> None:
    assert build_fts5_query("") == ""
    assert build_fts5_query('--- ::: "*" ()') == ""
    q = build_fts5_query('Vi-En: "attention" (self-supervised)* AND neural')
    assert '"Vi"' in q
    assert '"En"' in q
    assert '"attention"' in q
    assert '"neural"' in q
    assert "*" not in q
    assert "(" not in q
    assert ":" not in q


def test_vietnamese_bm25_and_accent_insensitive_name_search(tmp_path: Path) -> None:
    db_path = tmp_path / "vi.db"
    with Database(db_path) as db:
        fid, p = _make_folder(db, tmp_path)
        _add_indexed_doc(
            db,
            fid,
            p / "tim_kiem_ngu_nghia.pdf",
            title="Tìm kiếm ngữ nghĩa đa ngôn ngữ",
            abstract="Phương pháp truy xuất thông tin song ngữ Việt Anh sử dụng vector dày đặc.",
        )

        # BM25 Vietnamese with diacritics
        hits = db.search_sections_bm25("truy xuất thông tin")
        assert len(hits) == 1

        # Accent-insensitive name/title match including Vietnamese d-stroke folding
        name_hits = db.search_documents_by_name("da ngon ngu")
        assert len(name_hits) == 1
        assert name_hits[0].document.file_name == "tim_kiem_ngu_nghia.pdf"

        # Special characters in BM25 query do not crash
        safe_hits = db.search_sections_bm25('truy-xuất: "thông*tin" (Việt/Anh)')
        assert len(safe_hits) == 1
