from __future__ import annotations

import os
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

IndexStatus = Literal["pending", "indexed", "skipped", "error"]
EnrichmentStatus = Literal["pending", "done", "error", "skipped"]
SectionType = Literal[
    "title_meta",
    "abstract",
    "conclusion",
    "middle_filtered",
    "llm_enrichment",
    "fallback_head",
    "fallback_tail",
]


class FolderError(Exception):
    """Base exception for folder management errors."""


class InvalidFolderError(FolderError):
    """Raised when a path does not exist or is not a directory."""


class FolderAlreadyWatchedError(FolderError):
    """Raised when attempting to add a folder that is already registered."""

    def __init__(self, folder: WatchedFolder, message: str) -> None:
        super().__init__(message)
        self.folder = folder


class NestedFolderError(FolderError):
    """Raised when a folder is already covered by a registered parent folder."""

    def __init__(self, parent: WatchedFolder, message: str) -> None:
        super().__init__(message)
        self.parent = parent


class FolderNotFoundError(FolderError):
    """Raised when a folder cannot be found in the index."""


@dataclass(frozen=True, slots=True)
class WatchedFolder:
    id: int
    path: Path
    added_at: str
    last_synced_at: str | None
    doc_count: int = 0
    indexed_count: int = 0
    skipped_count: int = 0
    error_count: int = 0

    @property
    def exists_on_disk(self) -> bool:
        return self.path.is_dir()


@dataclass(frozen=True, slots=True)
class AddFolderResult:
    folder: WatchedFolder
    absorbed_children: tuple[WatchedFolder, ...] = ()
    pdf_count: int = 0


@dataclass(frozen=True, slots=True)
class RemoveFolderResult:
    folder: WatchedFolder
    removed_doc_count: int


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    id: int
    folder_id: int
    file_path: Path
    file_name: str
    mtime: float
    file_size: int
    content_hash: str | None
    total_pages: int | None
    title: str | None
    authors: str | None
    year: int | None
    abstract: str | None
    conclusion: str | None
    llm_summary: str | None
    keywords: str | None
    index_status: str
    skip_reason: str | None
    enrichment_status: str
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class DocumentSectionInput:
    section_type: SectionType
    content: str


@dataclass(frozen=True, slots=True)
class DocumentSectionRecord:
    id: int
    document_id: int
    section_type: str
    content: str
    char_count: int
    updated_at: str


@dataclass(frozen=True, slots=True)
class IndexStatusSummary:
    folder_count: int
    missing_folder_count: int
    total_docs: int
    indexed_docs: int
    skipped_docs: int
    error_docs: int
    pending_docs: int
    enriched_docs: int
    db_path: Path
    db_size_bytes: int
    config_path: Path
    config_exists: bool
    last_synced_at: str | None


def normalize_folder_path(raw_path: str | Path) -> Path:
    """Expand user tilde and resolve symlinks/relative segments."""
    return Path(raw_path).expanduser().resolve()


def count_pdfs_in_dir(root: Path) -> int:
    """Recursively count PDF files under root (case-insensitive extension)."""
    total = 0
    for _, _, files in os.walk(root):
        for name in files:
            if name.lower().endswith(".pdf"):
                total += 1
    return total


_FOLDER_SELECT_SQL = """
SELECT
    wf.id,
    wf.path,
    wf.added_at,
    wf.last_synced_at,
    COUNT(d.id) AS doc_count,
    COALESCE(SUM(CASE WHEN d.index_status = 'indexed' THEN 1 ELSE 0 END), 0) AS indexed_count,
    COALESCE(SUM(CASE WHEN d.index_status = 'skipped' THEN 1 ELSE 0 END), 0) AS skipped_count,
    COALESCE(SUM(CASE WHEN d.index_status = 'error' THEN 1 ELSE 0 END), 0) AS error_count
FROM watched_folders wf
LEFT JOIN documents d ON d.folder_id = wf.id
"""


def _row_to_watched_folder(row: sqlite3.Row) -> WatchedFolder:
    return WatchedFolder(
        id=int(row["id"]),
        path=Path(row["path"]),
        added_at=str(row["added_at"]),
        last_synced_at=row["last_synced_at"],
        doc_count=int(row["doc_count"]),
        indexed_count=int(row["indexed_count"]),
        skipped_count=int(row["skipped_count"]),
        error_count=int(row["error_count"]),
    )


def _row_to_document_record(row: sqlite3.Row) -> DocumentRecord:
    return DocumentRecord(
        id=int(row["id"]),
        folder_id=int(row["folder_id"]),
        file_path=Path(row["file_path"]),
        file_name=str(row["file_name"]),
        mtime=float(row["mtime"]),
        file_size=int(row["file_size"]),
        content_hash=row["content_hash"],
        total_pages=row["total_pages"],
        title=row["title"],
        authors=row["authors"],
        year=row["year"],
        abstract=row["abstract"],
        conclusion=row["conclusion"],
        llm_summary=row["llm_summary"],
        keywords=row["keywords"],
        index_status=str(row["index_status"]),
        skip_reason=row["skip_reason"],
        enrichment_status=str(row["enrichment_status"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_document_section(row: sqlite3.Row) -> DocumentSectionRecord:
    return DocumentSectionRecord(
        id=int(row["id"]),
        document_id=int(row["document_id"]),
        section_type=str(row["section_type"]),
        content=str(row["content"]),
        char_count=int(row["char_count"]),
        updated_at=str(row["updated_at"]),
    )


class Database:
    """SQLite storage layer for watched folders and indexed PDF metadata."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA busy_timeout = 5000;")
        self._init_schema()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS watched_folders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    path TEXT NOT NULL UNIQUE,
                    added_at TEXT NOT NULL,
                    last_synced_at TEXT
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    folder_id INTEGER NOT NULL,
                    file_path TEXT NOT NULL UNIQUE,
                    file_name TEXT NOT NULL,
                    mtime REAL NOT NULL,
                    file_size INTEGER NOT NULL CHECK (file_size >= 0),
                    content_hash TEXT,
                    total_pages INTEGER,
                    title TEXT,
                    authors TEXT,
                    year INTEGER,
                    abstract TEXT,
                    conclusion TEXT,
                    llm_summary TEXT,
                    keywords TEXT,
                    index_status TEXT NOT NULL DEFAULT 'pending'
                        CHECK (index_status IN ('pending', 'indexed', 'skipped', 'error')),
                    skip_reason TEXT,
                    enrichment_status TEXT NOT NULL DEFAULT 'pending'
                        CHECK (enrichment_status IN ('pending', 'done', 'error', 'skipped')),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (folder_id) REFERENCES watched_folders(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_documents_folder_id ON documents(folder_id);
                CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(index_status);
                CREATE INDEX IF NOT EXISTS idx_documents_content_hash ON documents(content_hash);

                CREATE TABLE IF NOT EXISTS document_sections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL,
                    section_type TEXT NOT NULL
                        CHECK (section_type IN (
                            'title_meta',
                            'abstract',
                            'conclusion',
                            'middle_filtered',
                            'llm_enrichment',
                            'fallback_head',
                            'fallback_tail'
                        )),
                    content TEXT NOT NULL,
                    char_count INTEGER NOT NULL CHECK (char_count >= 0),
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
                    UNIQUE (document_id, section_type)
                );

                CREATE INDEX IF NOT EXISTS idx_document_sections_doc_id
                    ON document_sections(document_id);
                """
            )

    def list_folders(self) -> list[WatchedFolder]:
        rows = self._conn.execute(
            f"{_FOLDER_SELECT_SQL} GROUP BY wf.id ORDER BY wf.id ASC"
        ).fetchall()
        return [_row_to_watched_folder(row) for row in rows]

    def get_folder_by_id(self, folder_id: int) -> WatchedFolder | None:
        row = self._conn.execute(
            f"{_FOLDER_SELECT_SQL} WHERE wf.id = ? GROUP BY wf.id",
            (folder_id,),
        ).fetchone()
        return _row_to_watched_folder(row) if row is not None else None

    def get_folder_by_path(self, path: Path) -> WatchedFolder | None:
        row = self._conn.execute(
            f"{_FOLDER_SELECT_SQL} WHERE wf.path = ? GROUP BY wf.id",
            (str(path),),
        ).fetchone()
        return _row_to_watched_folder(row) if row is not None else None

    def add_folder(self, raw_path: str | Path) -> AddFolderResult:
        target = normalize_folder_path(raw_path)
        if not target.exists():
            raise InvalidFolderError(f"Đường dẫn không tồn tại: {target}")
        if not target.is_dir():
            raise InvalidFolderError(f"Đường dẫn không phải là thư mục: {target}")

        existing_folders = self.list_folders()
        for existing in existing_folders:
            if existing.path == target:
                raise FolderAlreadyWatchedError(
                    existing, f"Thư mục đã được đăng ký: {target}"
                )
            if target.is_relative_to(existing.path):
                raise NestedFolderError(
                    existing,
                    f"Thư mục {target} đã nằm trong thư mục gốc {existing.path}",
                )

        children = [f for f in existing_folders if f.path.is_relative_to(target)]
        now = datetime.now(UTC).isoformat()

        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO watched_folders (path, added_at) VALUES (?, ?)",
                (str(target), now),
            )
            assert cur.lastrowid is not None
            new_id = int(cur.lastrowid)

            if children:
                child_ids = [c.id for c in children]
                placeholders = ",".join("?" for _ in child_ids)
                self._conn.execute(
                    f"UPDATE documents SET folder_id = ? WHERE folder_id IN ({placeholders})",
                    [new_id, *child_ids],
                )
                self._conn.execute(
                    f"DELETE FROM watched_folders WHERE id IN ({placeholders})",
                    child_ids,
                )

        new_folder = self.get_folder_by_id(new_id)
        assert new_folder is not None
        pdf_count = count_pdfs_in_dir(target)
        return AddFolderResult(
            folder=new_folder,
            absorbed_children=tuple(children),
            pdf_count=pdf_count,
        )

    def remove_folder(self, target: str | Path) -> RemoveFolderResult:
        raw_str = str(target).strip()
        folder: WatchedFolder | None = None
        if raw_str.isdigit():
            folder = self.get_folder_by_id(int(raw_str))
        if folder is None and raw_str:
            folder = self.get_folder_by_path(normalize_folder_path(raw_str))
        if folder is None:
            raise FolderNotFoundError(f"Không tìm thấy thư mục trong chỉ mục: {raw_str}")

        with self._conn:
            count_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM documents WHERE folder_id = ?",
                (folder.id,),
            ).fetchone()
            removed_doc_count = int(count_row["cnt"]) if count_row is not None else 0
            self._conn.execute("DELETE FROM watched_folders WHERE id = ?", (folder.id,))

        return RemoveFolderResult(folder=folder, removed_doc_count=removed_doc_count)

    def get_status_summary(self, config_path: Path) -> IndexStatusSummary:
        folders = self.list_folders()
        missing_folder_count = sum(1 for f in folders if not f.exists_on_disk)
        synced_times = [f.last_synced_at for f in folders if f.last_synced_at is not None]
        last_synced_at = max(synced_times) if synced_times else None

        doc_row = self._conn.execute(
            """
            SELECT
                COUNT(*) AS total_docs,
                COALESCE(SUM(CASE WHEN index_status = 'indexed' THEN 1 ELSE 0 END), 0)
                    AS indexed_docs,
                COALESCE(SUM(CASE WHEN index_status = 'skipped' THEN 1 ELSE 0 END), 0)
                    AS skipped_docs,
                COALESCE(SUM(CASE WHEN index_status = 'error' THEN 1 ELSE 0 END), 0)
                    AS error_docs,
                COALESCE(SUM(CASE WHEN index_status = 'pending' THEN 1 ELSE 0 END), 0)
                    AS pending_docs,
                COALESCE(SUM(CASE WHEN enrichment_status = 'done' THEN 1 ELSE 0 END), 0)
                    AS enriched_docs
            FROM documents
            """
        ).fetchone()
        assert doc_row is not None

        db_size_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        return IndexStatusSummary(
            folder_count=len(folders),
            missing_folder_count=missing_folder_count,
            total_docs=int(doc_row["total_docs"]),
            indexed_docs=int(doc_row["indexed_docs"]),
            skipped_docs=int(doc_row["skipped_docs"]),
            error_docs=int(doc_row["error_docs"]),
            pending_docs=int(doc_row["pending_docs"]),
            enriched_docs=int(doc_row["enriched_docs"]),
            db_path=self.db_path,
            db_size_bytes=db_size_bytes,
            config_path=config_path,
            config_exists=config_path.exists(),
            last_synced_at=last_synced_at,
        )

    def list_documents(self, folder_id: int | None = None) -> list[DocumentRecord]:
        if folder_id is None:
            rows = self._conn.execute("SELECT * FROM documents ORDER BY id ASC").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM documents WHERE folder_id = ? ORDER BY id ASC",
                (folder_id,),
            ).fetchall()
        return [_row_to_document_record(row) for row in rows]

    def list_pending_documents(self, folder_id: int | None = None) -> list[DocumentRecord]:
        if folder_id is None:
            rows = self._conn.execute(
                "SELECT * FROM documents WHERE index_status = 'pending' ORDER BY id ASC"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM documents WHERE index_status = 'pending' AND folder_id = ? "
                "ORDER BY id ASC",
                (folder_id,),
            ).fetchall()
        return [_row_to_document_record(row) for row in rows]

    def get_document_sections(self, doc_id: int) -> list[DocumentSectionRecord]:
        rows = self._conn.execute(
            "SELECT * FROM document_sections WHERE document_id = ? ORDER BY id ASC",
            (doc_id,),
        ).fetchall()
        return [_row_to_document_section(row) for row in rows]

    def get_document_by_id(self, doc_id: int) -> DocumentRecord | None:
        row = self._conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return _row_to_document_record(row) if row is not None else None

    def get_document_by_path(self, file_path: Path | str) -> DocumentRecord | None:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE file_path = ?",
            (str(file_path),),
        ).fetchone()
        return _row_to_document_record(row) if row is not None else None

    def insert_document(
        self,
        *,
        folder_id: int,
        file_path: Path,
        mtime: float,
        file_size: int,
        content_hash: str | None = None,
        index_status: IndexStatus = "pending",
        skip_reason: str | None = None,
        enrichment_status: EnrichmentStatus = "pending",
    ) -> DocumentRecord:
        now = datetime.now(UTC).isoformat()
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO documents (
                    folder_id, file_path, file_name, mtime, file_size,
                    content_hash, index_status, skip_reason, enrichment_status,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    folder_id,
                    str(file_path),
                    file_path.name,
                    mtime,
                    file_size,
                    content_hash,
                    index_status,
                    skip_reason,
                    enrichment_status,
                    now,
                    now,
                ),
            )
            assert cur.lastrowid is not None
            new_id = int(cur.lastrowid)

        doc = self.get_document_by_id(new_id)
        assert doc is not None
        return doc

    def relocate_document(
        self,
        doc_id: int,
        *,
        folder_id: int,
        new_path: Path,
        mtime: float,
        file_size: int,
    ) -> DocumentRecord | None:
        now = datetime.now(UTC).isoformat()
        with self._conn:
            self._conn.execute(
                """
                UPDATE documents
                SET folder_id = ?, file_path = ?, file_name = ?,
                    mtime = ?, file_size = ?, updated_at = ?
                WHERE id = ?
                """,
                (folder_id, str(new_path), new_path.name, mtime, file_size, now, doc_id),
            )
        return self.get_document_by_id(doc_id)

    def touch_document_stat(
        self,
        doc_id: int,
        *,
        mtime: float,
        file_size: int,
        content_hash: str | None = None,
    ) -> DocumentRecord | None:
        now = datetime.now(UTC).isoformat()
        with self._conn:
            self._conn.execute(
                """
                UPDATE documents
                SET mtime = ?, file_size = ?,
                    content_hash = COALESCE(?, content_hash),
                    updated_at = ?
                WHERE id = ?
                """,
                (mtime, file_size, content_hash, now, doc_id),
            )
        return self.get_document_by_id(doc_id)

    def mark_document_modified(
        self,
        doc_id: int,
        *,
        mtime: float,
        file_size: int,
        content_hash: str | None,
        index_status: IndexStatus = "pending",
        skip_reason: str | None = None,
    ) -> DocumentRecord | None:
        now = datetime.now(UTC).isoformat()
        with self._conn:
            self._conn.execute(
                "DELETE FROM document_sections WHERE document_id = ?",
                (doc_id,),
            )
            self._conn.execute(
                """
                UPDATE documents
                SET mtime = ?, file_size = ?, content_hash = ?,
                    index_status = ?, skip_reason = ?,
                    enrichment_status = 'pending', updated_at = ?
                WHERE id = ?
                """,
                (mtime, file_size, content_hash, index_status, skip_reason, now, doc_id),
            )
        return self.get_document_by_id(doc_id)

    def save_extraction_result(
        self,
        doc_id: int,
        *,
        total_pages: int | None,
        title: str | None,
        authors: str | None,
        year: int | None,
        abstract: str | None,
        conclusion: str | None,
        sections: Sequence[DocumentSectionInput],
        index_status: IndexStatus = "indexed",
    ) -> DocumentRecord | None:
        now = datetime.now(UTC).isoformat()
        with self._conn:
            cur = self._conn.execute(
                """
                UPDATE documents
                SET total_pages = ?, title = ?, authors = ?, year = ?,
                    abstract = ?, conclusion = ?, index_status = ?,
                    skip_reason = NULL, updated_at = ?
                WHERE id = ?
                """,
                (
                    total_pages,
                    title,
                    authors,
                    year,
                    abstract,
                    conclusion,
                    index_status,
                    now,
                    doc_id,
                ),
            )
            if cur.rowcount == 0:
                return None

            self._conn.execute(
                "DELETE FROM document_sections "
                "WHERE document_id = ? AND section_type != 'llm_enrichment'",
                (doc_id,),
            )
            for section in sections:
                if not section.content.strip():
                    continue
                self._conn.execute(
                    """
                    INSERT INTO document_sections (
                        document_id, section_type, content, char_count, updated_at
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(document_id, section_type) DO UPDATE SET
                        content = excluded.content,
                        char_count = excluded.char_count,
                        updated_at = excluded.updated_at
                    """,
                    (doc_id, section.section_type, section.content, len(section.content), now),
                )
        return self.get_document_by_id(doc_id)

    def mark_document_skipped(
        self,
        doc_id: int,
        *,
        skip_reason: str,
        total_pages: int | None = None,
    ) -> DocumentRecord | None:
        now = datetime.now(UTC).isoformat()
        with self._conn:
            self._conn.execute(
                "DELETE FROM document_sections WHERE document_id = ?",
                (doc_id,),
            )
            self._conn.execute(
                """
                UPDATE documents
                SET total_pages = COALESCE(?, total_pages),
                    index_status = 'skipped',
                    skip_reason = ?,
                    enrichment_status = 'skipped',
                    updated_at = ?
                WHERE id = ?
                """,
                (total_pages, skip_reason, now, doc_id),
            )
        return self.get_document_by_id(doc_id)

    def mark_document_error(
        self,
        doc_id: int,
        *,
        error_reason: str,
        total_pages: int | None = None,
    ) -> DocumentRecord | None:
        now = datetime.now(UTC).isoformat()
        with self._conn:
            self._conn.execute(
                "DELETE FROM document_sections WHERE document_id = ?",
                (doc_id,),
            )
            self._conn.execute(
                """
                UPDATE documents
                SET total_pages = COALESCE(?, total_pages),
                    index_status = 'error',
                    skip_reason = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (total_pages, error_reason, now, doc_id),
            )
        return self.get_document_by_id(doc_id)

    def delete_documents(self, doc_ids: Sequence[int]) -> int:
        if not doc_ids:
            return 0
        placeholders = ",".join("?" for _ in doc_ids)
        with self._conn:
            cur = self._conn.execute(
                f"DELETE FROM documents WHERE id IN ({placeholders})",
                list(doc_ids),
            )
            return int(cur.rowcount)

    def update_folder_last_synced(self, folder_id: int, synced_at: str | None = None) -> None:
        ts = synced_at if synced_at is not None else datetime.now(UTC).isoformat()
        with self._conn:
            self._conn.execute(
                "UPDATE watched_folders SET last_synced_at = ? WHERE id = ?",
                (ts, folder_id),
            )
