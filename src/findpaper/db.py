from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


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
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (folder_id) REFERENCES watched_folders(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_documents_folder_id ON documents(folder_id);
                CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(index_status);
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
