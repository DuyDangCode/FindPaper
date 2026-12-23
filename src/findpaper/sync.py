from __future__ import annotations

import errno
import fcntl
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from findpaper.db import Database, DocumentRecord, FolderNotFoundError, WatchedFolder


class SyncError(Exception):
    """Base exception for incremental sync errors."""


class SyncLockError(SyncError):
    """Raised when another sync process holds the sync lock."""


@contextmanager
def acquire_sync_lock(
    lock_path: Path,
    *,
    timeout: float = 0.0,
    poll_interval: float = 0.05,
) -> Iterator[None]:
    """Acquire an exclusive non-blocking file lock for sync operations."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = lock_path.open("a+")
    deadline = time.monotonic() + timeout

    try:
        while True:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EACCES):
                    raise
                remaining = deadline - time.monotonic()
                if timeout <= 0 or remaining <= 0:
                    raise SyncLockError(
                        f"Đang có tiến trình sync khác chạy (lock: {lock_path})"
                    ) from exc
                time.sleep(min(poll_interval, remaining))

        yield
    finally:
        with suppress(OSError):
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        lock_file.close()


@dataclass(frozen=True, slots=True)
class DiskFile:
    folder_id: int
    file_path: Path
    mtime: float
    file_size: int


@dataclass(frozen=True, slots=True)
class ModifiedCandidate:
    disk_file: DiskFile
    existing: DocumentRecord


@dataclass(frozen=True, slots=True)
class SyncDiff:
    scanned_folders: tuple[WatchedFolder, ...]
    missing_folders: tuple[WatchedFolder, ...]
    unchanged: tuple[DocumentRecord, ...]
    candidates_added: tuple[DiskFile, ...]
    candidates_modified: tuple[ModifiedCandidate, ...]
    candidates_deleted: tuple[DocumentRecord, ...]
    duration_ms: float

    @property
    def has_changes(self) -> bool:
        return bool(self.candidates_added or self.candidates_modified or self.candidates_deleted)


def scan_folder_pdfs(folder: WatchedFolder) -> list[DiskFile]:
    """Recursively scan a watched folder for PDF files using os.scandir."""
    results: list[DiskFile] = []
    stack: list[Path] = [folder.path]

    while stack:
        current_dir = stack.pop()
        try:
            with os.scandir(current_dir) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    elif entry.name.lower().endswith(".pdf") and entry.is_file(
                        follow_symlinks=True
                    ):
                        try:
                            stat = entry.stat(follow_symlinks=True)
                        except OSError:
                            continue
                        results.append(
                            DiskFile(
                                folder_id=folder.id,
                                file_path=Path(entry.path),
                                mtime=stat.st_mtime,
                                file_size=stat.st_size,
                            )
                        )
        except OSError:
            continue

    return results


def compute_sync_diff(
    db: Database,
    *,
    folder_id: int | None = None,
    mtime_tolerance: float = 1e-6,
) -> SyncDiff:
    """Compare on-disk PDFs against SQLite records without opening PDF contents."""
    start = time.perf_counter()

    if folder_id is not None:
        folder = db.get_folder_by_id(folder_id)
        if folder is None:
            raise FolderNotFoundError(f"Không tìm thấy thư mục #{folder_id} trong chỉ mục")
        target_folders = [folder]
    else:
        target_folders = db.list_folders()

    scanned_folders: list[WatchedFolder] = []
    missing_folders: list[WatchedFolder] = []
    for folder in target_folders:
        if folder.exists_on_disk:
            scanned_folders.append(folder)
        else:
            missing_folders.append(folder)

    disk_by_path: dict[Path, DiskFile] = {}
    db_by_path: dict[Path, DocumentRecord] = {}

    for folder in scanned_folders:
        for disk_file in scan_folder_pdfs(folder):
            disk_by_path[disk_file.file_path] = disk_file
        for doc in db.list_documents(folder_id=folder.id):
            db_by_path[doc.file_path] = doc

    unchanged: list[DocumentRecord] = []
    candidates_added: list[DiskFile] = []
    candidates_modified: list[ModifiedCandidate] = []
    candidates_deleted: list[DocumentRecord] = []

    for path, disk_file in disk_by_path.items():
        existing = db_by_path.get(path)
        if existing is None:
            candidates_added.append(disk_file)
        elif (
            existing.file_size == disk_file.file_size
            and abs(existing.mtime - disk_file.mtime) <= mtime_tolerance
        ):
            unchanged.append(existing)
        else:
            candidates_modified.append(ModifiedCandidate(disk_file=disk_file, existing=existing))

    for path, existing in db_by_path.items():
        if path not in disk_by_path:
            candidates_deleted.append(existing)

    duration_ms = (time.perf_counter() - start) * 1000.0
    return SyncDiff(
        scanned_folders=tuple(scanned_folders),
        missing_folders=tuple(missing_folders),
        unchanged=tuple(unchanged),
        candidates_added=tuple(candidates_added),
        candidates_modified=tuple(candidates_modified),
        candidates_deleted=tuple(candidates_deleted),
        duration_ms=duration_ms,
    )
