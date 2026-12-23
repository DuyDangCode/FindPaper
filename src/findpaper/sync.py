from __future__ import annotations

import errno
import fcntl
import hashlib
import os
import time
from collections import defaultdict, deque
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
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


_HASH_CHUNK_SIZE = 65536
SKIP_REASON_FILE_TOO_LARGE = "file_too_large"


def compute_file_hash(file_path: Path, *, chunk_size: int = _HASH_CHUNK_SIZE) -> str:
    """Compute SHA-256 hex digest of a file in fixed-size chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class SyncReport:
    scanned_folders: tuple[WatchedFolder, ...]
    missing_folders: tuple[WatchedFolder, ...]
    added: tuple[DocumentRecord, ...]
    modified: tuple[DocumentRecord, ...]
    touched: tuple[DocumentRecord, ...]
    renamed: tuple[DocumentRecord, ...]
    deleted: tuple[DocumentRecord, ...]
    skipped: tuple[DocumentRecord, ...]
    unchanged_count: int
    duration_ms: float

    @property
    def pending_documents(self) -> tuple[DocumentRecord, ...]:
        return tuple(
            doc for doc in (*self.added, *self.modified) if doc.index_status == "pending"
        )


def apply_sync_diff(
    db: Database,
    diff: SyncDiff,
    *,
    max_file_size_mb: int = 50,
) -> SyncReport:
    """Apply a computed SyncDiff to SQLite, detecting renames/moves via SHA-256."""
    start = time.perf_counter()
    max_file_size_bytes = max_file_size_mb * 1024 * 1024

    deleted_by_hash: dict[str, deque[DocumentRecord]] = defaultdict(deque)
    for doc in diff.candidates_deleted:
        if doc.content_hash is not None:
            deleted_by_hash[doc.content_hash].append(doc)

    matched_deleted_ids: set[int] = set()
    added: list[DocumentRecord] = []
    modified: list[DocumentRecord] = []
    touched: list[DocumentRecord] = []
    renamed: list[DocumentRecord] = []
    skipped: list[DocumentRecord] = []

    for disk_file in diff.candidates_added:
        if disk_file.file_size > max_file_size_bytes:
            skipped.append(
                db.insert_document(
                    folder_id=disk_file.folder_id,
                    file_path=disk_file.file_path,
                    mtime=disk_file.mtime,
                    file_size=disk_file.file_size,
                    content_hash=None,
                    index_status="skipped",
                    skip_reason=SKIP_REASON_FILE_TOO_LARGE,
                    enrichment_status="skipped",
                )
            )
            continue

        try:
            file_hash = compute_file_hash(disk_file.file_path)
        except OSError:
            continue

        matches = deleted_by_hash.get(file_hash)
        if matches:
            old_doc = matches.popleft()
            matched_deleted_ids.add(old_doc.id)
            relocated = db.relocate_document(
                old_doc.id,
                folder_id=disk_file.folder_id,
                new_path=disk_file.file_path,
                mtime=disk_file.mtime,
                file_size=disk_file.file_size,
            )
            if relocated is not None:
                renamed.append(relocated)
        else:
            added.append(
                db.insert_document(
                    folder_id=disk_file.folder_id,
                    file_path=disk_file.file_path,
                    mtime=disk_file.mtime,
                    file_size=disk_file.file_size,
                    content_hash=file_hash,
                    index_status="pending",
                    enrichment_status="pending",
                )
            )

    for cand in diff.candidates_modified:
        disk_file = cand.disk_file
        existing = cand.existing
        if disk_file.file_size > max_file_size_bytes:
            updated = db.mark_document_modified(
                existing.id,
                mtime=disk_file.mtime,
                file_size=disk_file.file_size,
                content_hash=None,
                index_status="skipped",
                skip_reason=SKIP_REASON_FILE_TOO_LARGE,
            )
            if updated is not None:
                skipped.append(updated)
            continue

        try:
            new_hash = compute_file_hash(disk_file.file_path)
        except OSError:
            continue

        if existing.content_hash is not None and new_hash == existing.content_hash:
            updated = db.touch_document_stat(
                existing.id,
                mtime=disk_file.mtime,
                file_size=disk_file.file_size,
                content_hash=new_hash,
            )
            if updated is not None:
                touched.append(updated)
        else:
            updated = db.mark_document_modified(
                existing.id,
                mtime=disk_file.mtime,
                file_size=disk_file.file_size,
                content_hash=new_hash,
                index_status="pending",
                skip_reason=None,
            )
            if updated is not None:
                modified.append(updated)

    truly_deleted = [
        doc for doc in diff.candidates_deleted if doc.id not in matched_deleted_ids
    ]
    if truly_deleted:
        db.delete_documents([doc.id for doc in truly_deleted])

    synced_at = datetime.now(UTC).isoformat()
    for folder in diff.scanned_folders:
        db.update_folder_last_synced(folder.id, synced_at=synced_at)

    total_duration_ms = diff.duration_ms + (time.perf_counter() - start) * 1000.0
    return SyncReport(
        scanned_folders=diff.scanned_folders,
        missing_folders=diff.missing_folders,
        added=tuple(added),
        modified=tuple(modified),
        touched=tuple(touched),
        renamed=tuple(renamed),
        deleted=tuple(truly_deleted),
        skipped=tuple(skipped),
        unchanged_count=len(diff.unchanged),
        duration_ms=total_duration_ms,
    )


def sync_folders(
    db: Database,
    *,
    lock_path: Path,
    max_file_size_mb: int = 50,
    folder_id: int | None = None,
    lock_timeout: float = 0.0,
    mtime_tolerance: float = 1e-6,
) -> SyncReport:
    """Acquire the sync lock, compute diff, and apply incremental updates to SQLite."""
    with acquire_sync_lock(lock_path, timeout=lock_timeout):
        diff = compute_sync_diff(db, folder_id=folder_id, mtime_tolerance=mtime_tolerance)
        return apply_sync_diff(db, diff, max_file_size_mb=max_file_size_mb)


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
