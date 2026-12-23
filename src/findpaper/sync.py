from __future__ import annotations

import errno
import fcntl
import hashlib
import logging
import os
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from findpaper.db import Database, DocumentRecord, FolderNotFoundError, WatchedFolder
from findpaper.extractor import extract_pending_document
from findpaper.models import DEFAULT_EMBEDDING_DIM, EmbeddingModel
from findpaper.vector_store import FaissVectorStore

logger = logging.getLogger(__name__)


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
class ExtractionSummary:
    extracted_count: int = 0
    skipped_count: int = 0
    error_count: int = 0
    errors: tuple[tuple[Path, str], ...] = ()


@dataclass(frozen=True, slots=True)
class IndexingSummary:
    added_vectors: int = 0
    removed_vectors: int = 0
    total_vectors: int = 0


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
    read_errors: tuple[tuple[Path, str], ...] = ()
    extraction: ExtractionSummary | None = None
    indexing: IndexingSummary | None = None

    @property
    def pending_documents(self) -> tuple[DocumentRecord, ...]:
        return tuple(
            doc for doc in (*self.added, *self.modified) if doc.index_status == "pending"
        )


def _safe_compute_file_hash(
    file_path: Path,
    read_errors: list[tuple[Path, str]],
) -> str | None:
    """Compute SHA-256 while logging/recording real OSErrors and ignoring vanished files."""
    try:
        return compute_file_hash(file_path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        logger.warning("Không thể đọc file PDF %s: %s", file_path, exc)
        read_errors.append((file_path, str(exc)))
        return None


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
    read_errors: list[tuple[Path, str]] = []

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

        file_hash = _safe_compute_file_hash(disk_file.file_path, read_errors)
        if file_hash is None:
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

        new_hash = _safe_compute_file_hash(disk_file.file_path, read_errors)
        if new_hash is None:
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
        read_errors=tuple(read_errors),
    )


def extract_pending_documents(
    db: Database,
    *,
    max_pages: int = 30,
    max_file_size_mb: int | None = None,
    folder_id: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> ExtractionSummary:
    """Extract all pending documents in SQLite without aborting on per-file errors."""
    pending_docs = db.list_pending_documents(folder_id=folder_id)
    total = len(pending_docs)
    extracted_count = 0
    skipped_count = 0
    error_count = 0
    errors: list[tuple[Path, str]] = []

    for idx, doc in enumerate(pending_docs, start=1):
        try:
            result = extract_pending_document(
                db,
                doc,
                max_pages=max_pages,
                max_file_size_mb=max_file_size_mb,
            )
            if result.is_ok:
                extracted_count += 1
            elif result.is_skipped:
                skipped_count += 1
            else:
                error_count += 1
                errors.append(
                    (
                        doc.file_path,
                        result.error_message or result.error_reason or "extraction_failed",
                    )
                )
        except Exception as exc:
            error_count += 1
            errors.append((doc.file_path, str(exc)))
            db.mark_document_error(doc.id, error_reason="extraction_failed")

        if on_progress is not None:
            on_progress(
                SyncProgress(
                    phase="processing",
                    completed=idx,
                    total=total,
                    current_path=doc.file_path,
                )
            )

    return ExtractionSummary(
        extracted_count=extracted_count,
        skipped_count=skipped_count,
        error_count=error_count,
        errors=tuple(errors),
    )


def index_vectors_for_db(
    db: Database,
    *,
    faiss_path: Path,
    embedder_factory: Callable[[], EmbeddingModel],
    dim: int = DEFAULT_EMBEDDING_DIM,
) -> IndexingSummary:
    """Reconcile FAISS index with SQLite, loading the embedder only when vectors are missing."""
    store = FaissVectorStore.load_or_create(faiss_path, dim=dim)
    db_sections = db.list_indexable_sections()
    db_ids = {sec.id for sec in db_sections}
    store_ids = store.existing_ids()

    stale_ids = store_ids - db_ids
    missing_sections = [sec for sec in db_sections if sec.id not in store_ids]

    removed_count = store.remove_ids(list(stale_ids)) if stale_ids else 0
    added_count = 0

    if missing_sections:
        embedder = embedder_factory()
        embeddings = embedder.encode_passages([sec.content for sec in missing_sections])
        added_count = store.upsert_sections([sec.id for sec in missing_sections], embeddings)

    changed = added_count > 0 or removed_count > 0
    if changed or (not faiss_path.exists() and store.ntotal > 0):
        store.save()

    return IndexingSummary(
        added_vectors=added_count,
        removed_vectors=removed_count,
        total_vectors=store.ntotal,
    )


def sync_folders(
    db: Database,
    *,
    lock_path: Path,
    max_file_size_mb: int = 50,
    folder_id: int | None = None,
    lock_timeout: float = 0.0,
    mtime_tolerance: float = 1e-6,
    extract: bool = False,
    max_pages: int = 30,
    index_vectors: bool = False,
    faiss_path: Path | None = None,
    embedder_factory: Callable[[], EmbeddingModel] | None = None,
) -> SyncReport:
    """Acquire the sync lock, compute diff, and apply incremental updates to SQLite."""
    with acquire_sync_lock(lock_path, timeout=lock_timeout):
        diff = compute_sync_diff(db, folder_id=folder_id, mtime_tolerance=mtime_tolerance)
        report = apply_sync_diff(db, diff, max_file_size_mb=max_file_size_mb)
        extraction: ExtractionSummary | None = None
        indexing: IndexingSummary | None = None
        extra_ms = 0.0

        if extract:
            extract_start = time.perf_counter()
            extraction = extract_pending_documents(
                db,
                max_pages=max_pages,
                max_file_size_mb=max_file_size_mb,
                folder_id=folder_id,
            )
            extra_ms += (time.perf_counter() - extract_start) * 1000.0

        if index_vectors and faiss_path is not None and embedder_factory is not None:
            index_start = time.perf_counter()
            indexing = index_vectors_for_db(
                db,
                faiss_path=faiss_path,
                embedder_factory=embedder_factory,
            )
            extra_ms += (time.perf_counter() - index_start) * 1000.0

        if extraction is None and indexing is None:
            return report

        return SyncReport(
            scanned_folders=report.scanned_folders,
            missing_folders=report.missing_folders,
            added=report.added,
            modified=report.modified,
            touched=report.touched,
            renamed=report.renamed,
            deleted=report.deleted,
            skipped=report.skipped,
            unchanged_count=report.unchanged_count,
            duration_ms=report.duration_ms + extra_ms,
            read_errors=report.read_errors,
            extraction=extraction,
            indexing=indexing,
        )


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


SyncPhase = Literal["scanning", "syncing", "processing", "done", "cancelled", "error"]
BackgroundSyncStatus = Literal["completed", "cancelled", "locked", "error"]
PendingDocProcessor = Callable[[Database, DocumentRecord], None]
ProgressCallback = Callable[["SyncProgress"], None]
CompleteCallback = Callable[["BackgroundSyncResult"], None]


@dataclass(frozen=True, slots=True)
class FastSyncResult:
    scanned_folders: tuple[WatchedFolder, ...]
    missing_folders: tuple[WatchedFolder, ...]
    renamed: tuple[DocumentRecord, ...]
    deleted: tuple[DocumentRecord, ...]
    unchanged_count: int
    pending_added: tuple[DiskFile, ...]
    pending_modified: tuple[ModifiedCandidate, ...]
    duration_ms: float
    read_errors: tuple[tuple[Path, str], ...] = ()

    @property
    def has_background_work(self) -> bool:
        return bool(self.pending_added or self.pending_modified)


@dataclass(frozen=True, slots=True)
class SyncProgress:
    phase: SyncPhase
    completed: int
    total: int
    current_path: Path | None = None
    message: str = ""


@dataclass(frozen=True, slots=True)
class BackgroundSyncResult:
    status: BackgroundSyncStatus
    report: SyncReport | None
    processed_count: int = 0
    process_errors: tuple[tuple[int, str], ...] = ()
    error: Exception | None = None


def _compute_fast_sync(
    db: Database,
    *,
    max_file_size_mb: int = 50,
    folder_id: int | None = None,
    mtime_tolerance: float = 1e-6,
) -> FastSyncResult:
    diff = compute_sync_diff(db, folder_id=folder_id, mtime_tolerance=mtime_tolerance)
    start = time.perf_counter()
    max_file_size_bytes = max_file_size_mb * 1024 * 1024

    deleted_by_size: dict[int, dict[str, deque[DocumentRecord]]] = defaultdict(
        lambda: defaultdict(deque)
    )
    for doc in diff.candidates_deleted:
        if doc.content_hash is not None:
            deleted_by_size[doc.file_size][doc.content_hash].append(doc)

    matched_deleted_ids: set[int] = set()
    renamed: list[DocumentRecord] = []
    pending_added: list[DiskFile] = []
    read_errors: list[tuple[Path, str]] = []

    for disk_file in diff.candidates_added:
        size_buckets = deleted_by_size.get(disk_file.file_size)
        if size_buckets and disk_file.file_size <= max_file_size_bytes:
            file_hash = _safe_compute_file_hash(disk_file.file_path, read_errors)
            if file_hash is None:
                continue
            matches = size_buckets.get(file_hash)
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
                continue
        pending_added.append(disk_file)

    truly_deleted = [
        doc for doc in diff.candidates_deleted if doc.id not in matched_deleted_ids
    ]
    if truly_deleted:
        db.delete_documents([doc.id for doc in truly_deleted])

    if not pending_added and not diff.candidates_modified:
        synced_at = datetime.now(UTC).isoformat()
        for folder in diff.scanned_folders:
            db.update_folder_last_synced(folder.id, synced_at=synced_at)

    total_duration_ms = diff.duration_ms + (time.perf_counter() - start) * 1000.0
    return FastSyncResult(
        scanned_folders=diff.scanned_folders,
        missing_folders=diff.missing_folders,
        renamed=tuple(renamed),
        deleted=tuple(truly_deleted),
        unchanged_count=len(diff.unchanged),
        pending_added=tuple(pending_added),
        pending_modified=diff.candidates_modified,
        duration_ms=total_duration_ms,
        read_errors=tuple(read_errors),
    )


def run_fast_sync(
    db: Database,
    *,
    lock_path: Path,
    max_file_size_mb: int = 50,
    folder_id: int | None = None,
    lock_timeout: float = 0.0,
    mtime_tolerance: float = 1e-6,
) -> FastSyncResult:
    """Run <50ms diff, relocate renamed/moved files, and delete missing records."""
    with acquire_sync_lock(lock_path, timeout=lock_timeout):
        return _compute_fast_sync(
            db,
            max_file_size_mb=max_file_size_mb,
            folder_id=folder_id,
            mtime_tolerance=mtime_tolerance,
        )


class BackgroundSyncWorker:
    """Daemon worker for background incremental sync and optional pending-doc processing."""

    def __init__(
        self,
        *,
        db_path: Path,
        lock_path: Path,
        max_file_size_mb: int = 50,
        folder_id: int | None = None,
        lock_timeout: float = 0.0,
        mtime_tolerance: float = 1e-6,
        fast_result: FastSyncResult | None = None,
        process_existing_pending: bool = True,
        on_process_pending: PendingDocProcessor | None = None,
        on_progress: ProgressCallback | None = None,
        on_complete: CompleteCallback | None = None,
    ) -> None:
        self.db_path = db_path
        self.lock_path = lock_path
        self.max_file_size_mb = max_file_size_mb
        self.folder_id = folder_id
        self.lock_timeout = lock_timeout
        self.mtime_tolerance = mtime_tolerance
        self._fast_result = fast_result
        self._process_existing_pending = process_existing_pending
        self._on_process_pending = on_process_pending
        self._on_progress = on_progress
        self._on_complete = on_complete

        self._cancel_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._result: BackgroundSyncResult | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @property
    def result(self) -> BackgroundSyncResult | None:
        return self._result

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("BackgroundSyncWorker đã được khởi chạy trước đó")
        self._thread = threading.Thread(
            target=self._run,
            name="findpaper-bg-sync",
            daemon=True,
        )
        self._thread.start()

    def cancel(self) -> None:
        self._cancel_event.set()

    def wait(self, timeout: float | None = None) -> BackgroundSyncResult | None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        return self._result

    def _emit_progress(self, progress: SyncProgress) -> None:
        if self._on_progress is not None:
            self._on_progress(progress)

    def _run(self) -> None:
        result: BackgroundSyncResult | None = None
        try:
            if self._cancel_event.is_set():
                result = BackgroundSyncResult(status="cancelled", report=None)
                return

            with (
                acquire_sync_lock(self.lock_path, timeout=self.lock_timeout),
                Database(self.db_path) as db,
            ):
                start = time.perf_counter()
                fast = self._fast_result
                if fast is None:
                    self._emit_progress(
                        SyncProgress(
                            phase="scanning",
                            completed=0,
                            total=0,
                            message="Đang quét thay đổi thư mục PDF...",
                        )
                    )
                    fast = _compute_fast_sync(
                        db,
                        max_file_size_mb=self.max_file_size_mb,
                        folder_id=self.folder_id,
                        mtime_tolerance=self.mtime_tolerance,
                    )

                max_file_size_bytes = self.max_file_size_mb * 1024 * 1024
                added: list[DocumentRecord] = []
                modified: list[DocumentRecord] = []
                touched: list[DocumentRecord] = []
                skipped: list[DocumentRecord] = []
                read_errors: list[tuple[Path, str]] = list(fast.read_errors)

                total_sync_items = len(fast.pending_added) + len(fast.pending_modified)
                completed_sync = 0

                for disk_file in fast.pending_added:
                    if self._cancel_event.is_set():
                        break
                    if db.get_document_by_path(disk_file.file_path) is None:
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
                        else:
                            file_hash = _safe_compute_file_hash(disk_file.file_path, read_errors)
                            if file_hash is not None:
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
                    completed_sync += 1
                    self._emit_progress(
                        SyncProgress(
                            phase="syncing",
                            completed=completed_sync,
                            total=total_sync_items,
                            current_path=disk_file.file_path,
                        )
                    )

                for cand in fast.pending_modified:
                    if self._cancel_event.is_set():
                        break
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
                    else:
                        new_hash = _safe_compute_file_hash(disk_file.file_path, read_errors)
                        if new_hash is not None:
                            if (
                                existing.content_hash is not None
                                and new_hash == existing.content_hash
                            ):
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

                    completed_sync += 1
                    self._emit_progress(
                        SyncProgress(
                            phase="syncing",
                            completed=completed_sync,
                            total=total_sync_items,
                            current_path=disk_file.file_path,
                        )
                    )

                if not self._cancel_event.is_set():
                    synced_at = datetime.now(UTC).isoformat()
                    for folder in fast.scanned_folders:
                        db.update_folder_last_synced(folder.id, synced_at=synced_at)

                total_duration_ms = fast.duration_ms + (time.perf_counter() - start) * 1000.0
                report = SyncReport(
                    scanned_folders=fast.scanned_folders,
                    missing_folders=fast.missing_folders,
                    added=tuple(added),
                    modified=tuple(modified),
                    touched=tuple(touched),
                    renamed=fast.renamed,
                    deleted=fast.deleted,
                    skipped=tuple(skipped),
                    unchanged_count=fast.unchanged_count,
                    duration_ms=total_duration_ms,
                    read_errors=tuple(read_errors),
                )

                processed_count = 0
                process_errors: list[tuple[int, str]] = []

                if not self._cancel_event.is_set() and self._on_process_pending is not None:
                    pending_by_id: dict[int, DocumentRecord] = {
                        doc.id: doc for doc in report.pending_documents
                    }
                    if self._process_existing_pending:
                        for folder in fast.scanned_folders:
                            for doc in db.list_documents(folder_id=folder.id):
                                if doc.index_status == "pending" and doc.id not in pending_by_id:
                                    pending_by_id[doc.id] = doc

                    pending_docs = list(pending_by_id.values())
                    total_pending = len(pending_docs)
                    for idx, doc in enumerate(pending_docs, start=1):
                        if self._cancel_event.is_set():
                            break
                        try:
                            self._on_process_pending(db, doc)
                            processed_count += 1
                        except Exception as exc:
                            process_errors.append((doc.id, str(exc)))
                        self._emit_progress(
                            SyncProgress(
                                phase="processing",
                                completed=idx,
                                total=total_pending,
                                current_path=doc.file_path,
                            )
                        )

                status: BackgroundSyncStatus = (
                    "cancelled" if self._cancel_event.is_set() else "completed"
                )
                self._emit_progress(
                    SyncProgress(
                        phase="cancelled" if status == "cancelled" else "done",
                        completed=processed_count,
                        total=processed_count,
                    )
                )
                result = BackgroundSyncResult(
                    status=status,
                    report=report,
                    processed_count=processed_count,
                    process_errors=tuple(process_errors),
                )
        except SyncLockError as exc:
            result = BackgroundSyncResult(status="locked", report=None, error=exc)
        except Exception as exc:
            self._emit_progress(
                SyncProgress(phase="error", completed=0, total=0, message=str(exc))
            )
            result = BackgroundSyncResult(status="error", report=None, error=exc)
        finally:
            self._result = result
            if result is not None and self._on_complete is not None:
                self._on_complete(result)
