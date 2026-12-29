"""Local SQLite catalog for practice sessions, events, and artifacts."""

from __future__ import annotations

import contextlib
import json
import logging
import queue
import sqlite3
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rosclaw.practice.storage.events import RecordingIdentityError
from rosclaw.utils.files import parse_json_object, parse_json_value

if TYPE_CHECKING:
    from collections.abc import Iterator

    from rosclaw.practice.schemas import PracticeEventEnvelope

logger = logging.getLogger("rosclaw.practice.storage.catalog")
CatalogReadError = sqlite3.DatabaseError


def validate_recording_commit(
    practice_id: str, count: int, metadata: dict[str, Any], *, require_mcap: bool = True,
) -> None:
    barrier = metadata.get("flush_barrier") if isinstance(metadata, dict) else None
    keys = ["target", "events_watermark", "event_index_watermark", "jsonl_watermark"]
    sealed = {"status": "sealed", "artifact_id": f"{practice_id}_events_mcap"}
    if isinstance(barrier, dict) and barrier.get("mcap_recording") == sealed:
        keys.append("mcap_watermark")
    elif require_mcap or not isinstance(barrier, dict) or barrier.get("mcap_recording") != {"status": "disabled"}:
        raise ValueError("incomplete recording commit evidence")
    if not (
        barrier.get("ok") is True
        and barrier.get("failed_sequences") == {}
        and not barrier.get("capture_errors")
        and not barrier.get("subscription_interrupted")
        and type(count) is int
        and count >= 0
        and all(
            type(barrier.get(key)) is int and barrier[key] == count
            for key in keys
        )
    ):
        raise ValueError("incomplete recording commit evidence")


def _is_transient_flush_error(exc: Exception) -> bool:
    """True for database errors worth retrying (locks, busy), not logic bugs."""
    if not isinstance(exc, sqlite3.Error):
        return False
    message = str(exc).lower()
    return "locked" in message or "busy" in message


# ---------------------------------------------------------------------------
# DF-19 (phase-II §21): offline reconcile ledger helpers
#
# These are lightweight raw-sqlite updaters shared by the distillation
# service, the fact ingestor, and the DataReconciler CLI.  They deliberately
# do NOT instantiate PracticeCatalog (its batch writers are heavyweight for
# a two-column flag update) and never raise: a ledger-marking failure must
# not break the data path it annotates.
# ---------------------------------------------------------------------------

_RECONCILE_COLUMNS = {
    "seekdb_committed",
    "fact_ingested",
    "memory_distilled",
    "last_fact_ingest_at",
    "last_memory_distill_at",
    "fact_ingest_error",
    "memory_distill_error",
    "reconcile_required",
}


def reconcile_catalog_path(data_root: str | Path) -> Path:
    """Catalog location used by PracticeLayout (indexes/ with legacy fallback)."""
    root = Path(data_root)
    indexes = root / "indexes" / "practice_catalog.sqlite"
    legacy = root / "practice_catalog.sqlite"
    return indexes if indexes.exists() or not legacy.exists() else legacy


def update_reconcile_fields(
    catalog_path: str | Path,
    practice_id: str,
    fields: dict[str, Any],
) -> bool:
    """Return true only when the recording checkpoint was committed.

    Recognizes the §21 columns plus the computed ``reconcile_required``
    clear: pass ``reconcile_required="auto"`` to clear the flag only when
    both fact ingest and memory distillation are done.
    """
    path = Path(catalog_path)
    if not path.exists():
        return False
    sets: list[str] = []
    values: list[Any] = []
    for key, value in fields.items():
        if key not in _RECONCILE_COLUMNS:
            continue
        if key == "reconcile_required" and value == "auto":
            # SET-clause expressions see the OLD row values in SQLite, so the
            # just-updated fact/memory flags from THIS call must be folded in
            # explicitly as parameters.
            fact_now = 1 if fields.get("fact_ingested") == 1 else 0
            memory_now = 1 if fields.get("memory_distilled") == 1 else 0
            sets.append(
                "reconcile_required = CASE WHEN "
                "(COALESCE(fact_ingested, 0) = 1 OR COALESCE(seekdb_committed, 0) = 1 OR ?) "
                "AND (COALESCE(memory_distilled, 0) = 1 OR ?) THEN 0 ELSE 1 END"
            )
            values.extend((fact_now, memory_now))
            continue
        sets.append(f"{key} = ?")
        values.append(value)
    if not sets:
        return False
    try:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, timeout=5.0)
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            cursor = conn.execute(
                f"UPDATE practices SET {', '.join(sets)} WHERE practice_id = ?",
                (*values, practice_id),
            )
            conn.commit()
            return cursor.rowcount == 1
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001
        logger.info("reconcile ledger update failed for %s: %s", practice_id, exc)
        return False


class _BatchWriter:
    """Threaded batch inserter for catalog tables.

    Records are queued and flushed either when the batch reaches
    ``batch_size`` or ``flush_interval_ms`` elapse.  The worker is a daemon
    thread so a crashing process does not hang on a stuck writer; ``close()``
    drains the queue and joins the thread.

    Passing ``batch_size=1`` makes inserts effectively synchronous, which is
    useful in tests that require immediate read-after-write visibility.
    """

    _POISON = object()

    def __init__(
        self,
        name: str,
        flush_fn: Any,
        batch_size: int = 500,
        flush_interval_ms: float = 300.0,
        max_queue_size: int = 2000,
        max_flush_retries: int = 10,
        progress: threading.Condition | None = None,
    ):
        self.name = name
        self._progress = progress
        self._flush_fn = flush_fn
        self._batch_size = max(1, int(batch_size))
        self._flush_interval_s = max(0.001, float(flush_interval_ms)) / 1000.0
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(max_queue_size)))
        self._lock = threading.Lock()
        self._closed = False
        self._close_complete = False
        self._poisoned = False
        self._overflow_fallbacks = 0
        self._failed_records: list[dict[str, Any]] = []
        self._flush_error: Exception | None = None
        # Transient flush failures (e.g. ``database is locked``) are retried
        # with backoff before the writer gives up and fails loudly.
        self._max_flush_retries = max(0, int(max_flush_retries))
        self._thread = threading.Thread(
            target=self._worker, name=f"catalog-batch-{name}", daemon=True
        )
        self._thread.start()

    def put(self, record: dict[str, Any], *, timeout: float | None = None) -> None:
        if self._closed:
            raise RuntimeError(f"Batch writer {self.name} is closed")
        if self._flush_error is not None:
            raise RuntimeError(f"Batch writer {self.name} previously failed") from self._flush_error
        # Synchronous path for unit tests that require read-after-write.
        if self._batch_size == 1:
            self._flush([record])
            return
        if timeout is not None:
            # Live producers can defer the tail to their existing JSONL stream.
            self._queue.put(record, timeout=timeout)
            return
        try:
            self._queue.put_nowait(record)
        except queue.Full:
            with self._lock:
                self._overflow_fallbacks += 1
            logger.warning(
                "Batch writer %s queue full; persisting record synchronously",
                self.name,
            )
            self._flush([record])

    def close(self, timeout: float = 10.0) -> bool:
        """Stop the writer and drain pending records.  Returns True when the
        worker thread is confirmed dead and all queued records were flushed;
        returns False (loudly) when the worker outlived the join timeout, in
        which case the caller must NOT close the underlying database
        connection underneath the live writer.
        """
        with self._lock:
            if self._close_complete:
                return True
            self._closed = True
            needs_poison = not self._poisoned
        if needs_poison and self._thread.is_alive():
            try:
                self._queue.put(self._POISON, block=True, timeout=timeout)
                with self._lock:
                    self._poisoned = True
            except queue.Full:
                logger.critical(
                    "Batch writer %s queue stayed full during close; retry close after "
                    "the worker makes progress",
                    self.name,
                )
                return False
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            logger.critical(
                "Batch writer %s did not stop within %.1fs; refusing to let the "
                "database close underneath a live writer",
                self.name,
                timeout,
            )
            return False
        # Retain drained records across failed close attempts.
        final = self._failed_records
        while not self._queue.empty():
            try:
                item = self._queue.get_nowait()
                if item is not self._POISON:
                    final.append(item)
            except queue.Empty:
                break
        if final:
            try:
                self._flush_with_retry(final)
            except Exception:  # noqa: BLE001
                logger.critical(
                    "Batch writer %s failed to flush %s records on close",
                    self.name,
                    len(final),
                )
                return False
        with self._lock:
            self._failed_records.clear()
            self._flush_error = None
            self._close_complete = True
        if self._overflow_fallbacks:
            logger.info(
                "Batch writer %s used synchronous overflow fallback %s times",
                self.name,
                self._overflow_fallbacks,
            )
        return True

    def _worker(self) -> None:
        while True:
            batch: list[dict[str, Any]] = []
            deadline: float | None = None
            while len(batch) < self._batch_size:
                timeout: float | None = None
                if batch:
                    assert deadline is not None
                    timeout = max(0.0, deadline - time.monotonic())
                else:
                    timeout = None
                try:
                    item = self._queue.get(timeout=timeout)
                except queue.Empty:
                    break
                if item is self._POISON:
                    if not self._try_worker_flush(batch):
                        return
                    return
                batch.append(item)
                if deadline is None:
                    deadline = time.monotonic() + self._flush_interval_s
            if batch and not self._try_worker_flush(batch):
                return

    def _try_worker_flush(self, batch: list[dict[str, Any]]) -> bool:
        try:
            self._flush_with_retry(batch)
        except Exception as exc:
            with self._lock:
                self._failed_records.extend(batch)
                self._flush_error = exc
            if self._progress is not None:
                with self._progress:
                    self._progress.notify_all()
            return False
        return True

    def _flush_with_retry(self, batch: list[dict[str, Any]]) -> None:
        """Flush with exponential backoff on transient lock errors.

        A locked database (checkpoint, concurrent writer) must not kill the
        writer thread: events keep queueing and the flush is retried until it
        succeeds or the retry budget is exhausted, in which case the writer
        fails loudly instead of silently dropping the batch.
        """
        attempt = 0
        while True:
            try:
                self._flush(batch)
                return
            except Exception as exc:
                attempt += 1
                if attempt > self._max_flush_retries or not _is_transient_flush_error(exc):
                    raise
                backoff = min(0.05 * (2 ** (attempt - 1)), 2.0)
                logger.warning(
                    "Batch writer %s flush failed (attempt %s/%s): %s; retrying in %.2fs",
                    self.name,
                    attempt,
                    self._max_flush_retries,
                    exc,
                    backoff,
                )
                time.sleep(backoff)

    def _flush(self, batch: list[dict[str, Any]]) -> None:
        if not batch:
            return
        try:
            self._flush_fn(batch)
        except Exception:
            logger.exception("Batch writer %s flush failed", self.name)
            raise


class PracticeCatalog:
    """Local recording metadata. One writer commits event rows and seek offsets together."""

    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS practices (
        practice_id TEXT PRIMARY KEY,
        session_id TEXT,
        episode_id TEXT,
        robot_id TEXT,
        robot_type TEXT,
        task_id TEXT,
        task_name TEXT,
        skill_id TEXT,
        start_time TEXT,
        end_time TEXT,
        duration_ms REAL,
        outcome TEXT,
        reward REAL,
        manifest_path TEXT,
        events_jsonl_path TEXT,
        replay_path TEXT,
        failure_report_path TEXT,
        seekdb_committed INTEGER,
        fact_ingested INTEGER DEFAULT 0,
        memory_distilled INTEGER DEFAULT 0,
        last_fact_ingest_at REAL,
        last_memory_distill_at REAL,
        fact_ingest_error TEXT,
        memory_distill_error TEXT,
        reconcile_required INTEGER DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS events (
        event_id TEXT PRIMARY KEY,
        practice_id TEXT,
        source TEXT,
        event_type TEXT,
        timestamp_ns INTEGER,
        timestamp_utc TEXT,
        action_id TEXT,
        task_id TEXT,
        skill_id TEXT,
        payload_ref TEXT,
        tags TEXT
    );

    CREATE TABLE IF NOT EXISTS practice_sessions (
        session_id TEXT PRIMARY KEY,
        practice_id TEXT,
        body_id TEXT,
        task_name TEXT,
        started_at TEXT,
        ended_at TEXT,
        status TEXT,
        outcome TEXT,
        event_count INTEGER DEFAULT 0,
        artifact_count INTEGER DEFAULT 0,
        metadata_json TEXT
    );

    CREATE TABLE IF NOT EXISTS practice_episodes (
        episode_id TEXT PRIMARY KEY,
        session_id TEXT,
        body_id TEXT,
        skill_id TEXT,
        policy_id TEXT,
        started_at TEXT,
        ended_at TEXT,
        outcome TEXT,
        success INTEGER,
        failure_labels_json TEXT,
        metrics_json TEXT
    );

    CREATE TABLE IF NOT EXISTS practice_artifacts (
        artifact_id TEXT PRIMARY KEY,
        session_id TEXT,
        episode_id TEXT,
        artifact_type TEXT,
        path TEXT,
        sha256 TEXT,
        size_bytes INTEGER,
        schema_name TEXT,
        created_at TEXT,
        metadata_json TEXT
    );

    CREATE TABLE IF NOT EXISTS practice_event_index (
        event_id TEXT PRIMARY KEY,
        session_id TEXT,
        episode_id TEXT,
        timestamp_ns INTEGER,
        event_type TEXT,
        artifact_id TEXT,
        byte_offset INTEGER,
        summary_json TEXT
    );

    CREATE INDEX IF NOT EXISTS idx_practices_episode ON practices(episode_id);
    CREATE INDEX IF NOT EXISTS idx_practices_robot ON practices(robot_id);
    CREATE INDEX IF NOT EXISTS idx_practices_task ON practices(task_id);
    CREATE INDEX IF NOT EXISTS idx_practices_outcome ON practices(outcome);
    CREATE INDEX IF NOT EXISTS idx_events_practice ON events(practice_id);
    CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);

    CREATE INDEX IF NOT EXISTS idx_sessions_body ON practice_sessions(body_id);
    CREATE INDEX IF NOT EXISTS idx_sessions_status ON practice_sessions(status);
    CREATE INDEX IF NOT EXISTS idx_episodes_session ON practice_episodes(session_id);
    CREATE INDEX IF NOT EXISTS idx_episodes_body ON practice_episodes(body_id);
    CREATE INDEX IF NOT EXISTS idx_episodes_skill ON practice_episodes(skill_id);
    CREATE INDEX IF NOT EXISTS idx_artifacts_session ON practice_artifacts(session_id);
    CREATE INDEX IF NOT EXISTS idx_artifacts_episode ON practice_artifacts(episode_id);
    CREATE INDEX IF NOT EXISTS idx_artifacts_type ON practice_artifacts(artifact_type);
    CREATE INDEX IF NOT EXISTS idx_event_index_session ON practice_event_index(session_id);
    CREATE INDEX IF NOT EXISTS idx_event_index_episode ON practice_event_index(episode_id);
    CREATE INDEX IF NOT EXISTS idx_event_index_type ON practice_event_index(event_type);
    """

    _LEGACY_TABLES = {
        "practices": [
            "practice_id",
            "session_id",
            "episode_id",
            "robot_id",
            "robot_type",
            "task_id",
            "task_name",
            "skill_id",
            "start_time",
            "end_time",
            "duration_ms",
            "outcome",
            "reward",
            "manifest_path",
            "events_jsonl_path",
            "replay_path",
            "failure_report_path",
            "seekdb_committed",
            # DF-19 (phase-II §21): offline reconcile ledger
            "fact_ingested",
            "memory_distilled",
            "last_fact_ingest_at",
            "last_memory_distill_at",
            "fact_ingest_error",
            "memory_distill_error",
            "reconcile_required",
        ],
        "events": [
            "event_id",
            "practice_id",
            "source",
            "event_type",
            "timestamp_ns",
            "timestamp_utc",
            "action_id",
            "task_id",
            "skill_id",
            "payload_ref",
            "tags",
        ],
    }

    _INDEX_COLUMNS = (
        "event_id",
        "session_id",
        "episode_id",
        "timestamp_ns",
        "event_type",
        "artifact_id",
        "byte_offset",
        "summary_json",
    )

    _FIELDS = {
        "events": frozenset((*_LEGACY_TABLES["events"], "_wm")),
        "event_index": frozenset((*_INDEX_COLUMNS, "_wm")),
    }

    def __init__(
        self,
        db_path: Path | str,
        *,
        read_only: bool = False,
        offline_snapshot: bool = False,
        event_batch_size: int = 500,
        event_flush_ms: float = 300.0,
        event_max_queue: int = 2000,
    ):
        self._db_path = Path(db_path)
        self._read_only = read_only
        self._offline_snapshot = offline_snapshot
        if offline_snapshot and not read_only:
            raise ValueError("offline catalogs must be read-only")
        if read_only:
            uri = self._db_path.absolute().as_uri() + "?mode=ro"
            if offline_snapshot:
                from rosclaw.storage.snapshot_files import _offline_sqlite_stamp

                self._archive_stamp = _offline_sqlite_stamp(self._db_path)
                uri += "&immutable=1"
            self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        else:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._event_batch_size = event_batch_size
        self._event_flush_ms = event_flush_ms
        self._event_max_queue = event_max_queue
        # Durable-progress watermarks, keyed by the per-session ``_wm``
        # sequence the recorder attaches to every queued record.  They only
        # advance after the batch containing that sequence has been committed,
        # so ``flush_until`` never confuses "dequeued" with "persisted".
        self._watermarks = {"events": 0, "event_index": 0}
        self._completed: dict[str, set[int]] = {name: set() for name in self._watermarks}
        self._watermark_cond = threading.Condition()
        self._conflict_at: int | None = None
        self._unsequenced_conflict = False
        self._importing = False
        self._event_writer: _BatchWriter | None = None
        self._closed = False
        try:
            if read_only:
                self._conn.execute("PRAGMA query_only=ON")
                self._conn.execute("BEGIN")
                return
            self._init_schema()
            self.resume_writers()
        except BaseException:
            # close refuses to release SQLite if an acquired writer cannot
            # drain. A cleanup failure must remain visible to the caller.
            self.close()
            raise

    def _advance(self, path: str, sequences: list[int]) -> None:
        """Record contiguous progress even when a synchronous overflow commits first."""
        with self._watermark_cond:
            completed = self._completed[path]
            watermark = self._watermarks[path]
            completed.update(seq for seq in sequences if seq > watermark)
            while watermark + 1 in completed:
                watermark += 1
                completed.remove(watermark)
            self._watermarks[path] = watermark
            self._watermark_cond.notify_all()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            # Wait on short-lived lock contention (e.g. a checkpoint or a
            # concurrent reader's write txn) instead of failing the flush.
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._migrate_legacy_tables()
            self._conn.executescript(self._SCHEMA)
            self._conn.commit()

    def _migrate_legacy_tables(self) -> None:
        """Add missing columns to legacy tables so old catalogs stay usable."""
        existing_tables = {
            row[0]
            for row in self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        for table, expected_columns in self._LEGACY_TABLES.items():
            if table not in existing_tables:
                continue
            cursor = self._conn.execute(f"PRAGMA table_info({table})")
            existing = {row[1] for row in cursor.fetchall()}
            for column in expected_columns:
                if column not in existing:
                    logger.info("Migrating table %s: adding column %s", table, column)
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column}")

    def close(self) -> None:
        """Drain the owned writer before releasing SQLite; safe to repeat."""
        if self._closed:
            return
        try:
            self.suspend_writers()
        finally:
            if self._event_writer is None:
                with self._lock:
                    self._conn.close()
                    self._closed = True

    def suspend_writers(self) -> None:
        """Drain the worker without closing the connection used by read APIs.

        The owner must quiesce producers first. A failed writer stays owned
        and SQLite remains open so shutdown can be retried without data loss.
        """
        if self._event_writer is not None:
            if not self._event_writer.close():
                raise RuntimeError(
                    "PracticeCatalog batch writer shutdown failed; SQLite remains open"
                )
            self._event_writer = None
        self._check_event_conflicts()

    def resume_writers(self) -> None:
        if self._read_only:
            raise RuntimeError("PracticeCatalog is read-only")
        if self._closed:
            raise RuntimeError("PracticeCatalog is closed")
        if self._event_writer is None:
            self._event_writer = _BatchWriter(
                "events",
                self._flush_events,
                batch_size=self._event_batch_size,
                flush_interval_ms=self._event_flush_ms,
                max_queue_size=self._event_max_queue,
                progress=self._watermark_cond,
            )

    def flush(self) -> None:
        """Drain pending writes, preserving an owner's suspended state."""
        if self._closed:
            raise RuntimeError("PracticeCatalog is closed")
        if self._event_writer is not None:
            try:
                self.suspend_writers()
            finally:
                self.resume_writers()

    def _check_event_conflicts(self) -> None:
        """Legacy callers have no sequence barrier. Surface a rejected batch at drain."""
        with self._watermark_cond:
            if self._unsequenced_conflict:
                self._unsequenced_conflict = False
                raise RecordingIdentityError("event_id already belongs to another sample")

    # ------------------------------------------------------------------
    # Durability watermarks
    # ------------------------------------------------------------------

    def advance_event_index_watermark(self, sequence_id: int) -> None:
        """Advance the event-index watermark for intentionally skipped rows.

        The recorder only queues an event-index row when the JSONL write
        succeeded; for sequences without an index row the watermark must
        still advance so ``flush_until`` does not wait forever.
        """
        self._advance("event_index", [sequence_id])

    def advance_events_watermark(self, sequence_id: int) -> None:
        """Advance the events watermark for sequences that will never queue.

        Called by the recorder when a catalog insert itself failed loudly;
        the gap is reported separately by the flush barrier.
        """
        self._advance("events", [sequence_id])

    def watermarks(self) -> dict[str, int]:
        """Return current durable-progress watermarks."""
        with self._watermark_cond:
            return self._watermarks.copy()

    def flush_until(self, sequence_id: int, timeout_sec: float = 30.0) -> dict[str, Any]:
        """Wait until both event paths have persisted up to *sequence_id*.

        This is the commit-point barrier used before session finalize: it
        returns only when every queued event and event-index record whose
        ``_wm`` sequence is ``<= sequence_id`` has actually been committed to
        SQLite — never merely when the in-memory queue is empty.
        """
        with self._watermark_cond:
            writer = self._event_writer
            self._watermark_cond.wait_for(
                lambda: (
                    min(self._watermarks.values()) >= sequence_id
                    or (self._conflict_at is not None and self._conflict_at <= sequence_id)
                    or writer is None
                    or writer._flush_error is not None
                ),
                timeout=max(0.0, timeout_sec),
            )
            conflict = self._conflict_at is not None and self._conflict_at <= sequence_id
            return {
                **({"conflict_at": self._conflict_at} if conflict else {}),
                "ok": not conflict and min(self._watermarks.values()) >= sequence_id,
                "target": sequence_id,
                "events_watermark": self._watermarks["events"],
                "event_index_watermark": self._watermarks["event_index"],
            }

    # ------------------------------------------------------------------
    # Legacy compatibility
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def _write_scope(self, *, immediate: bool = False) -> Iterator[None]:
        with self._lock:
            if self._importing:
                yield
            else:
                with self._conn:
                    if immediate:
                        self._conn.execute("BEGIN IMMEDIATE")
                    yield

    @contextlib.contextmanager
    def import_recording(self) -> Iterator[None]:
        """Expose a closed offline recording only when all its projections commit."""
        with self._write_scope(immediate=True):
            if self._event_batch_size != 1 or self._importing or self._read_only:
                raise RuntimeError("Import requires its own synchronous catalog writer")
            self._importing = True
            try:
                yield
            finally:
                self._importing = False

    def _insert(self, table: str, record: dict[str, Any]) -> None:
        with self._write_scope():
            self._conn.execute(
                f"INSERT {'' if self._importing else 'OR REPLACE '}INTO {table} ({', '.join(record)}) "
                f"VALUES ({', '.join('?' for _ in record)})",
                tuple(record.values()),
            )

    def _update(self, table: str, key: str, identity: str, updates: dict[str, Any]) -> bool:
        if not updates:
            return False
        assignments = ", ".join(f"{column} = ?" for column in updates)
        with self._write_scope():
            cursor = self._conn.execute(
                f"UPDATE {table} SET {assignments} WHERE {key} = ?",
                (*updates.values(), identity),
            )
            return cursor.rowcount > 0

    def insert_practice(self, record: dict[str, Any]) -> None:
        self._insert("practices", record)

    def claim_practice(self, record: dict[str, Any]) -> None:
        """Reserve all three live identities across processes before accepting samples."""
        pid, sid, eid = record["practice_id"], record["session_id"], record["episode_id"]
        with self._write_scope(immediate=True):
            if self._conn.execute(
                """SELECT 1 FROM practices WHERE practice_id=? OR session_id=? OR episode_id=?
                   UNION ALL SELECT 1 FROM practice_sessions WHERE practice_id=? OR session_id=?
                   UNION ALL SELECT 1 FROM practice_episodes WHERE session_id=? OR episode_id=?
                   LIMIT 1""",
                (pid, sid, eid, pid, sid, sid, eid),
            ).fetchone():
                raise RecordingIdentityError("recording identity already in use")
            self._conn.execute(
                f"INSERT INTO practices ({', '.join(record)}) "
                f"VALUES ({', '.join('?' for _ in record)})",
                tuple(record.values()),
            )

    def insert_recorded_event(
        self,
        event: PracticeEventEnvelope,
        path: Path,
        byte_offset: int | None,
        *,
        timeout: float | None = None,
    ) -> None:
        """Use identical byte offsets and summaries during recording and recovery."""
        index = None
        if byte_offset is not None:
            index = {
                "session_id": event.session_id,
                "episode_id": event.episode_id,
                "artifact_id": str(path),
                "byte_offset": byte_offset,
                "summary": {
                    "source": event.source,
                    "robot_id": event.robot_id,
                    "body_id": event.body_id,
                    "task_id": event.task_id,
                    "skill_id": event.skill_id,
                },
            }
        self.insert_envelope(event, sequence=event.sequence_id, index=index, timeout=timeout)

    def insert_envelope(
        self,
        event: PracticeEventEnvelope,
        *,
        sequence: int | None = None,
        timeout: float | None = None,
        index: dict[str, Any] | None = None,
    ) -> None:
        """Use the same event projection for streaming and legacy rotating files."""
        self.insert_event(
            {
                "event_id": event.event_id,
                "practice_id": event.practice_id,
                "source": event.source,
                "event_type": event.event_type,
                "timestamp_ns": event.timestamp_ns,
                "timestamp_utc": event.timestamp_utc,
                "action_id": event.action_id,
                "task_id": event.task_id,
                "skill_id": event.skill_id,
                "payload_ref": json.dumps(event.payload_ref) if event.payload_ref else None,
                "tags": ",".join(event.tags),
                "_wm": sequence,
            },
            index=index,
            timeout=timeout,
        )

    def insert_event(
        self,
        record: dict[str, Any],
        *,
        index: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> None:
        """Queue a source event and its optional JSONL offset as one unit."""
        if index is not None:
            index = self._encode_json_fields(index, ["summary"])
            for key in ("event_id", "event_type", "timestamp_ns", "_wm"):
                if key in index and index[key] != record.get(key):
                    raise ValueError(f"Event index disagrees with source {key}")
                if key in record:
                    index[key] = record[key]
        self._enqueue({"events": dict(record), "event_index": index}, timeout=timeout)

    def insert_event_index(self, record: dict[str, Any]) -> None:
        """Allow independent index backfill for existing recordings."""
        self._enqueue({"event_index": self._encode_json_fields(record, ["summary"])})

    def _enqueue(self, item: dict[str, Any], *, timeout: float | None = None) -> None:
        if self._event_writer is None:
            raise RuntimeError("PracticeCatalog is closed")
        for path, row in item.items():
            if row is None:
                continue
            if not isinstance(row.get("event_id"), str) or not row["event_id"]:
                raise ValueError(f"{path} requires an event_id")
            if not row.keys() <= self._FIELDS[path]:
                raise ValueError(f"Unknown {path} columns: {row.keys() - self._FIELDS[path]}")
        self._event_writer.put(item, timeout=timeout)

    def _flush_events(self, batch: list[dict[str, Any]]) -> None:
        """Check occupied IDs and insert both projections under the same writer lock."""
        tables = (
            ("events", "events", self._LEGACY_TABLES["events"]),
            ("event_index", "practice_event_index", self._INDEX_COLUMNS),
        )
        progress: dict[str, list[int]] = {}
        rejected: list[int | None] = []
        with self._write_scope(immediate=True):
            occupied: dict[str, set[str]] = {}
            for path, table, _ in tables:
                ids = [item[path]["event_id"] for item in batch if item.get(path)]
                occupied[path] = set()
                for start in range(0, len(ids), 500):
                    keys = ids[start : start + 500]
                    rows = self._conn.execute(
                        f"SELECT event_id FROM {table} WHERE event_id IN ({','.join('?' for _ in keys)})",
                        keys,
                    )
                    occupied[path].update(row[0] for row in rows)
            accepted = []
            for item in batch:
                row = item.get("events") or item["event_index"]
                key = row["event_id"]
                if any(item.get(path) and key in seen for path, seen in occupied.items()):
                    if self._event_batch_size <= 1:
                        raise RecordingIdentityError("event_id already belongs to another sample")
                    rejected.append(row.get("_wm"))
                    continue
                for path, seen in occupied.items():
                    if item.get(path):
                        seen.add(key)
                accepted.append(item)

            for path, table, columns in tables:
                values = [row for item in accepted if (row := item.get(path)) is not None]
                if not values:
                    continue
                self._conn.executemany(
                    f"INSERT INTO {table} ({', '.join(columns)}) "
                    f"VALUES ({', '.join('?' for _ in columns)})",
                    (tuple(row.get(column) for column in columns) for row in values),
                )
                progress[path] = [
                    seq for row in values if isinstance((seq := row.get("_wm")), int) and seq > 0
                ]
        if rejected:
            with self._watermark_cond:
                for conflict in rejected:
                    if conflict is None:
                        self._unsequenced_conflict = True
                    elif self._conflict_at is None or conflict < self._conflict_at:
                        self._conflict_at = conflict
                self._watermark_cond.notify_all()
        for path, sequences in progress.items():
            if sequences:
                self._advance(path, sequences)

    def update_practice(
        self,
        practice_id: str,
        updates: dict[str, Any],
    ) -> bool:
        return self._update("practices", "practice_id", practice_id, updates)

    def get_practice(self, practice_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM practices WHERE practice_id = ?",
                (practice_id,),
            ).fetchone()
        return dict(row) if row else None

    def count_practices(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM practices").fetchone()[0])

    def recorded_event(self, event_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM events WHERE event_id = ?", (event_id,)
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def _recorded_ids(rows: sqlite3.Cursor) -> set[str]:
        from rosclaw.practice.storage.events import check_event_id

        ids: set[str] = set()
        for row in rows:
            check_event_id(row[0], ids)
        return ids

    def recording_event_ids(self, practice_id: str) -> tuple[set[str], set[str]]:
        """Read source and index identities from the same catalog snapshot."""
        with self._lock:
            source = self._conn.execute(
                "SELECT event_id FROM events WHERE practice_id = ?", (practice_id,)
            )
            ids = self._recorded_ids(source)
            practice = self.get_practice(practice_id)
            if not practice:
                return ids, set()
            column = "episode_id" if practice["episode_id"] else "session_id"
            index = self._conn.execute(
                f"SELECT event_id FROM practice_event_index WHERE {column} = ?", (practice[column],)
            )
            return ids, self._recorded_ids(index)

    @classmethod
    @contextlib.contextmanager
    def recording_snapshot(cls, root: Path, path: Path) -> Iterator[PracticeCatalog]:
        """Keep metadata and artifact reads in a single read-only transaction."""
        from rosclaw.storage.snapshot_files import _file_at

        with _file_at(root, path):
            for suffix in ("-wal", "-shm", "-journal"):
                if path.with_name(path.name + suffix).is_symlink():
                    raise ValueError("practice catalog sidecars must be unlinked")
            with cls(path, read_only=True) as catalog:
                yield catalog

    def recording_commits(self, start: int, limit: int) -> list[dict[str, Any]]:
        """Page the recorder's final manifest inserts in commit order, including the anchor.

        The live catalog is append-only. The follower checks the anchor on
        resume because rebuilding the catalog can renumber artifact rowids.
        """
        if not self._read_only:
            raise RuntimeError("Recording export requires a read-only snapshot")
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT f.rowid AS position, s.practice_id, f.episode_id,
                       f.sha256 AS manifest_sha256, m.sha256 AS mcap_sha256
                FROM practice_artifacts f
                JOIN practice_sessions s ON s.session_id = f.session_id
                JOIN practice_artifacts m ON m.artifact_id = s.practice_id || '_events_mcap'
                WHERE f.artifact_type = 'manifest' AND f.rowid >= ?
                  AND f.artifact_id = s.practice_id || '_manifest'
                  AND s.event_count > 0
                ORDER BY f.rowid LIMIT ?
                """,
                (start, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def sealed_recording(self, practice_id: str) -> sqlite3.Row | None:
        """Resolve the closed recording and its commit evidence in one read snapshot."""
        if not self._read_only:
            raise RuntimeError("Recording export requires a read-only snapshot")
        with self._lock:
            row = self._conn.execute(
                """
                SELECT p.practice_id, p.robot_id, p.session_id, p.episode_id, p.end_time,
                       s.body_id, e.outcome, s.event_count, s.metadata_json,
                       m.path AS mcap_path,
                       m.sha256 AS mcap_sha256, m.size_bytes AS mcap_bytes,
                       f.sha256 AS manifest_sha256, f.path AS manifest_path
                FROM practices p
                JOIN practice_sessions s ON s.session_id = p.session_id
                     AND s.practice_id = p.practice_id AND s.status = 'closed'
                JOIN practice_episodes e ON e.episode_id = p.episode_id
                     AND e.session_id = s.session_id AND e.body_id IS s.body_id
                JOIN practice_artifacts m ON m.artifact_id = p.practice_id || '_events_mcap'
                     AND m.session_id = p.session_id AND m.episode_id = p.episode_id
                     AND m.artifact_type = 'events_mcap'
                JOIN practice_artifacts f ON f.artifact_id = p.practice_id || '_manifest'
                     AND f.session_id = p.session_id AND f.episode_id = p.episode_id
                     AND f.artifact_type = 'manifest'
                WHERE p.practice_id = ? AND p.end_time IS NOT NULL
                """,
                (practice_id,),
            ).fetchone()
            if row is None:
                return None
            count = row["event_count"]
            metadata = parse_json_object(row["metadata_json"] or "{}")
            validate_recording_commit(practice_id, count, metadata)
            # Validate the actual row identities without loading an entire session into RAM.
            matched = self._conn.execute(
                """SELECT COUNT(*) FROM events e
                   JOIN practice_event_index i ON i.event_id = e.event_id
                   WHERE e.practice_id = ? AND i.session_id = ? AND i.episode_id = ?
                     AND e.event_type = i.event_type AND e.timestamp_ns = i.timestamp_ns
                     AND i.byte_offset >= 0""",
                (practice_id, row["session_id"], row["episode_id"]),
            ).fetchone()[0]
            indexed = self._conn.execute(
                "SELECT COUNT(*) FROM practice_event_index WHERE episode_id = ?",
                (row["episode_id"],),
            ).fetchone()[0]
            if count != matched or count != indexed or count != self.count_events(practice_id):
                raise ValueError("incomplete recording event index")
            return row

    def pending_practices(self) -> list[dict[str, Any]]:
        """Filter recovery work at the recording index, before loading rows."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM practices WHERE reconcile_required = 1 "
                "OR COALESCE(memory_distilled, 0) != 1 "
                "OR (COALESCE(fact_ingested, 0) != 1 AND COALESCE(seekdb_committed, 0) != 1)"
            ).fetchall()
        return [dict(row) for row in rows]

    def list_practices(
        self,
        robot_id: str | None = None,
        task_id: str | None = None,
        outcome: str | None = None,
        limit: int = 100,
        *,
        episode_id: str | None = None,
    ) -> list[dict[str, Any]]:
        where: list[str] = []
        params: list[Any] = []
        if episode_id is not None:
            where.append("episode_id = ?")
            params.append(episode_id)
        if robot_id:
            where.append("robot_id = ?")
            params.append(robot_id)
        if task_id:
            where.append("task_id = ?")
            params.append(task_id)
        if outcome:
            where.append("outcome = ?")
            params.append(outcome)
        sql = "SELECT * FROM practices"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY start_time DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def count_events(self, practice_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM events WHERE practice_id = ?",
                (practice_id,),
            ).fetchone()
        return row[0] if row else 0

    def count_source_events(self, practice_id: str) -> int:
        """Count practice events excluding runtime lifecycle markers."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM events WHERE practice_id = ? "
                "AND event_type NOT IN ('runtime.start', 'runtime.stop')",
                (practice_id,),
            ).fetchone()
        return row[0] if row else 0

    # ------------------------------------------------------------------
    # v2: sessions
    # ------------------------------------------------------------------

    def insert_session(self, record: dict[str, Any]) -> None:
        record = self._encode_json_fields(record, ["metadata"])
        self._insert("practice_sessions", record)

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM practice_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return self._decode_json_field(dict(row), "metadata_json")

    def list_sessions(
        self,
        body_id: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        where: list[str] = []
        params: list[Any] = []
        if body_id:
            where.append("body_id = ?")
            params.append(body_id)
        if status:
            where.append("status = ?")
            params.append(status)
        sql = "SELECT * FROM practice_sessions"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY started_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._decode_json_field(dict(row), "metadata_json") for row in rows]

    def update_session(self, session_id: str, updates: dict[str, Any]) -> bool:
        updates = dict(updates)
        if "metadata" in updates:
            updates["metadata_json"] = json.dumps(updates.pop("metadata"), ensure_ascii=False)
        return self._update("practice_sessions", "session_id", session_id, updates)

    # ------------------------------------------------------------------
    # v2: episodes
    # ------------------------------------------------------------------

    def insert_episode(self, record: dict[str, Any]) -> None:
        record = self._encode_json_fields(record, ["failure_labels", "metrics"])
        if "success" in record:
            record["success"] = 1 if record["success"] else 0
        self._insert("practice_episodes", record)

    def get_episode(self, episode_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM practice_episodes WHERE episode_id = ?",
                (episode_id,),
            ).fetchone()
        if row is None:
            return None
        return self._decode_episode_row(row)

    def list_episodes(
        self,
        session_id: str | None = None,
        body_id: str | None = None,
        skill_id: str | None = None,
        outcome: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        where: list[str] = []
        params: list[Any] = []
        if session_id:
            where.append("session_id = ?")
            params.append(session_id)
        if body_id:
            where.append("body_id = ?")
            params.append(body_id)
        if skill_id:
            where.append("skill_id = ?")
            params.append(skill_id)
        if outcome:
            where.append("outcome = ?")
            params.append(outcome)
        sql = "SELECT * FROM practice_episodes"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY started_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._decode_episode_row(row) for row in rows]

    def update_episode(self, episode_id: str, updates: dict[str, Any]) -> bool:
        updates = self._encode_json_fields(updates, ["failure_labels", "metrics"])
        if "success" in updates:
            updates["success"] = 1 if updates["success"] else 0
        return self._update("practice_episodes", "episode_id", episode_id, updates)

    # ------------------------------------------------------------------
    # v2: artifacts
    # ------------------------------------------------------------------

    def insert_artifact_v2(self, record: dict[str, Any]) -> None:
        record = self._encode_json_fields(record, ["metadata"])
        self._insert("practice_artifacts", record)

    def get_artifact_v2(self, artifact_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM practice_artifacts WHERE artifact_id = ?",
                (artifact_id,),
            ).fetchone()
        if row is None:
            return None
        return self._decode_json_field(dict(row), "metadata_json")

    def session_artifacts(self, session_id: str) -> Iterator[dict[str, Any]]:
        """Visit all rows in a verification snapshot, independent of UI page size."""
        with self._lock, contextlib.closing(self._conn.execute(
            "SELECT * FROM practice_artifacts WHERE session_id = ?", (session_id,)
        )) as cursor:
            for row in cursor:
                yield self._decode_json_field(dict(row), "metadata_json")

    def list_artifacts_v2(
        self,
        session_id: str | None = None,
        episode_id: str | None = None,
        artifact_type: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        where: list[str] = []
        params: list[Any] = []
        if session_id:
            where.append("session_id = ?")
            params.append(session_id)
        if episode_id:
            where.append("episode_id = ?")
            params.append(episode_id)
        if artifact_type:
            where.append("artifact_type = ?")
            params.append(artifact_type)
        sql = "SELECT * FROM practice_artifacts"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._decode_json_field(dict(row), "metadata_json") for row in rows]

    # ------------------------------------------------------------------
    # v2: event index
    # ------------------------------------------------------------------

    def get_event_index(self, event_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM practice_event_index WHERE event_id = ?",
                (event_id,),
            ).fetchone()
        if row is None:
            return None
        return self._decode_json_field(dict(row), "summary_json")

    def list_event_index(
        self,
        session_id: str | None = None,
        episode_id: str | None = None,
        event_type: str | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        where: list[str] = []
        params: list[Any] = []
        if session_id:
            where.append("session_id = ?")
            params.append(session_id)
        if episode_id:
            where.append("episode_id = ?")
            params.append(episode_id)
        if event_type:
            where.append("event_type = ?")
            params.append(event_type)
        sql = "SELECT * FROM practice_event_index"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY timestamp_ns LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._decode_json_field(dict(row), "summary_json") for row in rows]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _encode_json_fields(record: dict[str, Any], fields: list[str]) -> dict[str, Any]:
        record = dict(record)
        for field_name in fields:
            json_field = f"{field_name}_json"
            if field_name in record:
                record[json_field] = record.pop(field_name)
            if json_field in record and not isinstance(record[json_field], str):
                record[json_field] = json.dumps(record[json_field], ensure_ascii=False)
        return record

    def _decode_json_field(self, data: dict[str, Any], json_field: str) -> dict[str, Any]:
        data = dict(data)
        value = data.get(json_field)
        if self._read_only and value is not None:
            data[json_field] = parse_json_value(value)
        elif isinstance(value, str):
            with contextlib.suppress(json.JSONDecodeError):
                data[json_field] = json.loads(value)
        return data

    def _decode_episode_row(self, row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data = self._decode_json_field(data, "failure_labels_json")
        data = self._decode_json_field(data, "metrics_json")
        if "success" in data and data["success"] is not None:
            if self._read_only and (type(data["success"]) is not int or data["success"] not in (0, 1)):
                raise ValueError("invalid episode success flag")
            data["success"] = bool(data["success"])
        return data

    def __enter__(self) -> PracticeCatalog:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
        if self._offline_snapshot and exc_type is None:
            from rosclaw.storage.snapshot_files import _offline_sqlite_stamp

            if self._archive_stamp != _offline_sqlite_stamp(self._db_path):
                raise ValueError("offline Practice catalog changed during inspection")
