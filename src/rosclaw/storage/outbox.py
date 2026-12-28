"""Local outbox for asynchronous upstream persistence.

The outbox decouples event producers (e.g. :class:`SeekDBBridge`) from the
availability of the remote SeekDB HTTP adapter.  Events are written to a local
SQLite outbox synchronously; background workers drain the outbox by calling
the upstream committer.  If the upstream is down, records accumulate with
exponential backoff until they succeed or exceed ``max_retries`` and are moved
to the dead-letter table.

Delivery semantics (PR-DB-1):

* **At-least-once delivery** — records are claimed under a lease, only marked
  ``delivered`` after the remote commit succeeded, and reclaimed when a worker
  crashes mid-flight (lease expiry).
* **Idempotent enqueue** — every record carries an ``idempotency_key`` with a
  partial unique index; re-enqueueing the same logical entity returns the
  existing record instead of duplicating it.
* **Idempotent remote upsert** — the worker injects the key into the payload
  before handing it to the committer, so the remote side can upsert by key.
  At-least-once + idempotent upsert = effectively once; never advertised as
  strict exactly-once.

State machine::

    pending ──claim──▶ inflight ──commit ok──▶ delivered (retained, then purged)
    pending/inflight ──failure──▶ retry ──claim──▶ inflight
    retry over limit ──▶ outbox_dead_letters
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import socket
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rosclaw.contracts.common import fact_digest, fact_json
from rosclaw.utils.files import check_json_fields, parse_json_object

logger = logging.getLogger("rosclaw.storage.outbox")

_ROUTE_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS outbox_routes (target TEXT PRIMARY KEY, digest TEXT NOT NULL)"
)
_ACTIVE_STATUSES = ("pending", "retry", "inflight")
_ACTIVE_PLACEHOLDERS = ", ".join("?" for _ in _ACTIVE_STATUSES)


_canonical_sha256 = fact_digest


def _checked_payload(row: sqlite3.Row) -> dict[str, Any]:
    """Verify persisted content before claiming, reusing or requeuing an identity."""
    try:
        payload = parse_json_object(row["payload_json"])
        digest = row["payload_sha256"]
        if digest is None and all(
            row[field] is None for field in ("idempotency_key", "entity_id", "entity_type")
        ):
            # Pre-v2 rows had neither a key nor a checksum.
            return payload
        if digest == fact_digest(payload):
            return payload
    except (ValueError, TypeError, RecursionError):
        pass
    raise ValueError("Outbox payload checksum mismatch")


@dataclass
class OutboxRecord:
    """A single pending upstream commit record."""

    id: str
    target: str
    payload: dict[str, Any]
    created_at: float
    retry_count: int = 0
    next_retry_at: float | None = None
    error_log: str | None = None
    idempotency_key: str | None = None
    entity_type: str | None = None
    entity_id: str | None = None
    payload_sha256: str | None = None
    status: str = "pending"
    lease_owner: str | None = None
    lease_expires_at: float | None = None
    updated_at: float | None = None
    remote_revision: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "target": self.target,
            "payload_json": json.dumps(self.payload),
            "created_at": self.created_at,
            "retry_count": self.retry_count,
            "next_retry_at": self.next_retry_at,
            "error_log": self.error_log,
            "idempotency_key": self.idempotency_key,
            "entity_type": self.entity_type,
            "entity_id": self.entity_id,
            "payload_sha256": self.payload_sha256,
            "status": self.status,
            "lease_owner": self.lease_owner,
            "lease_expires_at": self.lease_expires_at,
            "updated_at": self.updated_at,
            "remote_revision": self.remote_revision,
        }


def _has_unsettled_lease(db: sqlite3.Connection) -> bool:
    """An expired, well-formed claim can be recovered by the ordinary claim path."""
    return db.execute(
        "SELECT 1 FROM outbox WHERE status='inflight' AND ("
        "typeof(lease_expires_at) NOT IN ('real', 'integer') OR lease_expires_at <= 0 "
        "OR lease_expires_at >= ? OR typeof(lease_owner) != 'text' OR trim(lease_owner) = '') LIMIT 1",
        (time.time(),),
    ).fetchone() is not None


def _route_digest(workspace: Path, destination: str) -> str:
    return fact_digest({"workspace": str(workspace.resolve()), "destination": destination})


def _review_record(row: sqlite3.Row, payload: dict[str, Any]) -> None:
    """Keep producer, payload and transport identity consistent for each bound route."""
    entity = row["entity_id"]
    key = row["idempotency_key"]
    if not isinstance(entity, str) or not entity.strip() or not isinstance(key, str):
        raise ValueError("Missing event identity")
    if row["target"] == "active_projection" and row["entity_type"] == "memory":
        prefix = f"memory:{entity}:active_projection:"
        suffix = key.removeprefix(prefix)
        if (
            key.startswith(prefix)
            and len(suffix) == 64 and all(c in "0123456789abcdef" for c in suffix)
            and payload.get("id", payload.get("memory_id")) == entity
            and payload.get("memory_id", entity) == entity
        ):
            return
    elif (
        row["target"] == "seekdb_http" and row["entity_type"] == "praxis_event"
        and key == f"praxis_event:{entity}" and payload.get("practice_id") == entity
        and payload.get("idempotency_key", key) == key
    ):
        return
    raise ValueError("Runtime event identity mismatch")


class OutboxStore:
    """SQLite-backed durable outbox for upstream events.

    Schema v2 adds idempotency keys, a pending/inflight/retry/delivered
    status machine, and lease-based multi-worker claiming.  Existing v1
    databases are migrated in place via ``ALTER TABLE ADD COLUMN``.
    """

    _NEW_OUTBOX_COLUMNS = {
        "idempotency_key": "TEXT",
        "entity_type": "TEXT",
        "entity_id": "TEXT",
        "payload_sha256": "TEXT",
        "status": "TEXT DEFAULT 'pending'",
        "lease_owner": "TEXT",
        "lease_expires_at": "REAL",
        "updated_at": "REAL",
        "remote_revision": "TEXT",
    }

    _NEW_DEAD_LETTER_COLUMNS = {
        "idempotency_key": "TEXT",
        "entity_type": "TEXT",
        "entity_id": "TEXT",
        "payload_sha256": "TEXT",
    }

    def __init__(
        self,
        db_path: str = "~/.rosclaw/storage/outbox.sqlite",
        max_records: int = 100_000,
        delivered_retention_sec: float = 3600.0,
        *,
        workspace: Path | None = None,
    ):
        if max_records < 1:
            raise ValueError("max_records must be at least 1")
        self._db_path = db_path
        self._max_records = max_records
        self._delivered_retention_sec = delivered_retention_sec
        self._conn: sqlite3.Connection | None = None
        self._delivery: tuple[str, str | None] | None = None
        self._workspace = workspace
        self._routes: dict[str, str] = {}
        self._lock = threading.RLock()

    def connect(self) -> None:
        with self._lock:
            if self._conn is not None:
                return
            path = Path(self._db_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            try:
                # Serialize upgrades across processes. SQLite otherwise commits
                # individual DDL statements before the first DML statement.
                with self._conn:
                    self._conn.execute("BEGIN IMMEDIATE")
                    self._create_tables()
            except BaseException:
                self.close()
                raise

    @property
    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            self.connect()
        assert self._conn is not None
        return self._conn

    @property
    def path(self) -> Path:
        return Path(self._db_path).expanduser().absolute()

    def bind_route(self, target: str, destination: str) -> None:
        """Pin one runtime consumer without adopting unidentified past events."""
        if not target.strip() or not destination.strip():
            raise ValueError("invalid outbox route")
        digest = _route_digest(self._workspace or self.path.parent, destination)
        with self._lock, self._connection as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM outbox_delivery").fetchone() or db.execute(
                "SELECT 1 FROM outbox_checkpoint LIMIT 1"
            ).fetchone():
                raise ValueError("use a dedicated outbox for each fact type")
            saved = db.execute(
                "SELECT digest FROM outbox_routes WHERE target=?", (target,)
            ).fetchone()
            if saved is None:
                for table in ("outbox", "outbox_dead_letters"):
                    if db.execute(
                        f"SELECT 1 FROM {table} WHERE target NOT IN "
                        "(SELECT target FROM outbox_routes) LIMIT 1"
                    ).fetchone():
                        raise ValueError("unbound outbox records require destination reconciliation")
                db.execute("INSERT INTO outbox_routes VALUES (?, ?)", (target, digest))
            elif saved["digest"] != digest:
                raise ValueError("runtime outbox destination changed")
            self._routes[target] = digest

    def bind_delivery(self, target: str, destination: str | None) -> None:
        """Claim a dedicated spool, even when the import has no live feed cursor."""
        if not target.strip() or (destination is not None and (
            len(destination) != 64 or any(c not in "0123456789abcdef" for c in destination)
        )):
            raise ValueError("invalid fact destination binding")
        with self._lock, self._connection as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM outbox_routes LIMIT 1").fetchone():
                raise ValueError("use a dedicated outbox for each fact type")
            row = db.execute("SELECT target, destination FROM outbox_delivery").fetchone()
            if row is None:
                # Pre-upgrade queues may already contain undelivered or quarantined facts.
                for table in ("outbox_checkpoint", "outbox", "outbox_dead_letters"):
                    if db.execute(
                        f"SELECT 1 FROM {table} WHERE target != ? LIMIT 1", (target,)
                    ).fetchone():
                        raise ValueError("use a dedicated outbox for each fact type")
                if _has_unsettled_lease(db):
                    raise ValueError("cannot bind a fact outbox with an active lease")
                db.execute("INSERT INTO outbox_delivery VALUES (1, ?, ?)", (target, destination))
            elif row["target"] != target:
                raise ValueError("use a dedicated outbox for each fact type")
            elif row["destination"] is None and destination is not None:
                db.execute("UPDATE outbox_delivery SET destination = ?", (destination,))
            elif row["destination"] != destination:
                raise ValueError("fact outbox destination is incomplete or changed")

            self._delivery = (target, destination)

    def _require_delivery(
        self, db: sqlite3.Connection, target: str | None, *, staging: bool = False
    ) -> None:
        """Check the durable binding inside the mutation, including already-open connections."""
        binding = db.execute("SELECT target, destination FROM outbox_delivery").fetchone()
        if binding is None:
            if self._delivery is not None:
                raise ValueError("fact outbox destination is missing")
            routes = dict(db.execute("SELECT target, digest FROM outbox_routes"))
            if routes or self._routes:
                if target is None or target not in routes:
                    raise ValueError("explicit bound outbox route required")
                if routes[target] != self._routes.get(target):
                    raise ValueError("runtime outbox destination is incomplete or changed")
            return
        if target != binding["target"]:
            raise ValueError("use a dedicated outbox for each fact type")
        if self._delivery != tuple(binding) or (not staging and binding["destination"] is None):
            raise ValueError("fact outbox destination is incomplete or changed")

    def checkpoint(self, target: str) -> tuple[str, str | None] | None:
        """Latest committed cursor and digest of the preceding external cursor."""
        with self._lock:
            row = self._connection.execute(
                "SELECT cursor, previous FROM outbox_checkpoint WHERE target = ?", (target,)
            ).fetchone()
            return (row[0], row[1]) if row else None

    def advance_checkpoint(self, target: str, cursor: str, previous: str | None) -> None:
        """Commit only after enqueue, before publishing the external cursor."""
        with self._lock, self._connection as db:
            db.execute("BEGIN IMMEDIATE")
            row = self.checkpoint(target)
            if (row[0] if row else None) != previous:
                raise ValueError("outbox checkpoint changed during staging")
            digest = hashlib.sha256(previous.encode()).hexdigest() if previous else None
            db.execute(
                "INSERT INTO outbox_checkpoint(target, cursor, previous) VALUES (?, ?, ?) "
                "ON CONFLICT(target) DO UPDATE SET cursor=excluded.cursor, previous=excluded.previous",
                (target, cursor, digest),
            )

    def _create_tables(self) -> None:
        with self._lock:
            self._connection.execute(_ROUTE_SCHEMA)
            self._connection.execute(
                "CREATE TABLE IF NOT EXISTS outbox_delivery ("
                "id INTEGER PRIMARY KEY CHECK (id = 1), target TEXT NOT NULL, destination TEXT)"
            )
            self._connection.execute(
                "CREATE TABLE IF NOT EXISTS outbox_checkpoint ("
                "target TEXT PRIMARY KEY, cursor TEXT NOT NULL, previous TEXT)"
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS outbox (
                    id TEXT PRIMARY KEY,
                    target TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    retry_count INTEGER DEFAULT 0,
                    next_retry_at REAL,
                    error_log TEXT
                )
                """
            )
            self._migrate_columns("outbox", self._NEW_OUTBOX_COLUMNS)
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_outbox_next_retry ON outbox(next_retry_at)"
            )
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_outbox_created_at ON outbox(created_at)"
            )
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_outbox_status_retry ON outbox(status, next_retry_at)"
            )
            # Idempotency is target-scoped: separate upstreams may legitimately
            # use the same logical key without suppressing each other.
            # Replace the old globally unique key only during migration.
            definition = (
                "CREATE UNIQUE INDEX idx_outbox_idempotency ON outbox(target, idempotency_key) "
                "WHERE idempotency_key IS NOT NULL"
            )
            existing = self._connection.execute(
                "SELECT sql FROM sqlite_master WHERE type='index' AND tbl_name='outbox' "
                "AND name='idx_outbox_idempotency'"
            ).fetchone()
            if existing is None or " ".join(existing[0].split()) != definition:
                self._connection.execute("DROP INDEX IF EXISTS idx_outbox_idempotency")
                self._connection.execute(definition)
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS outbox_dead_letters (
                    id TEXT PRIMARY KEY,
                    target TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    retry_count INTEGER NOT NULL,
                    failed_at REAL NOT NULL,
                    error_log TEXT
                )
                """
            )
            self._migrate_columns("outbox_dead_letters", self._NEW_DEAD_LETTER_COLUMNS)
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_dead_letters_created_at ON outbox_dead_letters(created_at)"
            )
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_dead_letters_key "
                "ON outbox_dead_letters(target, idempotency_key)"
            )
            # Normalize legacy rows that predate the status column.
            self._connection.execute(
                "UPDATE outbox SET status = CASE WHEN retry_count > 0 THEN 'retry' ELSE 'pending' END "
                "WHERE status IS NULL"
            )

    def _migrate_columns(self, table: str, columns: dict[str, str]) -> None:
        existing = {row[1] for row in self._connection.execute(f"PRAGMA table_info({table})")}
        for name, ddl in columns.items():
            if name not in existing:
                logger.info("Migrating outbox table %s: adding column %s", table, name)
                self._connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")

    # ------------------------------------------------------------------
    # Enqueue
    # ------------------------------------------------------------------

    def enqueue(
        self,
        target: str,
        payload: dict[str, Any],
        *,
        idempotency_key: str | None = None,
        entity_type: str | None = None,
        entity_id: str | None = None,
    ) -> str:
        """Add *payload* to the outbox for *target*.

        Capacity exhaustion is reported to the producer instead of deleting an
        older, unacknowledged record. This preserves the durable-outbox
        guarantee and lets the caller apply backpressure or stop safely.

        Enqueue is idempotent on ``idempotency_key``: enqueueing the same
        payload twice returns the existing record id. A key reused for a
        different payload raises ValueError. Dead letters reserve their key
        until explicitly requeued, even on feed replay. When no key is supplied one is derived as
        ``<entity_type|record>:<entity_id|uuid>:<payload-hash-prefix>``.
        """
        record_id = str(uuid.uuid4())
        now = time.time()
        if not isinstance(target, str) or not target.strip():
            raise ValueError("Expected a nonempty outbox target")
        for field in (entity_type, entity_id, idempotency_key):
            if field is not None and (not isinstance(field, str) or not field.strip()):
                raise ValueError("Expected a nonempty string for outbox identity")
        if not isinstance(payload, dict):
            raise ValueError("Expected an outbox payload object")
        check_json_fields(payload)
        payload_json = fact_json(payload)
        payload_sha = hashlib.sha256(payload_json.encode()).hexdigest()
        if idempotency_key is None:
            idempotency_key = (
                f"{entity_type or 'record'}:{entity_id or record_id}:{payload_sha[:16]}"
            )
        if payload.get("idempotency_key", idempotency_key) != idempotency_key:
            raise ValueError("Conflicting outbox idempotency key")
        with self._lock, self._connection as db:
            db.execute("BEGIN IMMEDIATE")
            self._require_delivery(db, target, staging=True)
            existing = self._matching_outbox_id(
                target, idempotency_key, payload_sha, entity_type, entity_id
            )
            if existing is not None:
                return existing
            self._check_capacity()
            db.execute(
                """
                INSERT INTO outbox (
                    id, target, payload_json, created_at, retry_count, next_retry_at,
                    idempotency_key, entity_type, entity_id, payload_sha256,
                    status, updated_at
                )
                VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    record_id,
                    target,
                    payload_json,
                    now,
                    now,
                    idempotency_key,
                    entity_type,
                    entity_id,
                    payload_sha,
                    now,
                ),
            )
        return record_id

    def _check_capacity(self) -> None:
        count = self._connection.execute(
            f"SELECT COUNT(*) FROM outbox WHERE status IN ({_ACTIVE_PLACEHOLDERS})",
            _ACTIVE_STATUSES,
        ).fetchone()[0]
        if count >= self._max_records:
            raise OverflowError(
                f"Outbox capacity exhausted ({self._max_records} records); "
                "refusing to discard unacknowledged data"
            )

    def _matching_outbox_id(
        self,
        target: str,
        key: str,
        payload_sha: str,
        entity_type: str | None,
        entity_id: str | None,
    ) -> str | None:
        columns = "id, payload_sha256, payload_json, idempotency_key, entity_type, entity_id"
        matches = self._connection.execute(
            f"SELECT {columns} FROM outbox WHERE target = ? AND idempotency_key = ? "
            f"UNION ALL SELECT {columns} FROM outbox_dead_letters "
            "WHERE target = ? AND idempotency_key = ? LIMIT 2",
            (target, key, target, key),
        ).fetchall()
        if not matches:
            return None
        if len(matches) != 1:
            raise ValueError("Ambiguous outbox idempotency key")
        existing = matches[0]
        _checked_payload(existing)
        if (existing["entity_type"], existing["entity_id"]) != (entity_type, entity_id):
            raise ValueError("Different outbox entity for the same idempotency key")
        stored_sha = existing["payload_sha256"]
        if stored_sha != payload_sha:
            raise ValueError(
                f"Outbox target {target!r} and key {key!r} already contain a different payload"
            )
        return str(existing["id"])

    # ------------------------------------------------------------------
    # Claim / delivery lifecycle
    # ------------------------------------------------------------------

    def claim(
        self,
        limit: int = 100,
        *,
        owner: str,
        lease_sec: float = 30.0,
        max_retries: int | None = 10,
        target: str | None = None,
    ) -> list[OutboxRecord]:
        """Atomically claim up to *limit* ready records under a lease.

        A record is claimable when it is ``pending``/``retry``, due for
        delivery, and under the retry cap — or when it is ``inflight`` with an
        expired lease (its previous worker crashed).  Selection and update share a
        write transaction so concurrent workers acquire disjoint leases.  Claimed records whose stored payload no longer
        matches its SHA-256 are moved straight to dead letters (corrupt
        payloads must never be uploaded as ``{}``).
        """
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("Expected a nonempty outbox lease owner")
        target_clause = " AND target = ?" if target is not None else ""
        target_params: tuple[str, ...] = (target,) if target is not None else ()
        with self._lock, self._connection as db:
            # Different store instances do not share the Python lock. Serialize
            # selection, assignment and snapshot, then validate after commit.
            db.execute("BEGIN IMMEDIATE")
            self._require_delivery(db, target)
            now = time.time()
            candidates = db.execute(
                f"""
                SELECT id FROM outbox
                WHERE ((
                        status IN ('pending', 'retry')
                        AND (next_retry_at IS NULL OR next_retry_at <= ?)
                        AND (? IS NULL OR retry_count < ?)
                      )
                   OR (status = 'inflight' AND lease_expires_at < ?))
                  {target_clause}
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (now, max_retries, max_retries, now, *target_params, limit),
            ).fetchall()
            candidate_ids = [row["id"] for row in candidates]
            if not candidate_ids:
                return []
            placeholders = ", ".join("?" for _ in candidate_ids)
            db.execute(
                f"""
                UPDATE outbox
                SET status = 'inflight', lease_owner = ?, lease_expires_at = ?, updated_at = ?
                WHERE id IN ({placeholders})
                """,
                (owner, now + lease_sec, now, *candidate_ids),
            )
            rows = db.execute(
                f"SELECT * FROM outbox WHERE id IN ({placeholders}) ORDER BY created_at ASC",
                candidate_ids,
            ).fetchall()

            runtime_route = target is not None and target in self._routes
        records: list[OutboxRecord] = []
        for row in rows:
            try:
                reason = "payload checksum mismatch"
                payload = _checked_payload(row)
                if runtime_route:
                    reason = "event identity mismatch"
                    _review_record(row, payload)
            except ValueError:
                logger.error("Outbox record %s: %s", row["id"], reason)
                self._move_to_dead_letters(row, retry_count=row["retry_count"], error=reason)
            else:
                records.append(self._row_to_record(row, payload))
        return records

    def _move_to_dead_letters(
        self, row: sqlite3.Row, *, retry_count: int, error: str | None
    ) -> None:
        with self._lock, self._connection as db:
            # Validation runs outside the write lock. Never quarantine a newer claim.
            deleted = db.execute(
                "DELETE FROM outbox WHERE id = ? AND status = ? AND lease_owner IS ? "
                "AND lease_expires_at IS ?",
                (row["id"], row["status"], row["lease_owner"], row["lease_expires_at"]),
            )
            if not deleted.rowcount:
                return
            now = time.time()
            db.execute(
                """
                INSERT INTO outbox_dead_letters
                    (id, target, payload_json, created_at, retry_count, failed_at, error_log,
                     idempotency_key, entity_type, entity_id, payload_sha256)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["id"],
                    row["target"],
                    row["payload_json"],
                    row["created_at"],
                    retry_count,
                    now,
                    error,
                    row["idempotency_key"],
                    row["entity_type"],
                    row["entity_id"],
                    row["payload_sha256"],
                ),
            )

    def pending(self, limit: int = 100, max_retries: int | None = None) -> list[OutboxRecord]:
        """Return records that are ready for retry (read-only, no lease).

        Kept for inspection and backward compatibility; workers use
        :meth:`claim` so concurrent drainers cannot double-deliver.
        """
        now = time.time()
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM outbox
                WHERE status IN ('pending', 'retry')
                  AND (next_retry_at IS NULL OR next_retry_at <= ?)
                  AND (? IS NULL OR retry_count < ?)
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (now, max_retries, max_retries, limit),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def mark_delivered(
        self,
        record_id: str,
        *,
        owner: str | None = None,
        remote_revision: str | None = None,
    ) -> None:
        """Mark a record delivered after the remote commit succeeded.

        Delivered rows are retained for ``delivered_retention_sec`` so the
        delivery is observable and reconcilable, then purged. Only the current
        lease owner may settle in-flight work. Direct delivery without an owner
        is confined to unclaimed rows. A delivered receipt is immutable.
        """
        now = time.time()
        with self._lock, self._connection as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT target FROM outbox WHERE id = ?", (record_id,)).fetchone()
            if row is None:
                return
            self._require_delivery(db, row["target"])
            cursor = db.execute(
                """
                UPDATE outbox
                SET status = 'delivered', lease_owner = NULL, lease_expires_at = NULL,
                    updated_at = ?, remote_revision = ?
                WHERE id = ? AND lease_owner IS ? AND status != 'delivered'
                """,
                (now, remote_revision, record_id, owner),
            )
            if cursor.rowcount == 0 and owner is not None:
                logger.warning(
                    "mark_delivered(%s) ignored: lease not owned by %s", record_id, owner
                )

    def wake_retries(self, target: str, ids: set[str]) -> None:
        """Make delayed retries eligible without changing their identity or failure count."""
        now = time.time()
        with self._lock, self._connection as db:
            db.execute("BEGIN IMMEDIATE")
            self._require_delivery(db, target)
            db.executemany(
                """UPDATE outbox SET next_retry_at = ?
                   WHERE target = ? AND id = ? AND status = 'retry' AND next_retry_at > ?""",
                ((now, target, key, now) for key in ids),
            )

    def purge_delivered(
        self, retention_sec: float | None = None, *, target: str | None = None
    ) -> int:
        """Delete delivered rows older than the retention window."""
        retention = self._delivered_retention_sec if retention_sec is None else retention_sec
        cutoff = time.time() - retention
        with self._lock, self._connection as db:
            db.execute("BEGIN IMMEDIATE")
            self._require_delivery(db, target)
            cursor = db.execute(
                "DELETE FROM outbox WHERE status = 'delivered' AND updated_at < ? "
                "AND (? IS NULL OR target = ?)",
                (cutoff, target, target),
            )
        return cursor.rowcount

    def mark_failed(
        self,
        record_id: str,
        error: str | None = None,
        *,
        owner: str | None = None,
        max_retries: int | None = 10,
    ) -> None:
        now = time.time()
        with self._lock, self._connection as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT * FROM outbox WHERE id = ?",
                (record_id,),
            ).fetchone()
            if row is None:
                return
            self._require_delivery(db, row["target"])
            if row["status"] == "delivered" or row["lease_owner"] != owner:
                logger.warning(
                    "mark_failed(%s) ignored: lease owned by %s, not %s",
                    record_id,
                    row["lease_owner"],
                    owner,
                )
                return
            retry_count = row["retry_count"] + 1
            if max_retries is not None and retry_count >= max_retries:
                # Exhausted: move to dead letters so the queue does not retry forever.
                self._move_to_dead_letters(row, retry_count=retry_count, error=error)
            else:
                # Exponential backoff capped at 5 minutes.
                backoff = 2**retry_count if retry_count < 9 else 300
                next_retry = now + backoff
                db.execute(
                    """
                    UPDATE outbox
                    SET retry_count = ?, next_retry_at = ?, error_log = ?,
                        status = 'retry', lease_owner = NULL, lease_expires_at = NULL,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (retry_count, next_retry, error, now, record_id),
                )

    def requeue_dead_letter(
        self, record_id: str, *, targets: tuple[str, ...] | None = None
    ) -> bool:
        """Restore one intact row under the original identity, respecting capacity."""
        with self._lock, self._connection as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT * FROM outbox_dead_letters WHERE id = ?", (record_id,)
            ).fetchone()
            if row is None or (targets is not None and row["target"] not in targets):
                return False
            if not row["payload_sha256"]:
                raise ValueError("Cannot requeue a dead letter with missing checksum")
            payload = _checked_payload(row)
            if db.execute("SELECT 1 FROM outbox_routes LIMIT 1").fetchone():
                self._require_delivery(db, row["target"])
                _review_record(row, payload)
            self._check_capacity()
            try:
                db.execute(
                    """
                    INSERT INTO outbox (
                        id, target, payload_json, created_at, retry_count, next_retry_at,
                        idempotency_key, entity_type, entity_id, payload_sha256,
                        status, updated_at
                    )
                    SELECT id, target, payload_json, created_at, 0, NULL,
                           idempotency_key, entity_type, entity_id, payload_sha256,
                           'pending', ?
                    FROM outbox_dead_letters WHERE id = ?
                    """,
                    (time.time(), record_id),
                )
            except sqlite3.IntegrityError:
                return False
            db.execute("DELETE FROM outbox_dead_letters WHERE id = ?", (record_id,))
        return True

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    @staticmethod
    def runtime_status(
        db_path: str | Path,
        workspace: Path,
        destinations: dict[str, str],
        *,
        review: bool = False,
        bind_existing: str | None = None,
    ) -> dict[str, Any]:
        """Inspect without creating a database. Adoption requires an unchanged reviewed snapshot."""
        path = Path(db_path).expanduser().absolute()
        if path.is_symlink():
            raise ValueError("Use the original runtime queue")
        if not path.exists() and bind_existing is None:
            return {**OutboxStore.inspect(path), "routing": "empty"}
        mode = "rw" if bind_existing is not None else "ro"
        expected = {k: _route_digest(workspace, v) for k, v in destinations.items()}
        with closing(sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE" if bind_existing is not None else "BEGIN")
            info = path.stat()
            stats = OutboxStore._stats(db)
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            records = {r[0] for r in db.execute(
                "SELECT DISTINCT target FROM outbox UNION SELECT target FROM outbox_dead_letters"
            )}
            saved = dict(db.execute("SELECT target, digest FROM outbox_routes")) if (
                "outbox_routes" in tables
            ) else {}
            if any(
                name in tables and db.execute(f"SELECT 1 FROM {name} LIMIT 1").fetchone()
                for name in ("outbox_delivery", "outbox_checkpoint")
            ):
                stats["routing"] = "dedicated"
            elif records - expected.keys() or any(
                target in expected and expected[target] != value for target, value in saved.items()
            ):
                stats["routing"] = "mismatch"
            elif records - saved.keys():
                stats["routing"] = "unbound"
                if review or bind_existing is not None:
                    try:
                        if saved or _has_unsettled_lease(db):
                            raise ValueError("Queue already in use")
                        digest = hashlib.sha256(fact_json({
                            "device": info.st_dev, "inode": info.st_ino,
                            "routes": {k: expected[k] for k in records},
                        }).encode())
                        for name in ("outbox", "outbox_dead_letters"):
                            digest.update(name.encode())
                            for row in db.execute(f"SELECT * FROM {name} ORDER BY id"):
                                _review_record(row, _checked_payload(row))
                                digest.update(fact_json(dict(row)).encode())
                        stats["review_sha256"] = digest.hexdigest()
                    except (TypeError, ValueError, IndexError):
                        stats["routing"] = "blocked"
            else:
                stats["routing"] = "matched" if saved else "empty"
            if bind_existing is not None:
                if stats.get("review_sha256") != bind_existing:
                    raise ValueError("Runtime outbox review changed or unavailable")
                db.execute(_ROUTE_SCHEMA)
                db.executemany(
                    "INSERT INTO outbox_routes VALUES (?, ?)", [(k, expected[k]) for k in records]
                )
                stats["routing"] = "matched"
                del stats["review_sha256"]
            return stats

    @staticmethod
    def inspect(db_path: str | Path, *, include_quarantine: bool = False) -> dict[str, Any]:
        """Inspect an existing queue without provisioning or migrating it."""
        path = Path(db_path).expanduser().absolute()
        try:
            path.stat()
        except FileNotFoundError:
            return {
                "total": 0,
                "pending": 0,
                "inflight": 0,
                "retry": 0,
                "delivered": 0,
                "failed": 0,
                "dead_letters": 0,
                "oldest_pending_sec": None,
                "oldest_unacknowledged_sec": None,
                "initialized": False,
            }
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
            connection.execute("BEGIN")
            stats = OutboxStore._stats(connection)
            if not include_quarantine:
                return stats
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT id, target, idempotency_key, payload_sha256, retry_count, failed_at "
                "FROM outbox_dead_letters ORDER BY failed_at DESC LIMIT 100"
            )
            return {"outbox": stats, "quarantined": [dict(row) for row in rows]}

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return self._stats(self._connection)

    @staticmethod
    def _stats(connection: sqlite3.Connection) -> dict[str, Any]:
        """All counters reflect one snapshot even while another process delivers."""
        now = time.time()
        row = connection.execute(
            f"""
            WITH records AS (
                SELECT status, created_at, retry_count,
                       status IN ('pending','retry')
                       AND (next_retry_at IS NULL OR next_retry_at <= ?) AS ready
                FROM outbox
            )
            SELECT COUNT(CASE WHEN status IN ({_ACTIVE_PLACEHOLDERS}) THEN 1 END),
                   COUNT(CASE WHEN ready THEN 1 END),
                   COUNT(CASE WHEN status = 'inflight' THEN 1 END),
                   COUNT(CASE WHEN status = 'retry' THEN 1 END),
                   COUNT(CASE WHEN status = 'delivered' THEN 1 END),
                   COUNT(CASE WHEN status != 'delivered' AND retry_count > 0 THEN 1 END),
                   (SELECT COUNT(*) FROM outbox_dead_letters),
                   MIN(CASE WHEN ready THEN created_at END),
                   MIN(CASE WHEN status != 'delivered' THEN created_at END)
            FROM records
            """,
            (now, *_ACTIVE_STATUSES),
        ).fetchone()
        total, pending, inflight, retry, delivered, failed, dead_letters, oldest, unacked = row
        return {
            "total": total,
            "pending": pending,
            "inflight": inflight,
            "retry": retry,
            "delivered": delivered,
            "failed": failed,
            "dead_letters": dead_letters,
            "oldest_unacknowledged_sec": round(max(0, now - unacked), 3)
            if unacked is not None
            else None,
            "oldest_pending_sec": round(now - oldest, 3) if oldest is not None else None,
        }

    def records(self, limit: int | None = None) -> list[OutboxRecord]:
        """Return all records (ignoring backoff and status), newest first."""
        with self._lock:
            sql = "SELECT * FROM outbox ORDER BY created_at DESC"
            params: tuple = ()
            if limit is not None:
                sql += " LIMIT ?"
                params = (limit,)
            rows = self._connection.execute(sql, params).fetchall()
        return [self._row_to_record(row) for row in rows]

    def dead_letters(self, limit: int | None = None) -> list[OutboxRecord]:
        """Return exhausted records moved to the dead-letter table, newest first."""
        with self._lock:
            sql = "SELECT * FROM outbox_dead_letters ORDER BY failed_at DESC"
            params: tuple = ()
            if limit is not None:
                sql += " LIMIT ?"
                params = (limit,)
            rows = self._connection.execute(sql, params).fetchall()
        return [self._row_to_record(row) for row in rows]

    def _row_to_record(
        self, row: sqlite3.Row, payload: dict[str, Any] | None = None
    ) -> OutboxRecord:
        if payload is None:
            try:
                payload = parse_json_object(row["payload_json"])
            except (ValueError, TypeError, RecursionError):
                payload = {}  # Inspection only. Claim always passes a verified payload.
        keys = row.keys()

        def col(name: str, default: Any = None) -> Any:
            return row[name] if name in keys else default

        return OutboxRecord(
            id=row["id"],
            target=row["target"],
            payload=payload,
            created_at=row["created_at"],
            retry_count=row["retry_count"],
            next_retry_at=col("next_retry_at"),
            error_log=col("error_log"),
            idempotency_key=col("idempotency_key"),
            entity_type=col("entity_type"),
            entity_id=col("entity_id"),
            payload_sha256=col("payload_sha256"),
            status=col("status", "pending") or "pending",
            lease_owner=col("lease_owner"),
            lease_expires_at=col("lease_expires_at"),
            updated_at=col("updated_at"),
            remote_revision=col("remote_revision"),
        )

    def close(self) -> None:
        with self._lock:
            if self._conn:
                self._conn.close()
                self._conn = None
                self._delivery = None
                self._routes.clear()


class OutboxWorker:
    """Background worker that drains an :class:`OutboxStore` through a committer.

    The worker claims records under a lease identified by ``owner_id``; if it
    crashes, another worker (or its own restart) re-claims the records once
    the lease expires.  Before each commit the record's ``idempotency_key`` is
    injected into the payload so the remote side can upsert idempotently.
    """

    def __init__(
        self,
        outbox: OutboxStore,
        committer: Any = None,
        *,
        interval_sec: float = 5.0,
        batch_size: int = 100,
        max_retries: int = 10,
        name: str = "outbox-worker",
        owner_id: str | None = None,
        lease_sec: float = 30.0,
        target: str | None = None,
        deliver: Callable[[dict[str, Any]], str] | None = None,
        retry_limit: Callable[[Exception], int | None] | None = None,
        wake_on_recovery: bool = False,
    ):
        self._outbox = outbox
        self._committer = committer
        if (committer is None) == (deliver is None):
            raise ValueError("Configure one outbox committer or delivery callback")
        self._deliver = deliver
        self._interval_sec = interval_sec
        self._batch_size = batch_size
        self._max_retries = max_retries
        self._retry_limit = retry_limit
        if wake_on_recovery and (not target or batch_size != 1 or not retry_limit):
            raise ValueError("Recovery requires a single-target, single-record retry policy")
        self._wake_on_recovery = wake_on_recovery
        self._delayed: set[str] = set()
        self._next_wake = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._name = name
        self._lifecycle_lock = threading.Lock()
        self._drain_lock = threading.Lock()
        self._owner_id = owner_id or f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
        self._lease_sec = lease_sec
        self._target = target

    @property
    def owner_id(self) -> str:
        return self._owner_id

    def routes_to(self, store: OutboxStore, target: str, committer: Any) -> bool:
        return self._outbox is store and self._target == target and self._committer == committer

    def _commit_error(self, exc: Exception) -> str:
        # A legacy mixed queue may also deliver through a SQL driver.
        from pymysql.err import MySQLError

        from rosclaw.storage.factory import storage_error

        return storage_error(exc) if self._target or isinstance(exc, MySQLError) else str(exc)

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, daemon=True, name=self._name)
            self._thread.start()
        logger.info("Started %s (owner=%s)", self._name, self._owner_id)

    def stop(self, timeout: float | None = 5.0) -> None:
        """Keep the writer and stop request attached until its last delivery exits."""
        with self._lifecycle_lock:
            self._stop.set()
            thread = self._thread
        if thread is None or thread is threading.current_thread():
            return
        thread.join(timeout=timeout)
        if thread.is_alive():
            logger.warning("%s did not stop within %ss", self._name, timeout)
            return
        with self._lifecycle_lock:
            if self._thread is thread:
                self._thread = None

    def flush(self, timeout: float | None = None) -> int:
        """Drain all ready records immediately.

        Called before :meth:`stop` during graceful shutdown.  Returns the
        number of records attempted. The timeout bounds contention and
        starting new batches. An in-flight call uses its driver's timeout.
        """
        deadline = time.monotonic() + timeout if timeout is not None else None
        total = 0
        while not self._stop.is_set():
            remaining = -1.0 if deadline is None else max(0.0, deadline - time.monotonic())
            if not self._drain_lock.acquire(timeout=remaining):
                break
            try:
                if self._stop.is_set() or (deadline is not None and time.monotonic() >= deadline):
                    break
                drained = self._drain_once()
            except Exception as exc:  # noqa: BLE001
                logger.error("%s flush cycle failed: %s", self._name, self._commit_error(exc))
                drained = 0
            finally:
                self._drain_lock.release()
            total += drained
            if drained == 0:
                break
        return total

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                with self._drain_lock:
                    if self._stop.is_set():
                        return
                    drained = self._drain_once()
            except Exception as exc:  # noqa: BLE001
                logger.error("%s drain cycle failed: %s", self._name, self._commit_error(exc))
                drained = 0
            # Sleep longer when idle, but still wake quickly for stop.
            sleep_for = 0.2 if self._stop.is_set() else self._interval_sec
            if drained == 0 and not self._stop.is_set():
                self._stop.wait(timeout=sleep_for)

    def _drain_once(self) -> int:
        # A restarted process can reuse a worker name. Fence every batch separately.
        lease = f"{self._owner_id}:{uuid.uuid4().hex}"
        records = self._outbox.claim(
            self._batch_size,
            owner=lease,
            lease_sec=self._lease_sec,
            # A per-error policy decides exhaustion when marking failure.
            # A fixed claim cap would strand long-running outage retries.
            max_retries=None if self._retry_limit else self._max_retries,
            target=self._target,
        )
        try:
            self._outbox.purge_delivered(target=self._target)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to purge delivered outbox rows: %s", exc)
        if not records:
            return 0

        batch_commit = getattr(self._committer, "save_to_seekdb_batch", None)
        if batch_commit is not None and len(records) > 1:
            try:
                batch_commit([self._payload_for_commit(record) for record in records])
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Batch commit failed for %s record(s) to %s: %s; falling back to per-record",
                    len(records),
                    records[0].target,
                    self._commit_error(exc),
                )
                batch_commit = None
            else:
                for record in records:
                    self._outbox.mark_delivered(record.id, owner=lease)
                return len(records)

        for record in records:
            try:
                payload = self._payload_for_commit(record)
                if self._deliver is None:
                    self._committer.save_to_seekdb(payload)
                    revision = None
                else:
                    revision = self._deliver(payload)
                self._outbox.mark_delivered(record.id, owner=lease, remote_revision=revision)
            except Exception as exc:  # noqa: BLE001
                reason = self._commit_error(exc)
                logger.warning(
                    "Failed to commit outbox record %s to %s: %s",
                    record.id,
                    record.target,
                    reason,
                )
                limit = self._retry_limit(exc) if self._retry_limit else self._max_retries
                self._outbox.mark_failed(record.id, reason, owner=lease, max_retries=limit)
                if self._wake_on_recovery:
                    # Track only transient errors seen by this follower. Bound the hint
                    # set independently of the durable queue during long outages.
                    if limit is None and len(self._delayed) < 1024:
                        self._delayed.add(record.id)
                    elif limit is not None:
                        self._delayed.discard(record.id)
            else:
                if self._delayed and time.monotonic() >= self._next_wake:
                    # A successful write is a recovery signal. Throttle flapping links
                    # and leave pending, leased and quarantined records untouched.
                    self._outbox.wake_retries(record.target, self._delayed)
                    self._delayed.clear()
                    self._next_wake = time.monotonic() + 30
        return len(records)

    @staticmethod
    def _payload_for_commit(record: OutboxRecord) -> dict[str, Any]:
        """Return the payload with the idempotency key attached for upsert."""
        payload = dict(record.payload)
        key = record.idempotency_key
        if key and payload.setdefault("idempotency_key", key) != key:
            raise ValueError("Conflicting outbox idempotency key")
        return payload
