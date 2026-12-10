"""SQLite → native SeekDB retrieval projection (PR-SDB-1 §7.5).

Transition architecture::

    MemoryRepository
        → Transaction (local store commit)
        → Local Store  (SQLite = source of truth)
        → Outbox       (durable, at-least-once)
        → SeekDB Projection  (native vector/BM25/hybrid retrieval index)

The projection can be rebuilt from the local store. Each local mutation queues
a notification to reconcile the affected memory ID from the local store.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from rosclaw.storage.outbox import _canonical_sha256

logger = logging.getLogger("rosclaw.storage.seekdb_projection")

PROJECTION_TABLE = "memory_items"
PROJECTION_TARGET = "seekdb_projection"


class MemoryRetrievalProjectionCommitter:
    """Outbox committer for the rebuildable native SeekDB collection.

    Implements the ``save_to_seekdb`` / ``save_to_seekdb_batch`` protocol used
    by :class:`rosclaw.storage.outbox.OutboxWorker`.
    """

    def __init__(self, store: Any, *, source_store: Any | None = None):
        self._store = store
        self._source_store = source_store

    def save_to_seekdb(self, payload: dict[str, Any]) -> None:
        if self._source_store is None:
            record = {key: value for key, value in payload.items() if key != "idempotency_key"}
            self._store.connect()
            if record.get("status") == "deleted":
                self._store.delete(PROJECTION_TABLE, str(record["id"]))
            else:
                self._store.insert(PROJECTION_TABLE, record)
            self._store.refresh_index(PROJECTION_TABLE)
            return
        self.save_to_seekdb_batch([payload])

    def save_to_seekdb_batch(self, payloads: list[dict[str, Any]]) -> None:
        records: dict[str, dict[str, Any]] = {}
        for payload in payloads:
            record = dict(payload)
            record.pop("idempotency_key", None)
            memory_id = record.get("id")
            if not memory_id:
                raise ValueError("memory projection notification has no ID")
            records[str(memory_id)] = record
        self._store.connect()
        if self._source_store is None:
            self._write(records, list(records))
            return

        memory_ids = list(records)
        for _ in range(3):
            canonical = self._source_records(memory_ids)
            self._write(canonical, memory_ids)
            if canonical == self._source_records(memory_ids):
                return
        raise RuntimeError("canonical memory changed repeatedly during retrieval projection")

    def _source_records(self, memory_ids: list[str]) -> dict[str, dict[str, Any]]:
        assert self._source_store is not None
        rows = {}
        for memory_id in memory_ids:
            records = self._source_store.query(PROJECTION_TABLE, filters={"id": memory_id}, limit=1)
            if records:
                rows[memory_id] = records[0]
        return rows

    def _write(self, records: dict[str, dict[str, Any]], memory_ids: list[str]) -> None:
        upserts = {key: row for key, row in records.items() if row.get("status") != "deleted"}
        for memory_id in memory_ids:
            if memory_id not in upserts:
                self._store.delete(PROJECTION_TABLE, memory_id)
        if upserts:
            self._store.insert_many(PROJECTION_TABLE, list(upserts.values()))
        elif memory_ids:
            self._store.refresh_index(PROJECTION_TABLE)


class MemoryRetrievalProjection:
    """Maintains the native SeekDB retrieval projection of memory_items."""

    def __init__(self, store: Any, outbox: Any | None = None, *, source_store: Any | None = None):
        self._store = store
        self._outbox = outbox
        self._committer = (
            MemoryRetrievalProjectionCommitter(store, source_store=source_store)
            if source_store is not None
            else None
        )

    def project(self, item_record: dict[str, Any]) -> None:
        """Project one memory record (post local-commit).

        With an outbox the projection is asynchronous and durable; without one
        it is a direct synchronous upsert (still idempotent).
        """
        memory_id = item_record.get("id")
        if not memory_id:
            logger.warning("projection skipped: record without id")
            return
        if self._outbox is not None:
            payload_digest = _canonical_sha256(item_record)
            self._outbox.enqueue(
                PROJECTION_TARGET,
                item_record,
                idempotency_key=f"memory:{memory_id}:projection:{payload_digest}",
                entity_type="memory",
                entity_id=str(memory_id),
            )
            return
        if self._committer is not None:
            self._committer.save_to_seekdb(item_record)
        else:
            self._store.connect()
            self._store.insert(PROJECTION_TABLE, item_record)

    def project_delete(self, memory_id: str) -> None:
        """Remove a memory from the projection (delete sync)."""
        if self._outbox is not None or self._committer is not None:
            self.project({"id": memory_id, "status": "deleted", "updated_at": time.time()})
        else:
            self._store.connect()
            self._store.delete(PROJECTION_TABLE, memory_id)

    def status(self, repository: Any | None = None) -> dict[str, Any]:
        """Projection observability (PR-DF-07 §18): watermark + lag.

        ``source_count`` is the structured-store memory_items watermark (when
        a repository is given); ``projection_count`` is what the retrieval
        index currently holds; ``lag`` is the difference.  The projection is
        a rebuildable projection — lag is an operations signal, never a data
        loss (rebuild() restores parity from the source of truth).
        """
        result: dict[str, Any] = {
            "projection_backend": type(self._store).__name__,
            "outbox_enabled": self._outbox is not None,
        }
        try:
            self._store.connect()
            result["projection_count"] = self._store.count(PROJECTION_TABLE)
        except Exception as exc:  # noqa: BLE001
            result["projection_count"] = None
            result["error"] = str(exc)
        if repository is not None:
            try:
                result["source_count"] = repository._client.count(PROJECTION_TABLE)
                if result.get("projection_count") is not None:
                    result["lag"] = result["source_count"] - result["projection_count"]
            except Exception as exc:  # noqa: BLE001
                result["source_count"] = None
                result.setdefault("error", str(exc))
        if self._outbox is not None:
            try:
                stats = self._outbox.stats()
                result["outbox_pending"] = stats.get("pending")
                result["outbox_deadletters"] = stats.get("deadletters", stats.get("dead_letters"))
            except Exception:  # noqa: BLE001
                pass
        return result

    def rebuild(self, repository: Any, *, batch_size: int = 200) -> dict[str, Any]:
        """Rebuild the whole projection from the SQLite source of truth."""
        started = time.time()
        items = repository.query(limit=500_000)
        self._store.connect()
        total = 0
        for offset in range(0, len(items), batch_size):
            batch = [item.to_record() for item in items[offset : offset + batch_size]]
            total += self._store.insert_many(PROJECTION_TABLE, batch)
        self._store.refresh_index(PROJECTION_TABLE)
        return {
            "rebuilt": total,
            "elapsed_s": round(time.time() - started, 2),
            "projection": type(self._store).__name__,
        }


# ADR-0010 compatibility aliases (PR-DF-01): pre-rename names.
SeekDBProjection = MemoryRetrievalProjection
SeekDBProjectionCommitter = MemoryRetrievalProjectionCommitter
