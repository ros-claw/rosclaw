"""Incremental projection of memory mutations into the ACTIVE generation (v4 §3.8).

Flow::

    MemoryRepository commit
    → Outbox (durable, optional) or direct
    → ActiveProjectionCommitter
    → ACTIVE physical collection

Queued records are notifications about a memory ID. Delivery reads the current
canonical record, so an older notification can never replay stale content.

Semantics:

* status ``active`` → embed with the ACTIVE profile's provider and upsert.
* status ``superseded`` / ``expired`` / ``quarantined`` / delete → remove
  from the ACTIVE collection (supersede and delete must sync, v4 §3.8).
* no ACTIVE pointer / provider unavailable → the mutation is NOT silently
  dropped: the watermark records the failure and :func:`catch_up_collection`
  repairs the lag before the next activation/rollback.

Rollback freshness (v4 §3.8): an OLD collection is never assumed current.
``VersionedCollectionManager.rollback(..., catch_up=...)`` runs the catch-up
before the pointer switch and aborts if it cannot verify.
"""

from __future__ import annotations

import hashlib
import logging
import math
import threading
import time
from typing import Any

from rosclaw.memory.runtime_retrieval.active_resolver import (
    ActiveCollectionResolver,
    ActiveIndexDescriptor,
    ActiveIndexUnavailableError,
)
from rosclaw.memory.runtime_retrieval.provider_resolver import (
    EmbeddingProviderResolver,
    ProviderUnavailableError,
)
from rosclaw.storage.outbox import _canonical_sha256
from rosclaw.storage.seekdb_native import REGISTRY_TABLE
from rosclaw.storage.versioned_collections import (
    VersionedCollectionManager,
    index_document,
)

logger = logging.getLogger("rosclaw.storage.versioned_projection")

WATERMARK_KIND = "projection_watermark"
ACTIVE_PROJECTION_TARGET = "active_projection"

# One process-level resolver for all default projections: without it every
# memory write rebuilt the provider (full model load per write — verified
# by review).  Construction is lock-guarded against concurrent first-use.
_SHARED_RESOLVER: EmbeddingProviderResolver | None = None
_SHARED_RESOLVER_LOCK = threading.Lock()
_WATERMARK_LOCK = threading.Lock()


def shared_projection_resolver() -> EmbeddingProviderResolver:
    global _SHARED_RESOLVER
    if _SHARED_RESOLVER is None:
        with _SHARED_RESOLVER_LOCK:
            if _SHARED_RESOLVER is None:
                _SHARED_RESOLVER = EmbeddingProviderResolver()
    return _SHARED_RESOLVER


def _watermark_id(logical_name: str) -> str:
    digest = hashlib.sha256(logical_name.encode()).hexdigest()[:24]
    return f"projection_watermark_{digest}"


def read_watermark(store: Any, logical_name: str) -> dict[str, Any] | None:
    """Last projection watermark for the logical collection, if any."""
    rows = store.query(
        REGISTRY_TABLE,
        filters={"id": _watermark_id(logical_name)},
        limit=1,
    )
    return rows[0] if rows else None


def _revision_time(record: dict[str, Any]) -> float | None:
    for key in ("updated_at", "event_time"):
        try:
            value = float(record[key])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(value):
            return value
    return None


def _write_watermark(
    store: Any,
    logical_name: str,
    *,
    last_memory_id: str | None,
    last_event_time: float | None,
    projected_delta: int,
    failed_delta: int,
    note: str | None = None,
) -> None:
    with _WATERMARK_LOCK:
        previous = read_watermark(store, logical_name) or {}
        previous_time = previous.get("last_memory_event_time")
        previous_id = previous.get("last_memory_id")
        if previous_time is not None and (
            last_event_time is None
            or (last_event_time, last_memory_id or "") <= (float(previous_time), previous_id or "")
        ):
            last_event_time, last_memory_id = float(previous_time), previous_id
        if (
            previous
            and not projected_delta
            and not failed_delta
            and note == previous.get("note")
            and last_event_time == previous_time
            and last_memory_id == previous_id
        ):
            return
        store.insert(
            REGISTRY_TABLE,
            {
                "id": _watermark_id(logical_name),
                "row_kind": WATERMARK_KIND,
                "logical_name": logical_name,
                "last_memory_id": last_memory_id or previous_id,
                "last_memory_event_time": last_event_time,
                "projected_count": int(previous.get("projected_count") or 0) + projected_delta,
                "failed_count": int(previous.get("failed_count") or 0) + failed_delta,
                "note": note,
                "updated_at": time.time(),
            },
        )


def _memory_ids(payloads: list[dict[str, Any]]) -> set[str]:
    return {
        str(memory_id)
        for payload in payloads
        if (memory_id := payload.get("id") or payload.get("memory_id"))
    }


def _same_index_row(expected: tuple[str, dict], actual: tuple[str, dict] | None) -> bool:
    """SeekDB JSON can round a SQL timestamp to an adjacent IEEE-754 value."""
    if not actual or expected[0] != actual[0] or expected[1].keys() != actual[1].keys():
        return False
    for key, value in expected[1].items():
        other = actual[1][key]
        if value == other:
            continue
        if (
            key not in {"event_time", "created_at", "updated_at", "expires_at"}
            or not isinstance(value, float) or not isinstance(other, float)
            or not math.isfinite(value) or not math.isfinite(other)
            or math.nextafter(value, other) != other
        ):
            return False
    return True


class ActiveProjectionCommitter:
    """Outbox committer that mirrors memory mutations into the ACTIVE collection.

    Implements the ``save_to_seekdb`` / ``save_to_seekdb_batch`` protocol used
    by :class:`rosclaw.storage.outbox.OutboxWorker`.
    """

    def __init__(
        self,
        store: Any,
        provider_resolver: EmbeddingProviderResolver | None = None,
        *,
        logical_name: str = "memory_items",
        source_store: Any | None = None,
    ) -> None:
        self._source_store = source_store
        self._store = store
        self._resolver = provider_resolver or shared_projection_resolver()
        self._logical_name = logical_name

    def save_to_seekdb(self, payload: dict[str, Any]) -> None:
        self.save_to_seekdb_batch([payload])

    def save_to_seekdb_batch(self, payloads: list[dict[str, Any]]) -> None:
        self.reconcile(payloads)

    def reconcile(self, payloads: list[dict[str, Any]]) -> set[str]:
        """Apply ID notifications and return IDs confirmed absent from the active index."""
        memory_ids = _memory_ids(payloads)
        invalid_count = sum(not (p.get("id") or p.get("memory_id")) for p in payloads)
        ids = sorted(memory_ids)
        resolver = ActiveCollectionResolver(self._store)
        source = self._source_store if self._source_store is not None else self._store
        committed: set[str] = set()
        for _ in range(3):
            try:
                descriptor = resolver.resolve(self._logical_name)
            except ActiveIndexUnavailableError as exc:
                _write_watermark(
                    self._store, self._logical_name, last_memory_id=None, last_event_time=None,
                    projected_delta=0, failed_delta=len(payloads), note=f"no_active:{exc.reason}",
                )
                return set()
            if not ids:
                _write_watermark(
                    self._store, self._logical_name, last_memory_id=None, last_event_time=None,
                    projected_delta=0, failed_delta=invalid_count,
                )
                return set()
            collection = self._store._client.get_collection(descriptor.physical_collection)
            canonical = self._source_records(source, ids)
            changed, deferred, note = self._apply(collection, descriptor, ids, canonical)
            committed.update(changed)
            self._store.refresh_index(descriptor.physical_collection)
            if canonical != self._source_records(source, ids):
                continue
            absent = memory_ids - canonical.keys()
            if absent and collection.get(ids=sorted(absent), include=[])["ids"]:
                continue
            if descriptor == resolver.resolve(self._logical_name):
                break
        else:
            raise RuntimeError("Unstable source or ACTIVE generation during projection")

        cursor = max(
            (
                (revision, memory_id)
                for memory_id, record in canonical.items()
                if memory_id not in deferred and (revision := _revision_time(record)) is not None
            ),
            default=(None, None),
        )
        _write_watermark(
            self._store,
            self._logical_name,
            last_memory_id=cursor[1],
            last_event_time=cursor[0],
            projected_delta=len(committed),
            failed_delta=invalid_count + len(deferred),
            note=note,
        )
        return absent

    def _source_records(self, source: Any, ids: list[str]) -> dict[str, dict[str, Any]]:
        if self._logical_name == "memory_items":
            from rosclaw.memory.repository import MemoryRepository

            return MemoryRepository(source).records_by_id(ids)
        return {
            key: row for key in ids
            for row in source.query(self._logical_name, {"id": key}, limit=1)
        }

    def _apply(
        self,
        collection: Any,
        descriptor: ActiveIndexDescriptor,
        ids: list[str],
        canonical: dict[str, dict[str, Any]],
    ) -> tuple[set[str], set[str], str | None]:
        result = collection.get(ids=ids, include=["documents", "metadatas"])
        current = dict(
            zip(
                result["ids"],
                zip(result["documents"], result["metadatas"], strict=True),
                strict=True,
            )
        )
        upserts = {}
        for memory_id, record in canonical.items():
            if str(record.get("status") or "active") == "active":
                document = index_document(record)
                metadata = self._store._metadata(record)
                upserts[memory_id] = (document, metadata)

        deleted = set(current) - upserts.keys()
        if deleted:
            collection.delete(ids=sorted(deleted))
        changed = {
            memory_id: row for memory_id, row in upserts.items() if not _same_index_row(row, current.get(memory_id))
        }
        deferred: set[str] = set()
        note = None
        if changed:
            try:
                provider = self._resolver.resolve(descriptor)
            except ProviderUnavailableError as exc:
                note = f"provider_unavailable:{exc.reason}"
                deferred = set(changed)
            else:
                documents, metadatas = zip(*changed.values(), strict=True)
                collection.upsert(
                    ids=list(changed),
                    documents=list(documents),
                    embeddings=provider.encode_documents(list(documents)),
                    metadatas=list(metadatas),
                )
        return deleted | (changed.keys() - deferred), deferred, note


class ActiveProjection:
    """Repository projection hook targeting the ACTIVE physical collection.

    An optional outbox delivers ID notifications asynchronously. Direct writes
    and retries share the same idempotent committer.
    """

    def __init__(
        self,
        store: Any,
        provider_resolver: EmbeddingProviderResolver | None = None,
        outbox: Any | None = None,
        *,
        logical_name: str = "memory_items",
        source_store: Any | None = None,
    ) -> None:
        self._source_store = source_store
        self._store = store
        self._resolver = provider_resolver
        self._outbox = outbox
        self._logical_name = logical_name

    def project(self, item_record: dict[str, Any]) -> None:
        memory_id = item_record.get("id") or item_record.get("memory_id")
        if not memory_id:
            logger.warning("active projection skipped: record without id")
            return
        if self._outbox is not None:
            # The marker distinguishes mutations of the SAME memory: an
            # outbox dedup must only collapse redeliveries of one mutation,
            # never drop a later supersede (review finding).
            marker = _canonical_sha256(item_record)
            self._outbox.enqueue(
                ACTIVE_PROJECTION_TARGET,
                {"id": memory_id} if self._source_store is not None else item_record,
                idempotency_key=f"memory:{memory_id}:active_projection:{marker}",
                entity_type="memory",
                entity_id=str(memory_id),
            )
            return
        ActiveProjectionCommitter(
            self._store, self._resolver, logical_name=self._logical_name,
            source_store=self._source_store,
        ).save_to_seekdb(item_record)

    def project_delete(self, memory_id: str) -> bool:
        """Reconcile a committed deletion. A queued notification is not confirmation."""
        payload = {"id": memory_id, "status": "deleted", "updated_at": time.time()}
        if self._outbox is not None:
            self.project(payload)
            return False
        committer = ActiveProjectionCommitter(
            self._store, self._resolver, logical_name=self._logical_name,
            source_store=self._source_store,
        )
        return memory_id in committer.reconcile([payload])


# ---------------------------------------------------------------------------
# Catch-up (rollback freshness, v4 §3.8)
# ---------------------------------------------------------------------------


def _collection_rows(coll: Any, *, page: int = 1000) -> dict[str, tuple[str, dict]]:
    """Read the actual full-text column alongside metadata, including scope and evidence."""
    rows: dict[str, tuple[str, dict]] = {}
    while True:
        result = coll.get(limit=page, offset=len(rows), include=["documents", "metadatas"])
        if not result["ids"]:
            return rows
        for key, text, metadata in zip(
            result["ids"], result["documents"], result["metadatas"], strict=True
        ):
            if key in rows:
                raise RuntimeError("Unstable collection pagination, refusing projection sync")
            rows[key] = (text, metadata)


def catch_up_collection(
    store: Any,
    repository: Any,
    logical_name: str,
    target_collection: str,
    provider: Any,
    *,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Bring one physical collection up to the source-of-truth active set.

    Upserts missing and stale memories (revision, text or scope mismatch)
    with fresh embeddings, removes rows whose memory is no longer active,
    then verifies count + dimension.  Returns a report; raises on verify
    failure so a pointer switch cannot proceed on a stale collection.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    started = time.time()
    manager = VersionedCollectionManager(store)
    target = manager._row_by_collection(logical_name, target_collection)
    client = getattr(store, "_client", None)
    if client is None or not client.has_collection(target_collection):
        raise RuntimeError("Missing physical collection for projection sync")
    expected_dimension = provider.profile.dimension
    if (
        not target or not provider.profile.matches_index(target)
        or store.embedding_info(target_collection).get("dimension") != expected_dimension
    ):
        raise RuntimeError("Incompatible embedding profile, refusing projection sync")
    pointer = manager._pointer(logical_name)
    wanted = repository.active_records(limit=500_000)
    coll = client.get_collection(target_collection)
    existing = _collection_rows(coll)

    def matches(key: str, indexed: dict) -> bool:
        record = wanted[key]
        return _same_index_row((index_document(record), store._metadata(record)), indexed[key])

    missing = [key for key in wanted if key not in existing]
    stale = [key for key in wanted if key in existing and not matches(key, existing)]
    extra = [key for key in existing if key not in wanted]
    del existing

    to_upsert = missing + stale
    for start in range(0, len(to_upsert), batch_size):
        ids = to_upsert[start : start + batch_size]
        documents = [index_document(wanted[key]) for key in ids]
        embeddings = provider.encode_documents(documents)
        if repository.records_by_id(ids) != {key: wanted[key] for key in ids}:
            raise RuntimeError("Memory source changed during embedding")
        coll.upsert(
            ids=ids, documents=documents, embeddings=embeddings,
            metadatas=[store._metadata(wanted[key]) for key in ids],
        )
    for start in range(0, len(extra), batch_size):
        ids = extra[start : start + batch_size]
        if any(row.get("status") == "active" for row in repository.records_by_id(ids).values()):
            raise RuntimeError("Memory source changed before projection delete")
        coll.delete(ids=ids)
    store.refresh_index(target_collection)

    final_count = store.count(target_collection)
    dimension = store.embedding_info(target_collection).get("dimension")
    indexed = _collection_rows(coll)
    verified = (
        final_count == len(wanted) and dimension == expected_dimension
        and indexed.keys() == wanted.keys()
        and all(matches(key, indexed) for key in wanted)
    )
    del indexed
    if repository.active_records(limit=500_000) != wanted:
        raise RuntimeError("Memory source changed during projection sync")
    if manager._pointer(logical_name) != pointer:
        raise RuntimeError("ACTIVE pointer changed during projection sync")
    report = {
        "target_collection": target_collection,
        "source_active": len(wanted),
        "upserted_missing": len(missing),
        "upserted_stale": len(stale),
        "deleted_extra": len(extra),
        "final_count": final_count,
        "dimension": dimension,
        "expected_dimension": expected_dimension,
        "verified": verified,
        "elapsed_s": round(time.time() - started, 2),
    }
    if not verified:
        raise RuntimeError(f"catch-up verification failed: {report}")
    last_id = to_upsert[-1] if to_upsert else None
    _write_watermark(
        store,
        logical_name,
        last_memory_id=last_id,
        last_event_time=None,
        projected_delta=len(to_upsert),
        failed_delta=0,
        note=f"catch_up:{target_collection}",
    )
    return report
