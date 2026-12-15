"""Incremental projection of memory mutations into the ACTIVE generation (v4 §3.8).

Flow::

    MemoryRepository commit
    → Outbox (durable, optional) or direct
    → ActiveProjectionCommitter
    → ACTIVE physical collection

The plain ``memory_items`` projection (:mod:`rosclaw.storage.seekdb_projection`)
keeps the logical collection current, but the versioned ACTIVE collection is
what runtime queries actually serve — without this module it silently goes
stale the moment a new memory is written.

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

logger = logging.getLogger("rosclaw.storage.versioned_projection")

WATERMARK_KIND = "projection_watermark"
ACTIVE_PROJECTION_TARGET = "active_projection"
_REGISTRY_TABLE = "projection_registry"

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
        _REGISTRY_TABLE,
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
            _REGISTRY_TABLE,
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
        memory_ids = _memory_ids(payloads)
        invalid_count = sum(not (p.get("id") or p.get("memory_id")) for p in payloads)
        try:
            descriptor = ActiveCollectionResolver(self._store).resolve(self._logical_name)
        except ActiveIndexUnavailableError as exc:
            # Not a dead-letter: nothing to project into yet.  The watermark
            # records the gap so catch-up can repair it after activation.
            _write_watermark(
                self._store,
                self._logical_name,
                last_memory_id=None,
                last_event_time=None,
                projected_delta=0,
                failed_delta=len(payloads),
                note=f"no_active:{exc.reason}",
            )
            return
        client = getattr(self._store, "_client", None)
        if client is None:
            raise RuntimeError("native store is not connected")
        collection = client.get_collection(descriptor.physical_collection)
        source = self._source_store
        if source is None:
            source = self._store._collection(self._logical_name)
        ids = sorted(memory_ids)
        if not ids:
            _write_watermark(
                self._store,
                self._logical_name,
                last_memory_id=None,
                last_event_time=None,
                projected_delta=0,
                failed_delta=invalid_count,
            )
            return

        committed: set[str] = set()
        for _ in range(3):
            canonical = self._source_records(source, ids)
            changed, deferred, note = self._apply(collection, descriptor, ids, canonical)
            committed.update(changed)
            # An earlier attempt can have changed rows before refresh failed.
            # Verify visibility even when this delivery has no rows to rewrite.
            self._store.refresh_index(descriptor.physical_collection)
            if canonical == self._source_records(source, ids):
                break
        else:
            raise RuntimeError("canonical memory changed repeatedly during ACTIVE projection")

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

    def _source_records(self, source: Any, ids: list[str]) -> dict[str, dict[str, Any]]:
        if self._source_store is not None:
            return {
                memory_id: row
                for memory_id in ids
                for row in source.query(self._logical_name, {"id": memory_id}, limit=1)
            }
        result = source.get(ids=ids, include=["metadatas"])
        return {
            memory_id: {**(record or {}), "id": memory_id}
            for memory_id, record in zip(result["ids"], result["metadatas"], strict=True)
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
                document = str(record.get("document") or record.get("title") or memory_id)
                metadata = self._store._metadata(record)
                upserts[memory_id] = (document, metadata)

        deleted = set(current) - upserts.keys()
        if deleted:
            collection.delete(ids=sorted(deleted))
        changed = {
            memory_id: row for memory_id, row in upserts.items() if row != current.get(memory_id)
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

    Mirrors :class:`rosclaw.storage.seekdb_projection.MemoryRetrievalProjection`:
    with an outbox the projection is asynchronous and durable; without one it
    is a direct synchronous commit (still idempotent — upsert keyed by id).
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
            marker = _revision_time(item_record)
            if marker is None:
                marker = _canonical_sha256(item_record)
            self._outbox.enqueue(
                ACTIVE_PROJECTION_TARGET,
                item_record,
                idempotency_key=f"memory:{memory_id}:active_projection:{marker}",
                entity_type="memory",
                entity_id=str(memory_id),
            )
            return
        ActiveProjectionCommitter(
            self._store, self._resolver, logical_name=self._logical_name,
            source_store=self._source_store,
        ).save_to_seekdb(item_record)

    def project_delete(self, memory_id: str) -> None:
        """Remove a memory from the ACTIVE collection (delete sync)."""
        if self._outbox is not None:
            marker = time.time()
            self._outbox.enqueue(
                ACTIVE_PROJECTION_TARGET,
                {"id": memory_id, "status": "deleted", "updated_at": marker},
                idempotency_key=f"memory:{memory_id}:active_projection:{marker}",
                entity_type="memory",
                entity_id=str(memory_id),
            )
            return
        try:
            descriptor = ActiveCollectionResolver(self._store).resolve(self._logical_name)
        except ActiveIndexUnavailableError:
            return  # nothing to delete from
        client = getattr(self._store, "_client", None)
        if client is None:
            return
        client.get_collection(descriptor.physical_collection).delete(ids=[memory_id])
        _write_watermark(
            self._store,
            self._logical_name,
            last_memory_id=memory_id,
            last_event_time=None,
            projected_delta=1,
            failed_delta=0,
            note="delete",
        )


# ---------------------------------------------------------------------------
# Catch-up (rollback freshness, v4 §3.8)
# ---------------------------------------------------------------------------


def _collection_rows(store: Any, collection: str, *, page: int = 1000) -> dict[str, dict[str, Any]]:
    """id → metadata for every row in a physical collection (paginated)."""
    client = getattr(store, "_client", None)
    if client is None:
        raise RuntimeError("native store is not connected")
    coll = client.get_collection(collection)
    rows: dict[str, dict[str, Any]] = {}
    offset = 0
    while True:
        result = coll.get(limit=page, offset=offset, include=["metadatas"])
        ids = list((result or {}).get("ids") or [])
        metadatas = list((result or {}).get("metadatas") or [])
        if not ids:
            return rows
        for record_id, metadata in zip(ids, metadatas, strict=True):
            if str(record_id) in rows:
                raise RuntimeError("Unstable collection pagination, refusing projection sync")
            rows[str(record_id)] = dict(metadata or {})
        offset += len(ids)


def _matches_memory(item: Any, metadata: dict[str, Any]) -> bool:
    """Check search text and filter scope even when a writer preserved the timestamp."""
    try:
        if not math.isclose(float(metadata["updated_at"]), item.updated_at, rel_tol=0, abs_tol=1e-6):
            return False
    except (KeyError, TypeError, ValueError):
        return False
    return all(
        metadata.get(key) == getattr(item, key)
        for key in (
            "tenant_id", "project_id", "site_id", "robot_id", "body_id", "task_id",
            "memory_type", "title", "document", "status", "content_hash",
        )
    )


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
    started = time.time()
    items = repository.query(limit=500_000)  # source of truth: active only
    wanted = {item.memory_id: item for item in items}
    if len(wanted) != len(items) or len(wanted) != repository.count({"status": "active"}):
        raise RuntimeError("Incomplete memory snapshot, refusing destructive projection sync")
    existing = _collection_rows(store, target_collection)

    missing = [item for memory_id, item in wanted.items() if memory_id not in existing]
    stale = [
        item for key, item in wanted.items()
        if key in existing and not _matches_memory(item, existing[key])
    ]
    extra = [memory_id for memory_id in existing if memory_id not in wanted]

    client = getattr(store, "_client", None)
    if client is None:
        raise RuntimeError("native store is not connected")
    coll = client.get_collection(target_collection)

    to_upsert = missing + stale
    for start in range(0, len(to_upsert), batch_size):
        batch = to_upsert[start : start + batch_size]
        records = [item.to_record() for item in batch]
        documents = [str(r.get("document") or r.get("title") or r["id"]) for r in records]
        embeddings = provider.encode_documents(documents)
        coll.upsert(
            ids=[str(r["id"]) for r in records],
            documents=documents,
            embeddings=embeddings,
            metadatas=[store._metadata(r) for r in records],
        )
    for start in range(0, len(extra), batch_size):
        coll.delete(ids=extra[start : start + batch_size])
    refresh = getattr(store, "refresh_index", None)
    if callable(refresh):
        refresh(target_collection)

    final_count = store.count(target_collection)
    dimension = store.embedding_info(target_collection).get("dimension")
    expected_dimension = provider.profile.dimension
    indexed = _collection_rows(store, target_collection)
    verified = (
        final_count == len(wanted) and dimension == expected_dimension
        and indexed.keys() == wanted.keys()
        and all(_matches_memory(item, indexed[key]) for key, item in wanted.items())
    )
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
    last_id = to_upsert[-1].memory_id if to_upsert else None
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


def descriptor_for_row(row: dict[str, Any], logical_name: str) -> ActiveIndexDescriptor:
    """Build an index descriptor from a registry build row (e.g. the OLD
    rollback target, whose profile may differ from the current ACTIVE)."""
    return ActiveIndexDescriptor(
        logical_name=logical_name,
        physical_collection=str(row["physical_collection"]),
        embedding_profile_id=str(row["embedding_profile_id"]),
        model_id=str(row["model_id"]),
        model_revision=str(row["model_revision"]),
        dimension=int(row["dimension"]),
        analyzer=str(row["analyzer"]),
        normalize=bool(row.get("normalize", True)),
        distance=str(row.get("distance") or "cosine"),
        activated_at=float(row.get("activated_at") or 0.0),
    )
