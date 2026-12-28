"""Data Plane context (PR-DF-03 / ADR-0009 / ADR-0010).

``DataPlaneContext`` is the single, explicit holder for the Runtime's data
plane.  It replaces the historical pattern of a bare ``seekdb = ...`` local
variable being threaded through Memory / Skill / Knowledge / How / Auto —
a variable whose backend semantics were impossible to determine at the use
site.

The Runtime builds the context exactly once in ``_create_data_plane()`` and
modules receive the parts they need by dependency injection.  Field types
are kept as ``Any`` at the boundary where the concrete classes are optional
imports (native SeekDB, the retrieval facade) so that importing this module
never pulls heavy dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rosclaw.memory.seekdb_client import StructuredStore


@dataclass
class DataPlaneContext:
    """The Runtime's data plane, initialized once (ADR-0009 §2).

    Attributes:
        structured_store: canonical structured source of truth
            (SeekDB SQL production / InMemory tests).
        retrieval_store: optional native index, also used for SQL-backed
            retrieval. A queued writer can attach it after an outage.
        outbox: the transactional outbox for non-safety-realtime writes,
            when enabled.
        memory_projection: Memory -> retrieval-index projection
            (rebuildable; never the source of truth).
        memory_retrieval: the unified MemoryRetrievalFacade serving
            Memory/KNOW/HOW/AUTO queries, when available.
        practice_sink: the Practice event sink (HTTP bridge), when configured.
    """

    structured_store: StructuredStore | None = None
    retrieval_store: Any | None = None
    outbox: Any | None = None
    memory_projection: Any | None = None
    memory_retrieval: Any | None = None
    practice_sink: Any | None = None

    def configure_retrieval(self, *, enabled: bool, outbox_config: Any) -> Any | None:
        """Connect the SQL source and optional index, returning the owned worker."""
        import logging

        from rosclaw.memory.runtime_retrieval import build_retrieval_facade
        from rosclaw.memory.seekdb_client import SeekDBSQLStore
        from rosclaw.storage.outbox import OutboxWorker
        from rosclaw.storage.seekdb_native import SeekDBRetrievalStore
        from rosclaw.storage.versioned_projection import (
            ACTIVE_PROJECTION_TARGET,
            ActiveProjection,
            ActiveProjectionCommitter,
            projection_retry_limit,
        )

        store = self.structured_store
        source = store if isinstance(store, SeekDBSQLStore) else None
        if isinstance(store, SeekDBRetrievalStore):
            self.retrieval_store = store
        elif source is not None and enabled:
            try:
                self.retrieval_store = source.open_retrieval()
            except Exception as exc:
                logging.getLogger(__name__).warning("SeekDB index unavailable (%s)", type(exc).__name__)
        native = self.retrieval_store
        if native is None and source is None:
            return None
        self.memory_retrieval = build_retrieval_facade(native_store=native, source_store=source)
        if outbox_config.enabled and self.outbox is None:
            return None
        if native is None and (not enabled or self.outbox is None):
            return None

        if self.outbox is not None:
            try:
                destination = source if source is not None else native
                self.outbox.bind_route(ACTIVE_PROJECTION_TARGET, destination.projection_destination())
            except ValueError:
                logging.getLogger(__name__).warning(
                    "Memory projection disabled. Check outbox destination and workspace. "
                    "Keep old records intact and use a separate queue for a new destination."
                )
                return None
        self.memory_projection = ActiveProjection(native, outbox=self.outbox, source_store=source)
        if self.outbox is None:
            return None

        def reopen() -> Any:
            # Called only on the queue writer. Queries keep using the SQL source
            # and never open a connection, load an encoder or wait for recovery.
            if source is None:
                raise RuntimeError("Missing projection source")
            index = source.open_retrieval()
            if index is None:
                raise ConnectionError("SeekDB index unavailable")
            self.memory_retrieval.attach_index(source, index)
            self.retrieval_store = index
            return index

        worker = OutboxWorker(
            self.outbox,
            ActiveProjectionCommitter(native, source_store=source, reopen=reopen if native is None else None),
            target=ACTIVE_PROJECTION_TARGET,
            retry_limit=projection_retry_limit,
            name="memory-projection-worker",
            interval_sec=outbox_config.flush_interval_sec,
            batch_size=outbox_config.batch_size,
        )
        worker.start()
        return worker

    def capabilities(self) -> dict[str, Any]:
        """Observability snapshot for storage status/doctor (DF-07/DF-15)."""
        from rosclaw.storage.factory import StoreFactory

        store = self.structured_store
        caps = StoreFactory.capabilities(store) if store is not None else {}
        return {
            "structured_backend": type(store).__name__ if store is not None else None,
            **caps,
            "retrieval_store": type(self.retrieval_store).__name__
            if self.retrieval_store is not None
            else None,
            "outbox_enabled": self.outbox is not None,
            "memory_projection": self.memory_projection is not None,
            "memory_retrieval": self.memory_retrieval is not None,
            "practice_sink": type(self.practice_sink).__name__
            if self.practice_sink is not None
            else None,
        }
