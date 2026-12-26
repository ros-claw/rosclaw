"""MemoryDistillationService (PR-DF-16B / Phase-II §5).

Closes the loop the flywheel was missing: a NORMAL practice session close
now automatically becomes Memory 2.0 items — body / intervention / skill /
failure / episodic — not just critic judgments.

    practice.session.finished        (enriched payload, all files final)
        ↓ put_nowait (never blocks Practice, §5.6)
    single worker (order + idempotency + audit over throughput, §5.7)
        ↓ distill_session_dir (existing extractors, §5.11)
        ↓ quality policy (§5.10: WARN -> quality*0.7; FAIL -> quarantine
           except safety-critical facts kept with evidence_quality=degraded)
    WriteGate -> MemoryRepository -> StructuredStore (-> projection)
        ↓ ledger row (memory_distillation_runs) + lineage edges
        (memory --derived_from--> episode --observed_in--> practice)

The ledger answers "why did this session not become memory" (§5.9).
subscribe() reconciles queued/failed ledger rows from a previous process
(§T7); distillation is idempotent by repository content-hash + ledger key
(practice_id, source_manifest_hash).
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from typing import Any

from rosclaw.core.event_topics import EventTopics
from rosclaw.practice.storage.events import RECORDING_FIELDS, RecordingIdentityError

from .distill import (
    DistillResult,
    build_candidates,
    load_session_events,
    verify_candidates,
    write_candidates,
)
from .repository import complete_rows

logger = logging.getLogger("rosclaw.memory.v2.distillation_service")

LEDGER_TABLE = "memory_distillation_runs"


class MemoryDistillationService:
    """Session-finished -> queued -> distilled -> ledgered -> linked."""

    def __init__(
        self,
        event_bus: Any,
        repository: Any,
        gate: Any,
        lineage: Any | None = None,
        store: Any | None = None,
    ) -> None:
        self._bus = event_bus
        self._repo = repository
        self._gate = gate
        self._lineage = lineage
        self._store = store if store is not None else getattr(repository, "_client", None)
        self._queue: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self._stop = threading.Event()
        self._subscribed = False

    # -- lifecycle ------------------------------------------------------

    def subscribe(self) -> None:
        if self._subscribed:
            return
        self._bus.subscribe(EventTopics.PRACTICE_SESSION_FINISHED, self._on_session_finished)
        self._subscribed = True
        self._stop.clear()
        self._worker = threading.Thread(
            target=self._run, daemon=True, name="memory-distillation-worker"
        )
        self._reconcile_pending()
        self._worker.start()
        logger.info("MemoryDistillationService subscribed (worker started)")

    def unsubscribe(self, *, drain_timeout: float = 10.0) -> None:
        if not self._subscribed:
            return
        self._bus.unsubscribe(EventTopics.PRACTICE_SESSION_FINISHED, self._on_session_finished)
        self._subscribed = False
        self.drain(timeout=drain_timeout)
        self._stop.set()
        if self._worker is not None:
            self._worker.join(timeout=5.0)
            self._worker = None

    def drain(self, timeout: float = 10.0) -> bool:
        """Wait until every queued session has been fully processed.

        ``queue.empty()`` is not enough: the worker dequeues a payload
        *before* distilling it, so an empty queue can still mean a session
        is mid-write (observed as a CI-only flake where drain returned
        before memory_items were stored).
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.05)
        return False

    # -- intake ---------------------------------------------------------

    def _on_session_finished(self, event: Any) -> None:
        payload = getattr(event, "payload", None)
        if not isinstance(payload, dict):
            return
        try:
            self._queue.put_nowait(deepcopy(payload))  # return immediately (§5.6)
        except queue.Full:
            logger.warning(
                "distillation queue full — session %s dropped", payload.get("practice_id")
            )

    def _reconcile_pending(self) -> None:
        """Restart path (T7): queued/failed ledger rows re-enqueue."""
        if self._store is None:
            return
        try:
            for status in ("running", "failed", "queued"):
                for row in complete_rows(self._store, LEDGER_TABLE, {"status": status}):
                    if str(row.get("last_error")).startswith("identity conflict:"):
                        # Robot/task may only be in the original event, not the ledger.
                        # Require a fresh matching notification or catalog reconcile.
                        continue
                    session_dir = row.get("session_dir")
                    if not session_dir:
                        continue
                    logger.info("reconcile: re-enqueue distillation %s", row.get("practice_id"))
                    self._queue.put_nowait(
                        {
                            "practice_id": row.get("practice_id"),
                            "session_id": row.get("session_id"),
                            "episode_id": row.get("episode_id"),
                            "session_dir": session_dir,
                            "manifest_hash": row.get("source_manifest_hash"),
                        }
                    )
        except Exception as exc:  # noqa: BLE001
            logger.info("distillation reconcile unavailable: %s", exc)

    # -- worker -----------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                payload = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._work(payload)
            except Exception as exc:  # noqa: BLE001 — one bad session never kills the worker
                logger.warning("distillation work failed: %s", exc)
            finally:
                self._queue.task_done()

    def _work(self, payload: dict[str, Any]) -> bool:
        practice_id = payload.get("practice_id")
        session_dir = payload.get("session_dir")
        if not practice_id or not session_dir:
            return False
        manifest_hash = payload.get("manifest_hash")
        ledger_id = f"{practice_id}:{manifest_hash or 'nohash'}"
        started = time.time()
        run = {
            "practice_id": practice_id,
            "session_id": payload.get("session_id"),
            "episode_id": payload.get("episode_id"),
            "source_manifest_hash": manifest_hash,
            "session_dir": session_dir,
            "started_at": started,
        }
        try:
            context, events = load_session_events(session_dir)
            if manifest_hash is None:
                run["source_manifest_hash"] = context.manifest_hash
                ledger_id = f"{practice_id}:{context.manifest_hash or 'nohash'}"
            for key in (*RECORDING_FIELDS, "body_id", "manifest_hash"):
                expected = payload.get(key)
                if expected is not None and expected != getattr(context, key):
                    raise RecordingIdentityError(f"{key} does not match recording")
            run.update(session_id=context.session_id, episode_id=context.episode_id)
            run["attempt"] = self._ledger_write(ledger_id, {**run, "status": "running"})
            candidates = build_candidates(context, events)
            verify_candidates(session_dir, context, candidates, payload.get("fact_verify"))
            result = write_candidates(
                practice_id, candidates, gate=self._gate, repository=self._repo
            )
            self._link(context, result)
            self._ledger_write(
                ledger_id,
                {
                    "practice_id": practice_id,
                    "status": "completed",
                    "attempt": run["attempt"],
                    "candidate_count": len(candidates),
                    "stored_count": len(result.stored),
                    "merged_count": len(result.merged),
                    "updated_count": len(result.updated),
                    "ignored_count": result.ignored,
                    "quarantined_count": result.quarantined,
                    "finished_at": time.time(),
                    "last_error": None,
                },
            )
            logger.info(
                "distilled %s: %d candidates -> %d stored / %d merged / %d quarantined",
                practice_id,
                len(candidates),
                len(result.stored),
                len(result.merged),
                result.quarantined,
            )
            self._mark_catalog(session_dir, practice_id, ok=True)
            return True
        except Exception as exc:  # noqa: BLE001 — T8: corrupt session -> ledger error, never crash
            message = str(exc)[:450]
            if isinstance(exc, RecordingIdentityError):
                message = "identity conflict: " + message
            logger.warning("distillation failed for %s: %s", practice_id, message)
            try:
                self._ledger_write(
                    ledger_id,
                    {
                        **run,
                        "status": "failed",
                        "last_error": message,
                        "finished_at": time.time(),
                    },
                )
            except Exception as ledger_error:
                # The local catalog is also the recovery index during a store outage.
                logger.warning("failed to record distillation failure: %s", ledger_error)
            if not isinstance(exc, RecordingIdentityError):
                self._mark_catalog(session_dir, practice_id, ok=False, error=message)
            return False

    @staticmethod
    def _mark_catalog(
        session_dir: str, practice_id: str, *, ok: bool, error: str | None = None
    ) -> None:
        """DF-19 (§20-21): annotate the offline reconcile ledger in the catalog.

        On failure the practice is flagged ``reconcile_required`` so
        ``rosclaw data reconcile`` can find it after the store recovers;
        on success the flag clears only when fact ingest is also done.
        """
        try:
            from rosclaw.practice.storage.catalog import (
                reconcile_catalog_path,
                update_reconcile_fields,
            )

            data_root = Path(session_dir).parent.parent
            catalog_path = reconcile_catalog_path(data_root)
            if ok:
                update_reconcile_fields(
                    catalog_path,
                    practice_id,
                    {
                        "memory_distilled": 1,
                        "last_memory_distill_at": time.time(),
                        "memory_distill_error": None,
                        "reconcile_required": "auto",
                    },
                )
            else:
                update_reconcile_fields(
                    catalog_path,
                    practice_id,
                    {"reconcile_required": 1, "memory_distill_error": error or "failed"},
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("catalog update failed for %s: %s", practice_id, exc)

    # -- lineage (phase-II §6): derived -> source; never guess receipts ----

    def _link(self, context: Any, result: DistillResult) -> None:
        if self._lineage is None:
            return
        episode_id = getattr(context, "episode_id", None)
        practice_id = getattr(context, "practice_id", None)
        for decision in result.decisions:
            if episode_id and (memory_id := decision.get("memory_id")):
                self._lineage.link("memory", memory_id, "derived_from", "episode", episode_id)
        if episode_id and practice_id:
            self._lineage.link("episode", episode_id, "observed_in", "practice", practice_id)

    # -- ledger -------------------------------------------------------------

    def _ledger_write(self, ledger_id: str, fields: dict[str, Any]) -> int:
        """Lock the exact run before merging fields or allocating an attempt."""
        if self._store is None:
            raise RuntimeError("distillation requires a structured store")
        now = time.time()
        transaction = getattr(self._store, "row_transaction", nullcontext)
        with transaction():
            claim = getattr(self._store, "claim_row", None)
            if claim is not None:
                claim(LEDGER_TABLE, {"id": ledger_id, "created_at": now})
            rows = self._store.query(LEDGER_TABLE, {"id": ledger_id}, limit=1)
            if (claim is not None and not rows) or (rows and rows[0]["id"] != ledger_id):
                raise RecordingIdentityError("distillation ledger key collision")
            base = dict(rows[0]) if rows else {}
            attempt = int(base.get("attempt") or 0)
            if fields.get("status") == "failed" and base.get("status") == "completed":
                return attempt
            if base.get("status") in ("running", "queued", "completed"):
                for key in ("practice_id", "session_id", "episode_id", "source_manifest_hash"):
                    if key in fields and base.get(key) not in (None, fields[key]):
                        raise RecordingIdentityError(f"ledger {key} does not match recording")
            if "attempt" in fields:
                if attempt != fields["attempt"]:
                    raise RuntimeError("distillation attempt superseded")
            else:
                attempt += 1
            base.pop("_indices", None)
            base.update(fields)
            base.setdefault("created_at", now)
            base.update(id=ledger_id, attempt=attempt, updated_at=now)
            self._store.insert(LEDGER_TABLE, base)
            return attempt
