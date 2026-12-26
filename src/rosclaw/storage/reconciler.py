"""DataReconciler (PR-DF-19 / phase-II §17-§26).

Phase I proved the Runtime survives store outages.  DF-19 proves the
other half: **when the store comes back, the data comes back.**

Recovery sources (§18-§20), per fault class:

* Structured Store down → Practice raw artifacts (events.jsonl /
  episode.json / manifest) are the original truth; the catalog's §21
  reconcile ledger (fact_ingested / memory_distilled /
  reconcile_required) records what still owes the store.
* Retrieval Store down → the structured SoT is fine; a projection
  rebuild/catch-up restores parity (lag is an ops signal, never loss).
* Evolution spool → LocalStore cache entries missing-or-newer are
  upserted into the structured store and marked synced (never deleted —
  the cache stays a cache).

Every step is idempotent (§24): fact ingest dedups by entity ids,
distillation dedups by content hash at the write gate, lineage links
dedup on the 5-field key, projection upserts by memory id.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from rosclaw.practice.storage.catalog import (
    PracticeCatalog,
    reconcile_catalog_path,
    update_reconcile_fields,
)
from rosclaw.practice.storage.events import manifest_digest as _manifest_hash

logger = logging.getLogger("rosclaw.storage.reconciler")

LEDGER_TABLE = "memory_distillation_runs"
_EVOLUTION_TABLE = "evolution_records"
_SPOOL_SYNC_NAMESPACE = "_reconcile"


class DataReconciler:
    """Catch-up engine for the four fault classes (§18)."""

    def __init__(
        self,
        *,
        structured_store: Any,
        data_root: str | Path,
        retrieval_store: Any | None = None,
        evolution_cache: Any | None = None,
        lineage: Any | None = None,
    ) -> None:
        self._store = structured_store
        self._data_root = Path(data_root)
        self._retrieval_store = retrieval_store
        self._evolution_cache = evolution_cache
        self._lineage = lineage

    # ------------------------------------------------------------------
    # Recording index (read-only, no batch writers)
    # ------------------------------------------------------------------

    def _catalog_rows(self, practice_id: str | None = None) -> list[dict[str, Any]]:
        path = reconcile_catalog_path(self._data_root)
        if not path.is_file():
            return []
        with PracticeCatalog(path, read_only=True) as catalog:
            if practice_id is None:
                return catalog.pending_practices()
            row = catalog.get_practice(practice_id)
            return [row] if row else []

    def pending_practices(self) -> list[dict[str, Any]]:
        return self._catalog_rows()

    def reconcile_practice(self, practice_id: str, *, dry_run: bool = False) -> dict[str, Any]:
        rows = self._catalog_rows(practice_id)
        if not rows:
            return {"practice_id": practice_id, "processed": False, "error": "not in catalog"}
        row = rows[0]
        session_dir = self._data_root / "sessions" / practice_id
        result: dict[str, Any] = {
            "practice_id": practice_id,
            "processed": False,
            "dry_run": dry_run,
            "fact_ingested_before": bool(row.get("fact_ingested") or row.get("seekdb_committed")),
            "memory_distilled_before": bool(row.get("memory_distilled")),
            "steps": {},
        }
        catalog_path = reconcile_catalog_path(self._data_root)

        # -- fact ingest (idempotent by entity ids) ----------------------
        verified = result["fact_ingested_before"]
        if verified and not dry_run:
            from rosclaw.practice.seekdb_ingestor import verify_practice_facts

            # A local checkpoint cannot prove that the current database still
            # contains this recording (for example, after a restore).
            try:
                verify_practice_facts(self._store, self._data_root, practice_id)
            except Exception:
                verified = False
        if verified:
            result["steps"]["fact_ingest"] = "already_done"
        elif dry_run:
            result["steps"]["fact_ingest"] = "would_run"
        else:
            try:
                from rosclaw.practice.seekdb_ingestor import PracticeFactIngestor

                with PracticeFactIngestor(self._data_root, seekdb_client=self._store) as ing:
                    report = ing.ingest_practice(practice_id)
                result["steps"]["fact_ingest"] = {
                    "success": report.success,
                    "committed": report.committed,
                    "replayed": report.replayed,
                    "tables": report.table_counts,
                    "errors": report.errors,
                }
            except Exception as exc:  # noqa: BLE001
                result["steps"]["fact_ingest"] = {"success": False, "error": type(exc).__name__}
                update_reconcile_fields(
                    catalog_path,
                    practice_id,
                    {"reconcile_required": 1, "fact_ingest_error": type(exc).__name__},
                )

        # -- memory distill (idempotent by content hash at the gate) -----
        fact = result["steps"]["fact_ingest"]
        if isinstance(fact, dict) and not fact["success"]:
            result["steps"]["memory_distill"] = "deferred_fact_ingest"
        elif not session_dir.exists():
            result["steps"]["memory_distill"] = "skipped_no_session_dir"
        elif dry_run:
            result["steps"]["memory_distill"] = (
                "already_done" if result["memory_distilled_before"] else "would_run"
            )
        else:
            try:
                result["steps"]["memory_distill"] = self._distill_session(
                    practice_id, session_dir, row
                )
            except Exception as exc:  # noqa: BLE001
                result["steps"]["memory_distill"] = {"status": "failed", "error": str(exc)}
            step = result["steps"]["memory_distill"]
            if isinstance(step, dict) and step["status"] != "completed":
                update_reconcile_fields(
                    catalog_path,
                    practice_id,
                    {
                        "reconcile_required": 1,
                        "memory_distill_error": step.get("error") or "failed",
                    },
                )

        result["processed"] = True
        if not dry_run:
            after = self._catalog_rows(practice_id)
            result["reconcile_required_after"] = bool(
                not after
                or (
                    isinstance(result["steps"]["memory_distill"], dict)
                    and result["steps"]["memory_distill"]["status"] != "completed"
                )
                or (isinstance(fact, dict) and not fact["success"])
                or after[0].get("reconcile_required")
                or not after[0].get("memory_distilled")
                or not (after[0].get("fact_ingested") or after[0].get("seekdb_committed"))
            )
        return result

    def _distill_session(
        self, practice_id: str, session_dir: Path, catalog_row: dict[str, Any]
    ) -> dict[str, Any] | str:
        """A completed local checkpoint alone cannot attest to a restored database."""
        from rosclaw.memory.distillation_service import MemoryDistillationService
        from rosclaw.memory.gate import MemoryWriteGate
        from rosclaw.memory.repository import MemoryRepository

        digest = _manifest_hash(session_dir)
        expected = {
            "practice_id": practice_id,
            "episode_id": catalog_row.get("episode_id"),
            "session_id": catalog_row.get("session_id"),
            "source_manifest_hash": digest,
        }

        def current_run() -> dict[str, Any]:
            key = f"{practice_id}:{digest or 'nohash'}"
            rows = self._store.query(LEDGER_TABLE, {"id": key}, limit=1)
            if not rows:
                return {}
            run = rows[0]
            if run["id"] != key or any(run.get(k) != v for k, v in expected.items()):
                raise ValueError("distillation ledger identity conflict")
            return run

        if catalog_row.get("memory_distilled") and current_run().get("status") == "completed":
            return "already_done"
        repository = MemoryRepository(self._store)
        service = MemoryDistillationService(
            None, repository, MemoryWriteGate(repository), lineage=self._lineage
        )
        success = service._work(
            {
                "practice_id": practice_id,
                "session_id": catalog_row.get("session_id"),
                "robot_id": catalog_row.get("robot_id"),
                "task_id": catalog_row.get("task_id") or catalog_row.get("task_name"),
                "skill_id": catalog_row.get("skill_id"),
                "episode_id": catalog_row.get("episode_id"),
                "session_dir": str(session_dir),
                "manifest_hash": digest,
            }
        )
        run = current_run()
        if not success or run.get("status") != "completed":
            return {"status": "failed", "error": run.get("last_error") or "run not confirmed"}
        return {
            "status": "completed",
            "stored": run.get("stored_count"),
            "merged": run.get("merged_count"),
            "error": None,
        }

    # ------------------------------------------------------------------
    # §22: reconcile_memory — every practice that owes distillation/ingest
    # ------------------------------------------------------------------

    def reconcile_memory(self, *, dry_run: bool = False, limit: int = 1000) -> dict[str, Any]:
        pending = self.pending_practices()[:limit]
        results = [self.reconcile_practice(row["practice_id"], dry_run=dry_run) for row in pending]
        processed = sum(1 for r in results if r.get("processed"))
        still_required = sum(1 for r in results if r.get("reconcile_required_after"))
        return {
            "pending_before": len(pending),
            "processed": processed,
            "still_required": still_required,
            "dry_run": dry_run,
            "practices": results,
        }

    # ------------------------------------------------------------------
    # §22 / fault class B: reconcile_projection — retrieval catch-up
    # ------------------------------------------------------------------

    def reconcile_projection(self, *, dry_run: bool = False) -> dict[str, Any]:
        if self._retrieval_store is None:
            return {"skipped": "no retrieval store"}
        from rosclaw.embedding.registry import get_provider
        from rosclaw.memory.repository import MemoryRepository
        from rosclaw.storage.versioned_collections import VersionedCollectionManager
        from rosclaw.storage.versioned_projection import catch_up_collection

        repository = MemoryRepository(self._store)
        logical = "memory_items"
        native = self._retrieval_store
        active = VersionedCollectionManager(native).active(logical)
        if not active:
            raise RuntimeError("Missing ACTIVE memory index. Run rosclaw memory index rebuild")
        physical = active["physical_collection"]
        total = repository.count({"status": "active"})
        lag = total - native.count(physical)
        summary = {"lag_before": lag, "source_count": total, "dry_run": dry_run}
        if dry_run:
            return {**summary, "action": "would_sync", "target_collection": physical}
        # Equal counts can still hide updates and deletions.
        report = catch_up_collection(
            native, repository, logical, physical, get_provider(active["embedding_profile_id"])
        )
        return {**summary, **report, "action": "sync", "lag_after": total - report["final_count"]}

    # ------------------------------------------------------------------
    # §22/§25: reconcile_evolution_spool — LocalStore cache -> structured
    # ------------------------------------------------------------------

    def reconcile_evolution_spool(self, *, dry_run: bool = False) -> dict[str, Any]:
        cache = self._evolution_cache
        if cache is None:
            return {"skipped": "no evolution cache"}
        base = Path(cache.base)
        stats: dict[str, Any] = {
            "namespaces": {},
            "upserted": 0,
            "skipped_current": 0,
            "errors": 0,
            "dry_run": dry_run,
        }
        namespaces = sorted(p.name for p in base.iterdir() if p.is_dir()) if base.exists() else []
        for namespace in namespaces:
            if namespace == _SPOOL_SYNC_NAMESPACE:
                continue
            ns_stats = {"upserted": 0, "current": 0, "errors": 0}
            for key in cache.list_keys(namespace):
                try:
                    outcome = self._reconcile_spool_entry(namespace, key, dry_run=dry_run)
                    ns_stats["upserted" if outcome == "upserted" else outcome] += 1
                    if outcome == "upserted":
                        stats["upserted"] += 1
                    elif outcome == "current":
                        stats["skipped_current"] += 1
                    else:
                        stats["errors"] += 1
                except Exception as exc:  # noqa: BLE001
                    logger.info("spool reconcile failed for %s/%s: %s", namespace, key, exc)
                    ns_stats["errors"] += 1
                    stats["errors"] += 1
            stats["namespaces"][namespace] = ns_stats
        return stats

    def _reconcile_spool_entry(self, namespace: str, key: str, *, dry_run: bool) -> str:
        """Upsert one cache entry when missing/newer in the store; mark synced."""
        cache = self._evolution_cache
        data = cache.load(namespace, key)
        if data is None:
            return "current"
        cache_mtime = (Path(cache.base) / namespace / f"{key}.json").stat().st_mtime
        row_id = f"{namespace}:{key}"
        store_updated_at = 0.0
        try:
            rows = self._store.query(_EVOLUTION_TABLE, {"id": row_id}, limit=1)
            if rows:
                store_updated_at = float(rows[0].get("updated_at") or 0.0)
        except Exception as exc:  # noqa: BLE001
            logger.info("spool compare failed for %s: %s", row_id, exc)
            return "errors"
        synced = cache.load(_SPOOL_SYNC_NAMESPACE, row_id) or {}
        already_synced = (
            float(synced.get("synced_at") or 0.0) >= cache_mtime and store_updated_at > 0
        )
        if already_synced or store_updated_at >= cache_mtime:
            return "current"
        if dry_run:
            return "upserted"
        # Upsert missing/newer (§25), verify, mark synced — never delete.
        self._store.insert(
            _EVOLUTION_TABLE,
            {
                "id": row_id,
                "namespace": namespace,
                "key": key,
                "data": json.dumps(data, default=str),
                "updated_at": time.time(),
            },
        )
        rows = self._store.query(_EVOLUTION_TABLE, {"id": row_id}, limit=1)
        if not rows:
            return "errors"
        cache.save(
            _SPOOL_SYNC_NAMESPACE, row_id, {"synced_at": time.time(), "namespace": namespace}
        )
        return "upserted"

    # ------------------------------------------------------------------
    # one-shot: everything
    # ------------------------------------------------------------------

    def reconcile_all(
        self, *, practice_id: str | None = None, dry_run: bool = False
    ) -> dict[str, Any]:
        if practice_id:
            memory = self.reconcile_practice(practice_id, dry_run=dry_run)
        else:
            memory = self.reconcile_memory(dry_run=dry_run)
        projection = self.reconcile_projection(dry_run=dry_run)
        spool = self.reconcile_evolution_spool(dry_run=dry_run)
        return {
            "dry_run": dry_run,
            "memory": memory,
            "projection": projection,
            "evolution_spool": spool,
        }
