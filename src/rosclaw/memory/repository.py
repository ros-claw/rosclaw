"""Memory 2.0 repository — typed memory CRUD with evidence and idempotent writes."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Iterable
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from rosclaw.memory.gate import MemoryDecision
from rosclaw.memory.models import (
    MEMORY_SCOPE,
    GateDecision,
    MemoryEvidence,
    MemoryItem,
    MemoryStatus,
    practice_source_uri,
)
from rosclaw.memory.seekdb_client import (
    InMemoryStructuredStore,
    SeekDBSQLStore,
    experience_source_key,
)

if TYPE_CHECKING:
    from rosclaw.memory.retrieval import MemoryQuery

logger = logging.getLogger("rosclaw.memory.v2.repository")

ITEMS_TABLE = "memory_items"
EVIDENCE_TABLE = "memory_evidence"
_SCOPE_UNSET = object()
_SCALARS = frozenset({str, int, float, bool, bytes, type(None)})


def same_memory_value(left: Any, right: Any) -> bool:
    """Record identity is type-sensitive, including nested JSON true versus 1."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_memory_value(v, right[k]) for k, v in left.items())
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(same_memory_value(a, b) for a, b in zip(left, right, strict=True))
    return bool(left == right)


class CandidateSnapshot:
    """Keep the rows used for scoring, including scoped SQL evidence links."""

    def __init__(self, rows: Iterable[dict[str, Any]], query: MemoryQuery):
        self._records: dict[str, dict[str, Any]] = {}
        self.items: list[MemoryItem] = []
        for row in rows:
            key = row["id"]
            if not key or key in self._records:
                raise ValueError("ambiguous candidate identity")
            # In-process stores may share mutable nested metadata with writers.
            record = {k: v if type(v) in _SCALARS else deepcopy(v) for k, v in row.items()}
            self._records[key] = record
            item = MemoryItem.from_record(record)
            if query.accepts(item):
                self.items.append(item)

    def unchanged(self, latest: dict[str, dict[str, Any]]) -> set[str]:
        return {key for key, row in latest.items() if key in self._records and same_memory_value(self._records[key], row)}


def complete_rows(client: Any, table: str, filters: dict[str, Any]) -> list[dict]:
    """Read a scoped result without silently accepting the first page as complete."""
    rows = client.query(table, filters=filters, limit=1000)
    if len(rows) == 1000:
        count = (
            client.count_for_query(table, filters)
            if isinstance(client, SeekDBSQLStore)
            else client.count(table, filters)
        )
        rows = client.query(table, filters=filters, limit=count + 1)
        if len(rows) != count:
            raise RuntimeError("Incomplete evidence snapshot")
    return rows


class MemoryRepository:
    """Stores :class:`MemoryItem` rows plus their :class:`MemoryEvidence` rows.

    Writes are idempotent on ``memory_id`` (upsert) and deduplicated on
    ``content_hash`` — re-distilling the same practice session never creates
    duplicate memories.  Every stored memory carries at least one evidence
    row so it can be traced back to practice events, episodes, MCAP,
    telemetry windows, human feedback, or critic results.
    """

    def __init__(self, client: Any, projection: Any | None = None):
        self._client = client
        # Optional projection from committed facts to the ACTIVE index.
        # When present, every successful local write is projected (via the
        # projection's outbox or directly) so the native index stays current.
        self._projection = projection

    # ------------------------------------------------------------------
    # Write path
    # ------------------------------------------------------------------

    @classmethod
    def with_index(cls, client: Any) -> MemoryRepository:
        from rosclaw.storage.factory import retrieval_store

        native = retrieval_store(client)
        if native is None:
            return cls(client)
        from rosclaw.storage.versioned_projection import ActiveProjection

        return cls(
            client, ActiveProjection(native, source_store=client if native is not client else None)
        )

    def _transaction(self):
        if isinstance(self._client, (SeekDBSQLStore, InMemoryStructuredStore)):
            return self._client.row_transaction()
        return nullcontext()

    @staticmethod
    def _check_scope(target: MemoryItem, item: MemoryItem) -> None:
        if not target.same_scope(item):
            raise ValueError("memory scope mismatch")

    def _write(
        self,
        item: MemoryItem,
        evidence: list[MemoryEvidence] | None = None,
        *,
        replace_existing: bool = False,
    ) -> None:
        rows = evidence if evidence is not None else self._evidence_from_refs(item)
        if item.status == MemoryStatus.ACTIVE.value and not rows:
            raise ValueError(f"active memory {item.memory_id} has no evidence")
        item.updated_at = time.time()
        record = item.to_record()
        if not self._claim(ITEMS_TABLE, record):
            current = self.get(item.memory_id)
            if not replace_existing or not current or current.memory_id != item.memory_id:
                raise ValueError("memory ID conflict")
            self._check_scope(current, item)
            if current.status != item.status or current.metadata.get("recording_sha256"):
                raise ValueError("cannot replace a recording or change status through store")
            self._client.insert(ITEMS_TABLE, record)
        self._write_evidence(item, rows)

    def _write_evidence(self, item: MemoryItem, rows: list[MemoryEvidence]) -> None:
        for ev in rows:
            row = {**ev.to_record(), "memory_id": item.memory_id}
            if not self._claim(EVIDENCE_TABLE, row):
                matches = self._client.query(EVIDENCE_TABLE, {"id": ev.evidence_id}, limit=1)
                if not matches or any(
                    matches[0].get(k) != row[k]
                    for k in (
                        "id",
                        "memory_id",
                        "evidence_type",
                        "source_event_id",
                        "artifact_uri",
                        "sha256",
                        "byte_offset",
                    )
                ):
                    raise ValueError("evidence identity conflict")

    def apply_decision(self, item: MemoryItem, decision: MemoryDecision) -> str | None:
        """Return the actual persisted ID, including after merge or replacement."""
        if decision.decision == GateDecision.IGNORE:
            return None
        if decision.decision == GateDecision.QUARANTINE:
            item.status = MemoryStatus.QUARANTINED.value
            return self.store(item)
        if decision.decision == GateDecision.STORE:
            return self.store(item)
        target = decision.target_memory_id
        if decision.decision == GateDecision.MERGE and target:
            if not self.merge_into(target, item):
                raise ValueError("merge target is no longer active")
            return target
        if decision.decision == GateDecision.UPDATE and target:
            return self.supersede(target, item)
        raise ValueError("invalid memory decision or missing target")

    def store(self, item: MemoryItem, evidence: list[MemoryEvidence] | None = None) -> str:
        """Commit the memory and its evidence before updating retrieval."""
        with self._transaction():
            existing = self.find_duplicate(item)
            if existing is not None and existing.memory_id != item.memory_id:
                # A second STORE may have been evaluated before the first
                # committed. Keep its event origin, just as the gate would.
                if (
                    evidence is not None
                    or item.status != MemoryStatus.ACTIVE
                    or not self.has_new_practice_evidence(existing.memory_id, item)
                ):
                    return existing.memory_id
                current = self.get(existing.memory_id)
                if (
                    current is None or current.status != MemoryStatus.ACTIVE
                    or current.compute_content_hash() != item.compute_content_hash()
                ):
                    raise ValueError("duplicate changed before evidence merge")
                self._merge(current, item)
                item = current
            else:
                self._write(item, evidence, replace_existing=True)
        self._project(item.to_record())
        return item.memory_id

    def _claim(self, table: str, record: dict) -> bool:
        if isinstance(self._client, (SeekDBSQLStore, InMemoryStructuredStore)):
            return self._client.claim_row(table, record)
        if self._client.query(table, {"id": record["id"]}, limit=1):
            return False
        self._client.insert(table, record)
        return True

    def store_experience(self, record: dict) -> str:
        """Permit same-robot edits without allowing another recording to be overwritten."""
        if not isinstance(self._client, (SeekDBSQLStore, InMemoryStructuredStore)):
            return self._client.insert("experience_graph", record)
        with self._transaction():
            if not self._claim("experience_graph", record):
                rows = self._client.query("experience_graph", {"id": record["id"]}, limit=1)
                if (
                    not rows
                    or rows[0]["id"] != record["id"]
                    or rows[0]["robot_id"] != record["robot_id"]
                    or rows[0]["event_type"] == "practice_episode"
                ):
                    raise ValueError("experience identity conflict")
                self._client.insert("experience_graph", record)
        return record["id"]

    def store_episode(self, item: MemoryItem, experience: dict, artifacts: list[dict]) -> bool:
        """The typed summary owns the recording identity even after cache eviction."""
        if not isinstance(self._client, (SeekDBSQLStore, InMemoryStructuredStore)):
            raise ValueError("recording ingestion requires a SeekDB SQL destination")
        with self._transaction():
            if not self._claim(ITEMS_TABLE, item.to_record()):
                current = self.get(item.memory_id)
                if (
                    current
                    and current.same_scope(item)
                    and current.episode_id == item.episode_id
                    and current.practice_id == item.practice_id
                    and current.session_id == item.session_id
                    and current.metadata.get("recording_sha256")
                    == item.metadata["recording_sha256"]
                ):
                    return False
                raise ValueError("episode identity or recording content conflict")
            if not self._claim("experience_graph", experience):
                raise ValueError("episode ID already belongs to an existing experience")
            self._write_evidence(item, self._evidence_from_refs(item))
            for artifact in artifacts:
                self._client.insert("artifacts", artifact)
        self._project(item.to_record())
        return True

    def merge_into(self, target_id: str, item: MemoryItem) -> bool:
        """Merge evidence without replacing the curated document."""
        with self._transaction():
            target = self.get(target_id)
            if target is None or target.status != MemoryStatus.ACTIVE.value:
                return False
            self._merge(target, item)
        self._project(target.to_record())
        return True

    def _merge(self, target: MemoryItem, item: MemoryItem) -> None:
        self._check_scope(target, item)
        if target.metadata.get("recording_sha256"):
            raise ValueError("a recorded episode cannot absorb another memory")
        target.evidence_refs = sorted(set(target.evidence_refs) | set(item.evidence_refs))
        target.artifact_refs = sorted(set(target.artifact_refs) | set(item.artifact_refs))
        target.tags = sorted(set(target.tags) | set(item.tags))
        if item.confidence is not None and (target.confidence is None or item.confidence > target.confidence):
            target.confidence = item.confidence
        target.importance = max(target.importance, item.importance)
        target.updated_at = time.time()
        self._client.insert(ITEMS_TABLE, target.to_record())
        self._write_evidence(
            target, self._evidence_from_refs(replace(item, memory_id=target.memory_id))
        )

    def supersede(self, old_id: str, new_item: MemoryItem) -> str:
        """Replace an active item atomically, carrying its evidence forward."""
        with self._transaction():
            old = self.get(old_id)
            if old is None or old.status != MemoryStatus.ACTIVE.value:
                raise ValueError("supersession requires an active predecessor")
            self._check_scope(old, new_item)
            if new_item.status != MemoryStatus.ACTIVE.value or new_item.memory_id == old_id:
                raise ValueError("supersession requires a new memory ID")
            # Inline refs are a display union. Reconstructing evidence from it
            # would falsely attribute every predecessor event to the new session.
            evidence = self._evidence_from_refs(new_item)
            for original in self.evidence_for(old_id):
                inherited = replace(original, memory_id=new_item.memory_id)
                inherited.evidence_id = self._evidence_key(inherited)
                evidence.append(inherited)
            new_item = replace(
                new_item,
                evidence_refs=sorted(set(new_item.evidence_refs) | set(old.evidence_refs)),
                artifact_refs=sorted(set(new_item.artifact_refs) | set(old.artifact_refs)),
                metadata={**new_item.metadata, "supersedes": old_id},
            )
            self._write(new_item, evidence)
            old.status = MemoryStatus.SUPERSEDED.value
            old.updated_at = time.time()
            if not self._client.update(
                ITEMS_TABLE,
                old_id,
                {
                    "status": old.status,
                    "updated_at": old.updated_at,
                },
            ):
                raise ValueError("predecessor disappeared during supersession")
        self._project(old.to_record())
        self._project(new_item.to_record())
        return new_item.memory_id

    def forget(self, memory_id: str) -> tuple[bool, bool]:
        """Delete owned records together, then report deletion and verified index removal."""
        with self._transaction():
            # SQL get() locks the exact parent until suppression and deletion commit.
            item = self.get(memory_id)
            if item is None or item.memory_id != memory_id:
                return False, False
            if isinstance(self._client, (SeekDBSQLStore, InMemoryStructuredStore)):
                self._client.suppress_sources(item.robot_id, memory_id)
            if not self._client.delete(ITEMS_TABLE, memory_id):
                raise RuntimeError("memory disappeared during deletion")
            for table in (EVIDENCE_TABLE, "memory_applicability"):
                self._client.delete_where(table, {"memory_id": memory_id})
        if self._projection is None:
            return True, False
        try:
            return True, bool(self._projection.project_delete(memory_id))
        except Exception as exc:
            logger.warning("Memory %s deleted, index removal unconfirmed: %s", memory_id, exc)
            return True, False

    def mark_status(self, memory_id: str, status: str) -> bool:
        updated = bool(
            self._client.update(
                ITEMS_TABLE, memory_id, {"status": status, "updated_at": time.time()}
            )
        )
        if updated and self._projection is not None:
            item = self.get(memory_id)
            if item is not None:
                self._project(item.to_record())
        return updated

    def _project(self, record: dict[str, Any]) -> None:
        """Best-effort projection into native SeekDB (never blocks the write)."""
        if self._projection is None:
            return
        try:
            self._projection.project(record)
        except Exception as exc:  # noqa: BLE001
            logger.warning("SeekDB projection failed for %s: %s", record.get("id"), exc)

    def _project_current(self, memory_id: str) -> None:
        item = self.get(memory_id)
        if item is not None:
            self._project(item.to_record())

    def update_fields(self, memory_id: str, updates: dict[str, Any]) -> bool:
        """Update one memory and keep the optional retrieval projection current."""
        if {"id", *MEMORY_SCOPE} & updates.keys():
            raise ValueError("cannot reassign memory scope")
        payload = {**updates, "updated_at": time.time()}
        updated = bool(self._client.update(ITEMS_TABLE, memory_id, payload))
        if updated:
            self._project_current(memory_id)
        return updated

    def pin(self, memory_id: str, pinned: bool = True) -> bool:
        """Safety/human-approved pinning: pinned memories never decay or expire."""
        return self.update_fields(memory_id, {"pinned": 1 if pinned else 0})

    # ------------------------------------------------------------------
    # Read path
    # ------------------------------------------------------------------

    def active_records(self, *, limit: int | None, allow_empty: bool = True) -> dict[str, dict]:
        """Return the exact persisted rows, without synthesizing missing dates or defaults."""
        filters = {"status": MemoryStatus.ACTIVE.value}
        count = self.count(filters)
        if (limit is not None and count > limit) or not (allow_empty or count):
            raise ValueError(f"Refusing to publish empty or oversized memory index ({count} records)")
        rows = self._client.query(ITEMS_TABLE, filters, limit=count + 1)
        records = {str(row["id"]): row for row in rows if row.get("id")}
        if len(records) != count or len(rows) != count:
            raise RuntimeError("Incomplete memory snapshot, refusing projection sync")
        return records

    def records_by_id(self, ids: list[str]) -> dict[str, dict]:
        if hasattr(self._client, "read_memory_items"):
            return self._client.read_memory_items(ids)
        return {
            key: row for key in ids
            for row in self._client.query(ITEMS_TABLE, {"id": key}, limit=1)
        }

    def get(self, memory_id: str) -> MemoryItem | None:
        rows = self._client.query(ITEMS_TABLE, filters={"id": memory_id}, limit=1)
        return MemoryItem.from_record(rows[0]) if rows else None

    def find_by_content_hash(
        self,
        content_hash: str,
        *,
        robot_id: str | None = None,
        body_id: str | None | object = _SCOPE_UNSET,
        tenant_id: str | None | object = _SCOPE_UNSET,
        project_id: str | None | object = _SCOPE_UNSET,
        site_id: str | None | object = _SCOPE_UNSET,
        status: str = MemoryStatus.ACTIVE.value,
    ) -> MemoryItem | None:
        filters: dict[str, Any] = {
            "content_hash": content_hash,
            "status": status,
        }
        if robot_id is not None:
            filters["robot_id"] = robot_id
        if body_id is not _SCOPE_UNSET:
            filters["body_id"] = body_id
        if tenant_id is not _SCOPE_UNSET:
            filters["tenant_id"] = tenant_id
        if project_id is not _SCOPE_UNSET:
            filters["project_id"] = project_id
        if site_id is not _SCOPE_UNSET:
            filters["site_id"] = site_id
        rows = self._client.query(ITEMS_TABLE, filters=filters, limit=1)
        return MemoryItem.from_record(rows[0]) if rows else None

    def find_duplicate(self, item: MemoryItem) -> MemoryItem | None:
        """Find an item by current or pre-tenant hash within the same scope."""
        hashes = (item.content_hash, item.compute_legacy_content_hash())
        for content_hash in dict.fromkeys(hashes):
            rows = self._client.query(
                ITEMS_TABLE,
                {**item.scope_filters(), "content_hash": content_hash, "status": item.status},
                limit=1,
            )
            if rows:
                existing = MemoryItem.from_record(rows[0])
                if existing.same_scope(item) and existing.compute_content_hash() == item.compute_content_hash():
                    return existing
        return None

    def query(
        self,
        filters: dict[str, Any] | None = None,
        *,
        include_inactive: bool = False,
        limit: int = 100,
    ) -> list[MemoryItem]:
        filters = dict(filters or {})
        if not include_inactive:
            filters.setdefault("status", MemoryStatus.ACTIVE.value)
        rows = self._client.query(ITEMS_TABLE, filters=filters, limit=limit)
        return [MemoryItem.from_record(row) for row in rows]

    def count(self, filters: dict[str, Any] | None = None) -> int:
        return self._client.count(ITEMS_TABLE, filters)

    def candidate_records(
        self, query: MemoryQuery, *, ids: list[str] | None = None, limit: int = 1000,
    ) -> dict[str, dict[str, Any]]:
        """Use identical scope and evidence rules for selection and the final read."""
        if isinstance(self._client, SeekDBSQLStore):
            rows = self._client.memory_candidates(query, ids=ids, limit=limit)
        elif ids is not None:
            return self.records_by_id(ids)
        else:
            filters = {"status": MemoryStatus.ACTIVE.value, **query.filters()}
            if len(query.memory_types) == 1:
                filters["memory_type"] = query.memory_types[0]
            rows = self._client.query(ITEMS_TABLE, filters=filters, limit=limit)
        records = {row["id"]: row for row in rows}
        if len(records) != len(rows):
            raise ValueError("ambiguous candidate identity")
        return records

    def candidate_snapshot(self, query: MemoryQuery, *, limit: int = 1000) -> CandidateSnapshot:
        return CandidateSnapshot(self.candidate_records(query, limit=limit).values(), query)

    def candidates(self, query: MemoryQuery, *, limit: int = 1000) -> list[MemoryItem]:
        return self.candidate_snapshot(query, limit=limit).items

    def verify_evidence(self) -> dict[str, Any]:
        """Count memory IDs with no linked evidence, independent of inline references."""
        if isinstance(self._client, SeekDBSQLStore):
            checked, missing, examples = self._client.memory_evidence_summary()
        else:
            # Offline fixtures and collection-only stores have no SQL join.
            records = self.active_records(limit=None)
            count = self._client.count(EVIDENCE_TABLE)
            rows = self._client.query(EVIDENCE_TABLE, limit=count + 1)
            if len(rows) != count:
                raise RuntimeError("Incomplete evidence snapshot")
            gaps = records.keys() - {row.get("memory_id") for row in rows}
            checked, missing, examples = len(records), len(gaps), sorted(gaps)[:20]
        return {
            "checked": checked,
            "untraceable": missing,
            "untraceable_ids": examples,
            "passed": missing == 0,
        }

    def evidence_for(self, memory_id: str) -> list[MemoryEvidence]:
        rows = complete_rows(self._client, EVIDENCE_TABLE, {"memory_id": memory_id})
        if any(row.get("memory_id") != memory_id for row in rows):
            raise ValueError("misattributed memory evidence")
        return [MemoryEvidence.from_record(row) for row in rows]

    def has_new_practice_evidence(self, memory_id: str, item: MemoryItem) -> bool:
        """Equal local IDs may belong to distinct recordings."""
        origin = practice_source_uri(item.practice_id, item.session_id)
        if not origin:
            return False
        refs = {
            ev.source_event_id for ev in self._evidence_from_refs(item)
            if ev.evidence_type == "practice_event"
        }
        if not refs:
            return False
        filters = {"memory_id": memory_id, "evidence_type": "practice_event", "artifact_uri": origin}
        known = complete_rows(self._client, EVIDENCE_TABLE, filters)
        return bool(refs.difference(row.get("source_event_id") for row in known))

    def trace(
        self, memory_id: str, *, expected: MemoryItem | None = None,
        query: MemoryQuery | None = None,
    ) -> dict[str, Any]:
        """Return a memory with its full evidence chain for verification."""
        item = self.get(memory_id)
        if (
            item is None or item.memory_id != memory_id
            # Legacy sparse rows synthesize creation/update timestamps on decode.
            # Compare the actual contents including task, skill and evidence IDs.
            or (expected is not None and replace(
                item, created_at=expected.created_at, updated_at=expected.updated_at,
            ) != expected)
            or (query is not None and not query.accepts(item))
        ):
            return {"found": False, "memory_id": memory_id}
        evidence = self.evidence_for(memory_id)
        if (
            query is not None and query.safety_filter and isinstance(self._client, SeekDBSQLStore)
            and item.memory_type in {"failure", "intervention"} and not evidence
        ):
            return {"found": False, "memory_id": memory_id}
        return {
            "found": True,
            "memory": item.to_record(),
            "evidence": [ev.to_record() for ev in evidence],
            "evidence_count": len(evidence),
            "traceable": len(evidence) > 0,
        }

    # ------------------------------------------------------------------
    # Migration from experience_graph (§5.9)
    # ------------------------------------------------------------------

    def migrate_experience_graph(
        self, *, limit: int = 10_000, source: Any | None = None
    ) -> dict[str, int]:
        """Migrate legacy ``experience_graph`` rows into typed memory items.

        Idempotent via content-hash dedup: rerunning the migration never
        duplicates.  Outcome mapping: failure → failure memory, everything
        else → episodic memory.
        """
        from rosclaw.memory.models import MemoryType

        reader = self._client if source is None else source
        rows = reader.query("experience_graph", limit=limit)
        stats = {"scanned": len(rows), "migrated": 0, "deduplicated": 0, "suppressed": 0, "skipped": 0}
        # Collapse repeated instructions, never the source events behind them.
        groups: dict[tuple[str | None, ...], list[MemoryItem]] = {}
        for row in rows:
            try:
                if not isinstance(row.get("id"), str) or not row["id"]:
                    raise ValueError("missing experience identity")
                if not isinstance(row.get("robot_id"), str) or not row["robot_id"]:
                    raise ValueError("missing robot identity")
                outcome = (row.get("outcome") or "").lower()
                memory_type = (
                    MemoryType.FAILURE.value
                    if outcome in {"failure", "emergency"}
                    else MemoryType.EPISODIC.value
                )
                instruction = row.get("instruction") or row.get("event_type") or "experience"
                document_parts = [instruction]
                if row.get("error_details"):
                    document_parts.append(f"error: {row['error_details']}")
                item = MemoryItem(
                    memory_type=memory_type,
                    robot_id=row["robot_id"],
                    title=instruction[:120],
                    document="\n".join(document_parts),
                    outcome=outcome or None,
                    event_time=(
                        None if isinstance(row.get("metadata"), dict)
                        and row["metadata"].get("event_time_observed") is False
                        else float(row["timestamp"])
                    ),
                    evidence_refs=[row["id"]],
                    tags=["migrated", "experience_graph"],
                    metadata={"legacy_id": row.get("id"), "event_type": row.get("event_type")},
                )
                group = groups.setdefault(item.dedup_key(), [])
                if group:
                    self._check_scope(group[0], item)
                group.append(item)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to migrate experience %s: %s", row.get("id"), exc)
                stats["skipped"] += 1

        for group in groups.values():
            count = len(group)
            try:
                created, suppressed = self._import_experiences(group)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to migrate group %s: %s", group[0].content_hash, type(exc).__name__)
                stats["skipped"] += count
                continue
            stats["suppressed"] += suppressed
            stats["migrated"] += int(created)
            stats["deduplicated"] += count - suppressed - int(created)
        return stats

    def _import_experiences(self, group: list[MemoryItem]) -> tuple[bool, int]:
        """Keep the first eligible event's timestamp and metadata as well as its ID."""
        suppressed = 0
        with self._transaction():
            if isinstance(self._client, (SeekDBSQLStore, InMemoryStructuredStore)):
                self._client.lock_import()
            existing = self.find_duplicate(group[0])
            target = self.get(existing.memory_id) if existing else None
            if isinstance(self._client, (SeekDBSQLStore, InMemoryStructuredStore)):
                keys = [experience_source_key(i.robot_id, i.evidence_refs[0]) for i in group]
                blocked = self._client.forgotten_sources(keys)
                if blocked:
                    eligible = [i for i, key in zip(group, keys, strict=True) if key not in blocked]
                    suppressed = len(group) - len(eligible)
                    if not eligible:
                        return False, suppressed
                    group = eligible
            item = replace(group[0], evidence_refs=[i.evidence_refs[0] for i in group])
            if existing is None:
                # Keep the content-level veto even for older, content-only IDs.
                # A fresh source must never inherit a stale handle after forget.
                if any(
                    self.count({"robot_id": item.robot_id, "content_hash": digest, "status": status.value})
                    for digest in (item.content_hash, item.compute_legacy_content_hash())
                    for status in MemoryStatus if status != MemoryStatus.ACTIVE
                ) or self.query({**item.scope_filters(), "content_hash": item.content_hash}, limit=1):
                    raise ValueError("retired or conflicting migration destination")
                anchor = experience_source_key(item.robot_id, min(item.evidence_refs))
                identity = hashlib.sha256((item.content_hash + anchor).encode()).hexdigest()
                item.memory_id = f"mem_legacy_{identity}"
                self._write(item)
                changed: MemoryItem | None = item
            else:
                if (
                    not target
                    or not target.same_scope(item)
                    or target.status != MemoryStatus.ACTIVE.value
                    or target.compute_content_hash() != item.content_hash
                    or not target.metadata.get("legacy_id")
                    or not {"migrated", "experience_graph"}.issubset(target.tags)
                    or target.metadata.get("recording_sha256")
                ):
                    raise ValueError("conflicting migration destination")
                refs = list(dict.fromkeys(target.evidence_refs + item.evidence_refs))
                changed = None
                if refs != target.evidence_refs:
                    target.evidence_refs = refs
                    target.updated_at = time.time()
                    if not self._client.update(
                        ITEMS_TABLE,
                        target.memory_id,
                        {"evidence_refs": json.dumps(refs), "updated_at": target.updated_at},
                    ):
                        raise ValueError("migration destination disappeared")
                    changed = target
                self._write_evidence(
                    target, self._evidence_from_refs(replace(item, memory_id=target.memory_id))
                )
        if changed is not None:
            self._project(changed.to_record())
        return existing is None, suppressed

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _evidence_from_refs(self, item: MemoryItem) -> list[MemoryEvidence]:
        """Build default practice-event evidence rows from item refs."""
        evidence = []
        origin = practice_source_uri(item.practice_id, item.session_id)
        for ref in dict.fromkeys(item.evidence_refs):
            if ref:
                kind = "practice_event"
                if ref == item.episode_id:
                    kind = "episode_summary"
                elif ref.startswith("critic_result:"):
                    kind = "critic_result"
                evidence.append(
                    MemoryEvidence(
                        memory_id=item.memory_id,
                        evidence_type=kind,
                        source_event_id=ref,
                        artifact_uri=origin if kind == "practice_event" else None,
                        confidence=item.confidence,
                    )
                )
        for uri in dict.fromkeys(item.artifact_refs):
            if uri:
                evidence.append(
                    MemoryEvidence(
                        memory_id=item.memory_id,
                        evidence_type="mcap" if uri.endswith(".mcap") else "frame",
                        artifact_uri=uri,
                        confidence=item.confidence,
                    )
                )
        for ev in evidence:
            ev.evidence_id = self._evidence_key(ev)
        return evidence

    @staticmethod
    def _evidence_key(ev: MemoryEvidence) -> str:
        key = json.dumps([ev.memory_id, ev.evidence_type, ev.source_event_id, ev.artifact_uri])
        return "evd_" + hashlib.sha256(key.encode()).hexdigest()
