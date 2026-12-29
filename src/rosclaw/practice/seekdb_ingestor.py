"""Commit a recording's structured facts as one replayable SeekDB transaction."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rosclaw.memory.models import practice_source_uri
from rosclaw.memory.seekdb_client import InMemoryStructuredStore, SeekDBSQLStore, StructuredStore
from rosclaw.practice.distiller import EpisodeFactBundle, EpisodeFactExtractor
from rosclaw.practice.storage.catalog import update_reconcile_fields
from rosclaw.practice.storage.layout import PracticeLayout

# ADR-0010 compat (PR-DF-01): keep the pre-rename module attribute
SeekDBClient = StructuredStore
InMemoryKnowledgeStore = InMemoryStructuredStore


class FactConflictError(ValueError):
    """The submitted recording conflicts with an existing fact identity."""


@dataclass
class IngestionReport:
    """Result of ingesting one practice session into SeekDB."""

    practice_id: str
    episode_id: str | None
    success: bool = False
    # None means the transaction completed its writes but the final
    # acknowledgement was lost. Reconcile against the same immutable recording.
    committed: bool | None = False
    replayed: bool = False
    table_counts: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def total_records(self) -> int:
        return sum(self.table_counts.values())


def _iso_to_timestamp(value: str | float | int | None) -> float:
    """Use the recording clock. Unknown event times must remain stable on replay."""
    if value is None or value == "":
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    dt = datetime.fromisoformat(value)
    return (dt if dt.tzinfo else dt.replace(tzinfo=UTC)).timestamp()


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


class PracticeFactIngestor:
    """Ingest distilled practice results into SeekDB.

    Usage:
        ingestor = PracticeFactIngestor("/data/rosclaw/practice")
        report = ingestor.ingest_practice("prac_...")
        ingestor.close()
    """

    def __init__(
        self,
        data_root: Path | str,
        *,
        seekdb_client: StructuredStore | None = None,
        layout: PracticeLayout | None = None,
    ):
        self._data_root = Path(data_root)
        self._layout = layout or PracticeLayout(self._data_root)
        if seekdb_client is None:
            from .config import practice_store

            seekdb_client = practice_store()
        self._client = seekdb_client
        self._owns_connection = not self._client.is_connected()
        if self._owns_connection:
            self._client.connect()

    def close(self) -> None:
        if self._owns_connection:
            self._client.disconnect()

    def __enter__(self) -> PracticeFactIngestor:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def ingest_practice(
        self,
        practice_id: str,
        *,
        distillation_result: EpisodeFactBundle | None = None,
        robot_id: str | None = None,
        task_id: str | None = None,
    ) -> IngestionReport:
        """Commit all facts before marking the local recording for downstream use."""
        try:
            practice = self._layout.recorded_practice(practice_id)
        except (ValueError, OSError) as exc:
            # A catalog that failed identity validation cannot receive a checkpoint.
            return IngestionReport(practice_id, None, errors=[str(exc)])
        if practice is None:
            raise ValueError(f"practice {practice_id} not found in catalog")
        episode_id = practice.get("episode_id") or practice_id
        report = IngestionReport(practice_id, episode_id)
        path = self._layout.catalog_db_path
        try:
            if not isinstance(self._client, (SeekDBSQLStore, InMemoryStructuredStore)):
                raise FactConflictError("practice facts require transactional SeekDB SQL")
            if robot_id and practice.get("robot_id") and robot_id != practice["robot_id"]:
                raise FactConflictError("robot identity conflict")
            rows, events_sha256 = _prepare_recording(practice, distillation_result, task_id)
            replay = False
            with self._client.row_transaction():
                for (table, key), record in rows.items():
                    inserted = self._client.claim_row(table, record)
                    if table == "episodes":
                        replay = not inserted
                    if inserted:
                        continue
                    _verify_fact(self._client, table, key, rows, events_sha256)
                # After this point the context manager may already have sent
                # COMMIT when the connection fails. Never report a rollback.
                report.committed = None
        except Exception as exc:
            error = str(exc) if isinstance(exc, FactConflictError) else type(exc).__name__
            report.errors.append(error)
            if not practice.get("fact_ingested"):
                update_reconcile_fields(
                    path,
                    practice_id,
                    {
                        "reconcile_required": 1,
                        "fact_ingest_error": error,
                    },
                )
            return report

        report.committed = True
        report.replayed = replay
        report.table_counts = dict(Counter(table for table, _ in rows))
        report.success = update_reconcile_fields(
            path,
            practice_id,
            {
                "seekdb_committed": 1,
                "fact_ingested": 1,
                "last_fact_ingest_at": time.time(),
                "fact_ingest_error": None,
                "reconcile_required": "auto",
            },
        )
        if not report.success:
            report.errors.append(
                "catalog_commit failed after SeekDB commit, retry the same recording"
            )
        return report

    def ingest_artifact_ref(
        self,
        artifact_id: str,
        artifact_type: str,
        uri: str,
        episode_id: str | None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Store an artifact reference in SeekDB's artifacts table."""
        record = {
            "id": artifact_id,
            "episode_id": episode_id,
            "artifact_type": artifact_type,
            "uri": uri,
            "size_bytes": None,
            "created_at": time.time(),
            "metadata": metadata or {},
        }
        return self._client.insert("artifacts", record)


FactRows = dict[tuple[str, str], dict[str, Any]]


def _verify_fact(
    client: StructuredStore, table: str, key: str, rows: FactRows, events_sha256: str,
) -> None:
    record = rows[table, key]
    found = client.query(table, {"id": key}, limit=1)
    if found and table == "episodes" and found[0].get("artifact_uri") != record["artifact_uri"]:
        # Older fact digests included the writer's absolute or relative path.
        # Recompute with that spelling only after validating the practice suffix.
        # Never resolve or open a path obtained from a remote database.
        uri = found[0].get("artifact_uri")
        pid = record["metadata"]["practice_id"]
        suffix = ("sessions", pid, "raw", "events.jsonl")
        if (
            not isinstance(uri, str) or "://" in uri or ".." in Path(uri).parts
            or Path(uri).parts[-len(suffix):] != suffix
        ):
            raise FactConflictError("episodes artifact identity conflict")
        record = {**record, "artifact_uri": uri, "metadata": record["metadata"].copy()}
        del record["metadata"]["fact_sha256"]
        original = {**rows, (table, key): record}
        record["metadata"]["fact_sha256"] = _digest([events_sha256, list(original.items())])
    if not found or any(found[0].get(k) != v for k, v in record.items()):
        raise FactConflictError(f"{table} identity conflict")


def verify_practice_facts(client: StructuredStore, root: Path, practice_id: str) -> dict[str, int]:
    """Compare each expected fact read-only, including the episode's recording digest."""
    practice = PracticeLayout(root).recorded_practice(practice_id)
    if not practice:
        raise FactConflictError("recording is missing")
    rows, events_sha256 = _prepare_recording(practice)
    for table, key in rows:
        _verify_fact(client, table, key, rows, events_sha256)
    return dict(Counter(table for table, _ in rows))


def _prepare_facts(
    practice: dict[str, Any],
    bundle: EpisodeFactBundle | None = None,
    task_id: str | None = None,
) -> FactRows:
    return _prepare_recording(practice, bundle, task_id)[0]


def _prepare_recording(
    practice: dict[str, Any], bundle: EpisodeFactBundle | None = None, task_id: str | None = None,
) -> tuple[FactRows, str]:
    """Prepare and validate a complete write set before taking database locks."""
    practice_id = practice["practice_id"]
    episode_id = practice.get("episode_id") or practice_id
    robot_id = practice.get("robot_id") or "unknown"
    if not practice.get("end_time"):
        raise FactConflictError("recording is still open")
    recorded_task = practice.get("task_id") or practice.get("task_name")
    if task_id is not None and task_id != recorded_task:
        raise FactConflictError("task identity conflict")
    task_id = recorded_task
    extracted = EpisodeFactExtractor.extract_recording(practice)
    if bundle is not None and replace(bundle, artifact_refs={}) != extracted:
        raise FactConflictError("supplied facts differ from the recording")
    bundle = extracted
    body_id = bundle.body_cognition.get("body_id")
    summary = _episode_summary(practice, robot_id, task_id, body_id)
    rows = {("episodes", episode_id): summary}

    def add(table: str, record: dict[str, Any], index: int = 0) -> None:
        if not record["id"]:
            record["id"] = _digest([episode_id, table, index])
        key = (table, record["id"])
        if rows.setdefault(key, record) != record:
            raise FactConflictError(f"duplicate {table} identity conflict")

    for i, failure in enumerate(bundle.failures):
        add("failures", _failure(failure, robot_id, episode_id, task_id, body_id), i)
    for i, how in enumerate(bundle.how_interventions):
        add("how_interventions", _how_intervention(how, robot_id, episode_id, task_id), i)
    for cognition in bundle.cognitions():
        add(
            "body_cognition",
            _body_cognition(cognition, robot_id, bundle.session_id, episode_id),
        )
    for i, delta in enumerate(bundle.sim2real_deltas):
        add("sim2real_deltas", _sim2real_delta(delta, robot_id, episode_id), i)
    for i, candidate in enumerate(bundle.candidates):
        add("skill_candidates", _candidate_policy(candidate, robot_id, episode_id), i)
    for i, promotion in enumerate(bundle.promotion_results):
        add("promotion_results", _promotion_result(promotion, robot_id, episode_id), i)
        # Only a candidate in this recording can receive this promotion.
        policy = rows.get(("skill_candidates", promotion.get("candidate_id") or ""))
        if policy is not None:
            policy["status"] = "promoted" if promotion.get("passed") is True else "rejected"

    # An unscoped recording retains its pre-scope digest. Candidate policies
    # may differ from the policy that was active during this recording.
    owner = {k: v for k, v in bundle.ownership.items() if k != "policy_id"}
    if owner:
        for row in rows.values():
            metadata = row.get("metadata") or {}
            if any(metadata.get(k) not in (None, v) for k, v in owner.items()):
                raise FactConflictError("conflicting fact ownership")
            row["metadata"] = {**metadata, **owner}

    # Preserve the idempotency digest of episodes written before domain labels.
    if "evidence_domain" in practice:
        from rosclaw.contracts.common import recording_domain

        domain = recording_domain(practice)
        for row in rows.values():
            row["metadata"] = {**row.get("metadata", {}), "evidence_domain": domain}
    summary["metadata"]["fact_sha256"] = _digest([bundle.events_sha256, list(rows.items())])
    return rows, bundle.events_sha256


def _episode_summary(
    practice: dict[str, Any],
    robot_id: str,
    task_id: str | None,
    body_id: str | None = None,
) -> dict[str, Any]:
    episode_id = practice.get("episode_id") or practice.get("practice_id")
    started_at = practice.get("start_time")
    ended_at = practice.get("end_time")
    outcome = practice.get("outcome", "unknown")
    source = practice_source_uri(practice.get("practice_id"), practice.get("session_id"))
    if not source:
        raise FactConflictError("invalid recording identity")
    return {
        "id": episode_id,
        "task_id": task_id,
        "robot_id": robot_id,
        "started_at": _iso_to_timestamp(started_at),
        "ended_at": _iso_to_timestamp(ended_at) if ended_at else None,
        "outcome": outcome,
        "artifact_uri": source,
        "metadata": {
            "practice_id": practice.get("practice_id"),
            "session_id": practice.get("session_id"),
            "robot_type": practice.get("robot_type"),
            "task_name": practice.get("task_name"),
            "skill_id": practice.get("skill_id"),
            "body_id": body_id,
            "duration_ms": practice.get("duration_ms"),
            "reward": practice.get("reward"),
        },
    }


def _failure(
    payload: dict[str, Any],
    robot_id: str,
    episode_id: str | None,
    task_id: str | None = None,
    body_id: str | None = None,
) -> dict[str, Any]:
    return {
        "id": payload.get("failure_id"),
        "episode_id": episode_id,
        "task_id": task_id,
        "robot_id": robot_id,
        "body_id": payload.get("body_id") or body_id,
        "failure_type": payload.get("failure_type", "unknown"),
        "root_cause": payload.get("description", "") or payload.get("root_cause", ""),
        "timestamp": _iso_to_timestamp(payload.get("timestamp")),
        "recovery_hint": (
            payload.get("suggested_fix", {}).get("description")
            if isinstance(payload.get("suggested_fix"), dict)
            else None
        )
        or payload.get("recovery_hint", ""),
        "metadata": payload,
    }


def _how_intervention(
    payload: dict[str, Any],
    robot_id: str,
    episode_id: str | None,
    task_id: str | None = None,
) -> dict[str, Any]:
    return {
        "id": payload.get("intervention_id"),
        "failure_id": payload.get("failure_id"),
        "episode_id": episode_id,
        "robot_id": robot_id,
        "task_id": task_id,
        "intervention_type": payload.get("intervention_type")
        or payload.get("description", "").split(" ")[0].lower()
        or "unknown",
        "description": payload.get("description", ""),
        "action_taken": payload.get("action_taken", {}),
        "outcome": payload.get("outcome", "pending"),
        "timestamp": _iso_to_timestamp(payload.get("timestamp")),
        "metadata": payload,
    }


def _body_cognition(
    cognition: dict[str, Any],
    robot_id: str,
    session_id: str | None,
    episode_id: str | None,
) -> dict[str, Any]:
    body_id = cognition.get("body_id") or "unknown"
    cognition_type = cognition.get("cognition_type") or "body_model"
    cognition_id = f"cog:{body_id}:{episode_id or session_id or 'unknown'}:{cognition_type}"
    metadata = dict(cognition.get("metadata", {}))
    if cognition.get("cognition_id"):
        metadata["source_cognition_id"] = cognition["cognition_id"]
    return {
        "id": cognition_id,
        "body_id": body_id,
        "robot_id": robot_id,
        "episode_id": episode_id,
        "session_id": session_id,
        "cognition_type": cognition_type,
        "data": cognition.get("data")
        or {
            "known_traits": cognition.get("known_traits", []),
            "force_model": cognition.get("force_model", {}),
            "thermal_limits": cognition.get("thermal_limits", {}),
            "contact_distribution": cognition.get("contact_distribution", {}),
        },
        "timestamp": _iso_to_timestamp(cognition.get("updated_at") or cognition.get("timestamp")),
        "metadata": metadata,
    }


def _sim2real_delta(
    payload: dict[str, Any],
    robot_id: str,
    episode_id: str | None,
) -> dict[str, Any]:
    return {
        "id": payload.get("delta_id"),
        "body_id": payload.get("body_id") or "unknown",
        "robot_id": robot_id,
        "episode_id": episode_id,
        "dofs": payload.get("dofs", []),
        "sim_value": payload.get("sim_value", {}),
        "real_value": payload.get("real_value", {}),
        "delta": payload.get("delta", {}),
        "unit": payload.get("unit", ""),
        "timestamp": _iso_to_timestamp(payload.get("timestamp")),
        "metadata": payload.get("metadata", {}),
    }


def _candidate_policy(
    payload: dict[str, Any],
    robot_id: str,
    episode_id: str | None,
) -> dict[str, Any]:
    status = "candidate"
    promoted = payload.get("promoted")
    if promoted is True:
        status = "promoted"
    elif promoted is False:
        status = "rejected"
    return {
        "id": payload.get("candidate_id"),
        "skill_id": payload.get("skill_id"),
        "robot_id": robot_id,
        "episode_id": episode_id,
        "policy_id": payload.get("policy_id"),
        "policy_type": payload.get("policy_type", "unknown"),
        "policy_params": payload.get("policy_params", {}),
        "metrics": payload.get("metrics", {}),
        "status": status,
        "evidence_refs": payload.get("evidence_refs", []),
        "timestamp": _iso_to_timestamp(payload.get("timestamp")),
        "metadata": payload.get("metadata", {}),
    }


def _promotion_result(
    payload: dict[str, Any],
    robot_id: str,
    episode_id: str | None,
) -> dict[str, Any]:
    return {
        "id": payload.get("promotion_id"),
        "candidate_id": payload.get("candidate_id"),
        "policy_id": payload.get("policy_id"),
        "robot_id": robot_id,
        "episode_id": episode_id,
        "gate_name": payload.get("gate_name", "unknown"),
        "passed": 1 if payload.get("passed") is True else 0,
        "metrics": payload.get("metrics", {}),
        "failures": payload.get("failures", []),
        "evidence_refs": payload.get("evidence_refs", []),
        "promoted_policy_ref": payload.get("promoted_policy_ref"),
        "timestamp": _iso_to_timestamp(payload.get("timestamp")),
        "metadata": payload.get("metadata", {}),
    }


# ADR-0010 compatibility alias (PR-DF-04): pre-rename name.
SeekDBIngestor = PracticeFactIngestor
