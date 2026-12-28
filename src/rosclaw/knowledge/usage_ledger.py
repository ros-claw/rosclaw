"""Observation ledger. Historical unbound rows remain available in the raw store."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import uuid
from collections.abc import Iterator, Sequence
from typing import Any, TypeGuard

logger = logging.getLogger("rosclaw.knowledge.usage_ledger")

TABLE = "knowledge_usage_events"
_MAX_ROWS = 500_000
_SHA256 = re.compile("[0-9a-f]{64}")
_USAGE = re.compile("usage_[0-9a-f]{32}")

VERDICT_PRESENTED = "presented"
VERDICT_USED = "used"
VERDICT_USEFUL = "useful"
VERDICT_UNKNOWN = "unknown"
VERDICT_STALE = "stale"
VERDICT_INCOMPATIBLE = "incompatible"
VERDICT_MISLEADING = "misleading"

_AGGREGATE_KEYS = (
    "presented_count",
    "advised_count",
    "outcome_success_count",
    "outcome_failure_count",
    "used_count",
    "useful_count",
    "unknown_count",
    "incompatible_count",
    "stale_count",
    "misleading_count",
    "verified_success_count",
    "verified_failure_count",
)


class KnowledgeUsageLedger:
    """Append-only usage event log + per-unit aggregation (§32.2)."""

    def __init__(self, structured_store: Any) -> None:
        self._store = structured_store

    # -- write -------------------------------------------------------------

    def record(
        self,
        verdict: str,
        *,
        usage_id: str | None = None,
        reference_pack_id: str = "",
        knowledge_unit_id: str = "",
        advice_id: str | None = None,
        trace_id: str = "",
        practice_id: str | None = None,
        episode_id: str | None = None,
        receipt_id: str | None = None,
        robot_id: str = "",
        body_id: str = "",
        task_id: str = "",
        skill_id: str = "",
        confidence: float | None = None,
        evidence_sha256: str | None = None,
    ) -> str | None:
        """Append one usage event; returns the event id, None on failure."""
        try:
            row: dict[str, Any] = {
                "usage_id": usage_id or f"{reference_pack_id}:{knowledge_unit_id}",
                "reference_pack_id": reference_pack_id,
                "knowledge_unit_id": knowledge_unit_id,
                "advice_id": advice_id,
                "trace_id": trace_id,
                "practice_id": practice_id,
                "episode_id": episode_id,
                "receipt_id": receipt_id,
                "robot_id": robot_id,
                "body_id": body_id,
                "task_id": task_id,
                "skill_id": skill_id,
                "verdict": verdict,
                "confidence": confidence,
                "evidence_sha256": evidence_sha256,
                "created_at": time.time(),
            }
            event_id = f"use_{uuid.uuid4().hex}"
            if evidence_sha256 is not None:
                event_id += "_" + _binding(row)
            row["id"] = event_id
            written = self._store.insert(TABLE, row)
            return event_id if written == event_id else None
        except Exception as exc:  # noqa: BLE001 — observation never breaks execution
            logger.info("knowledge usage ledger write failed (non-fatal): %s", type(exc).__name__)
            return None

    def record_batch(
        self,
        events: Sequence[tuple[str, str]],
        *,
        advice: dict[str, str],
        proofs: dict[str, str] | None = None,
        **binding: Any,
    ) -> bool:
        """Commit one host transition. A lost commit reply is unconfirmed."""
        try:
            with self._store.row_transaction():
                for unit, verdict in events:
                    if not self.record(
                        verdict,
                        knowledge_unit_id=unit,
                        advice_id=advice.get(unit),
                        evidence_sha256=proofs.get(unit)
                        if proofs and verdict == "useful"
                        else None,
                        **binding,
                    ):
                        raise RuntimeError("usage row not acknowledged")
        except Exception as exc:
            logger.info("knowledge usage transaction unconfirmed (%s)", type(exc).__name__)
            return False
        return True

    # -- read (§32.2 aggregation) -------------------------------------------

    def aggregate(
        self, knowledge_unit_id: str | None = None, *, strict: bool = False
    ) -> dict[str, dict[str, Any]]:
        """Reconstruct each unit independently. Never report a partial read as a total."""
        filters = {"knowledge_unit_id": knowledge_unit_id} if knowledge_unit_id else {}
        try:
            rows = self._store.query(TABLE, filters, limit=_MAX_ROWS + 1)
            if len(rows) > _MAX_ROWS:
                raise ValueError("knowledge usage report exceeds its row budget")
            return _aggregate(rows)
        except Exception as exc:  # noqa: BLE001
            if strict:
                raise
            logger.info("knowledge usage aggregate failed: %s", type(exc).__name__)
            return {}


def _binding(row: dict) -> str:
    """Bind the evidence locator to the original trusted observation.

    Keep the random event ID prefix for append-only audit. The suffix detects
    accidental substitutions on replay. It does not authenticate the verifier.
    """
    values = [
        row.get(k)
        for k in (
            "usage_id",
            "task_id",
            "trace_id",
            "reference_pack_id",
            "knowledge_unit_id",
            "advice_id",
            "episode_id",
            "receipt_id",
            "verdict",
            "evidence_sha256",
        )
    ]
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def _verified(row: dict) -> bool:
    proof, key = row.get("evidence_sha256"), row.get("id")
    return (
        isinstance(proof, str)
        and bool(_SHA256.fullmatch(proof))
        and isinstance(key, str)
        and key.endswith("_" + _binding(row))
    )


def usage_identifier(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and 0 < len(value) <= 240
        and value.strip() == value
        and value != "unknown_unit"
    )


def _aggregate(rows: Sequence[dict]) -> dict[str, dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        unit, usage = row.get("knowledge_unit_id"), row.get("usage_id")
        if usage_identifier(unit) and isinstance(usage, str) and _USAGE.fullmatch(usage):
            groups.setdefault((usage, unit), []).append(row)
    out: dict[str, dict[str, Any]] = {}
    for (_, unit), observations in groups.items():
        for counter in _counters(observations):
            entry = out.setdefault(unit, dict.fromkeys(_AGGREGATE_KEYS, 0))
            entry[counter] += 1
    return out


def _counters(rows: list[dict]) -> Iterator[str]:
    """Count one defensible transition per stage, independent of SQL row order."""
    presentations = [r for r in rows if r.get("verdict") == VERDICT_PRESENTED]
    if not presentations:
        return
    source = presentations[0]
    trace = source.get("trace_id")
    if not (
        usage_identifier(source.get("task_id"))
        and usage_identifier(source.get("reference_pack_id"))
        and isinstance(trace, str)
        and _SHA256.fullmatch(trace)
    ):
        return
    if any(
        r.get(key) != source.get(key)
        for r in rows
        for key in ("task_id", "trace_id", "reference_pack_id")
    ):
        return
    yield "presented_count"
    advised = [r for r in rows if r.get("verdict") == "advised"]
    advice = None
    if advised:
        advice = advised[0].get("advice_id")
        if not usage_identifier(advice) or any(r.get("advice_id") != advice for r in advised):
            return
        yield "advised_count"
    used = [r for r in rows if r.get("verdict") == VERDICT_USED]
    if not used:
        return
    episode = used[0].get("episode_id")
    if not usage_identifier(episode) or any(
        r.get("episode_id") != episode or r.get("advice_id") != advice for r in used
    ):
        return
    yield "used_count"
    outcomes = [r for r in rows if r.get("verdict") in ("outcome_success", "outcome_failure")]
    if not outcomes:
        return
    receipt = outcomes[0].get("receipt_id")
    if not usage_identifier(receipt) or receipt == episode:
        return

    def matches(row: dict) -> bool:
        return (
            row.get("receipt_id") == receipt
            and row.get("episode_id") == episode
            and row.get("advice_id") == advice
        )

    outcome = outcomes[0]["verdict"]
    if any(not matches(r) or r["verdict"] != outcome for r in outcomes):
        return
    yield outcome + "_count"
    conclusions = [
        r
        for r in rows
        if r.get("verdict")
        in (
            VERDICT_USEFUL,
            VERDICT_UNKNOWN,
            VERDICT_STALE,
            VERDICT_INCOMPATIBLE,
            VERDICT_MISLEADING,
        )
    ]
    if not conclusions:
        return
    verdict = conclusions[0]["verdict"]
    proof = conclusions[0].get("evidence_sha256")
    if any(
        not matches(r) or r["verdict"] != verdict or r.get("evidence_sha256") != proof
        for r in conclusions
    ):
        return
    if verdict == VERDICT_USEFUL:
        if outcome != "outcome_success" or not all(map(_verified, conclusions)):
            return
        yield "verified_success_count"
    elif verdict in (VERDICT_INCOMPATIBLE, VERDICT_MISLEADING) and all(map(_verified, conclusions)):
        yield "verified_failure_count"
    yield verdict + "_count"
