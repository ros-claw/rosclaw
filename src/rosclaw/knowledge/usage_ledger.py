"""Observation ledger. Historical unbound rows remain available in the raw store."""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import Sequence
from typing import Any

logger = logging.getLogger("rosclaw.knowledge.usage_ledger")

TABLE = "knowledge_usage_events"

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
    ) -> str | None:
        """Append one usage event; returns the event id, None on failure."""
        try:
            event_id = f"use_{uuid.uuid4().hex[:16]}"
            written = self._store.insert(
                TABLE,
                {
                    "id": event_id,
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
                    "created_at": time.time(),
                },
            )
            return event_id if written == event_id else None
        except Exception as exc:  # noqa: BLE001 — observation never breaks execution
            logger.info("knowledge usage ledger write failed (non-fatal): %s", type(exc).__name__)
            return None

    def record_batch(
        self, events: Sequence[tuple[str, str]], *, advice: dict[str, str], **binding: Any
    ) -> bool:
        """Commit one host transition. A lost commit reply is unconfirmed."""
        try:
            with self._store.row_transaction():
                for unit, verdict in events:
                    if not self.record(
                        verdict, knowledge_unit_id=unit, advice_id=advice.get(unit), **binding
                    ):
                        raise RuntimeError("usage row not acknowledged")
        except Exception as exc:
            logger.info("knowledge usage transaction unconfirmed (%s)", type(exc).__name__)
            return False
        return True

    # -- read (§32.2 aggregation) -------------------------------------------

    def aggregate(self, knowledge_unit_id: str | None = None) -> dict[str, dict[str, Any]]:
        """Only scoped host observations enter utility statistics."""
        filters = {"knowledge_unit_id": knowledge_unit_id} if knowledge_unit_id else {}
        try:
            rows = self._store.query(TABLE, filters, limit=500_000)
        except Exception as exc:  # noqa: BLE001
            logger.info("knowledge usage aggregate failed: %s", type(exc).__name__)
            return {}
        out: dict[str, dict[str, Any]] = {}
        for row in rows:
            unit = row.get("knowledge_unit_id") or "unknown_unit"
            usage = row.get("usage_id") or ""
            if (
                not isinstance(usage, str)
                or not re.fullmatch(r"usage_[0-9a-f]{32}", usage)
                or unit == "unknown_unit"
                or not row.get("task_id")
            ):
                continue
            entry = out.setdefault(unit, dict.fromkeys(_AGGREGATE_KEYS, 0))
            verdict = row.get("verdict")
            if verdict in ("advised", "outcome_success", "outcome_failure"):
                entry[verdict + "_count"] += 1
            elif verdict == VERDICT_PRESENTED:
                entry["presented_count"] += 1
            elif verdict == VERDICT_USED:
                entry["used_count"] += 1
            elif verdict == VERDICT_USEFUL:
                entry["useful_count"] += 1
                entry["verified_success_count"] += 1
            elif verdict == VERDICT_UNKNOWN:
                entry["unknown_count"] += 1
            elif verdict == VERDICT_INCOMPATIBLE:
                entry["incompatible_count"] += 1
                entry["verified_failure_count"] += 1
            elif verdict == VERDICT_STALE:
                entry["stale_count"] += 1
            elif verdict == VERDICT_MISLEADING:
                entry["misleading_count"] += 1
                entry["verified_failure_count"] += 1
        return out
