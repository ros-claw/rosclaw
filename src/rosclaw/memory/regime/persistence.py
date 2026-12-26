"""Persistence for applicability envelopes and regime records (v4 §4/§5).

Two tables on the knowledge store:

* ``memory_applicability`` — envelopes, one row per (memory, regime-set,
  semantics).  Evidence counters update via read-modify-write; confidence
  is the Wilson lower bound of the success rate (same estimator as HOW
  rule efficacy — one statistics convention across the codebase).
* ``regime_history`` — point-in-time OperatingRegime snapshots + confirmed
  transitions, so `rosclaw regime replay` and later calibration can audit
  what the robot believed its working condition was.
"""

from __future__ import annotations

import time
from typing import Any

from rosclaw.how.rule_efficacy import wilson_lower_bound

from .envelope import APPLICABILITY_TABLE, BUILDER_TAG, UNSCOPED_BACKFILL, ApplicabilityEnvelope

REGIME_HISTORY_TABLE = "regime_history"


class IncompleteApplicabilityEvidenceError(ValueError):
    """A missing constraint or veto could change the decision."""


class ApplicabilityStore:
    """CRUD + evidence accumulation for memory_applicability rows."""

    def __init__(self, client: Any, *, table: str = APPLICABILITY_TABLE) -> None:
        self._client = client
        self._table = table

    def upsert(self, envelope: ApplicabilityEnvelope) -> str:
        """Create or replay an envelope. A changed scope needs a new identity."""
        with self._client.row_transaction():
            self._claim(envelope)
        return envelope.envelope_id

    def _claim(self, envelope: ApplicabilityEnvelope) -> None:
        record = envelope.to_record()
        ApplicabilityEnvelope.from_record(record)
        if self._client.claim_row(self._table, record):
            return
        if self._locked(envelope.envelope_id) != envelope:
            raise ValueError("applicability envelope identity conflict")

    def _locked(self, key: str) -> ApplicabilityEnvelope | None:
        rows = self._client.query(self._table, filters={"id": key}, limit=1)
        if not rows or rows[0].get("id") != key:
            return None
        return ApplicabilityEnvelope.from_record(rows[0])

    def _update(self, envelope: ApplicabilityEnvelope, *, observation: bool = False) -> None:
        record = envelope.to_record()
        fields = {
            "evidence_refs", "evidence_count", "success_count", "failure_count", "confidence", "updated_at",
        }
        if observation:
            fields.add("required_features")
            fields.update(k for k in record if k.endswith(("_min", "_max")))
        updates = {k: value for k, value in record.items() if k in fields}
        if not self._client.update(self._table, envelope.envelope_id, updates):
            raise ValueError("applicability envelope disappeared")

    def for_memory(self, memory_id: str) -> list[ApplicabilityEnvelope]:
        rows = self._client.query(self._table, filters={"memory_id": memory_id}, limit=1001)
        if len(rows) > 1000 or any(row.get("memory_id") != memory_id for row in rows):
            raise IncompleteApplicabilityEvidenceError("incomplete or misattributed envelope set")
        try:
            envelopes = [ApplicabilityEnvelope.from_record(row) for row in rows]
        except (ValueError, TypeError, OverflowError, RecursionError) as exc:
            raise IncompleteApplicabilityEvidenceError("invalid applicability envelope") from exc

        if any(env.disputed_refs for env in envelopes):
            raise IncompleteApplicabilityEvidenceError("applicability judgment conflict")
        return envelopes

    def query(
        self, filters: dict[str, Any] | None = None, *, limit: int = 1000
    ) -> list[ApplicabilityEnvelope]:
        rows = self._client.query(self._table, filters=filters, limit=limit)
        return [ApplicabilityEnvelope.from_record(row) for row in rows]

    def delete(self, envelope_id: str) -> bool:
        return bool(self._client.delete(self._table, envelope_id))

    def record_outcome(
        self,
        envelope_id: str,
        *,
        success: bool,
        evidence_ref: str,
    ) -> ApplicabilityEnvelope | None:
        """Fold one real execution outcome into an envelope's evidence.

        Only outcomes whose patch was actually applied and judged by the
        critic should reach this method (v4 §9). The caller verifies execution
        and provides a stable, source-scoped reference per judged application.
        Identical replays are inert. Disputes block use until reviewed.
        """
        if (
            type(success) is not bool
            or not isinstance(evidence_ref, str)
            or not evidence_ref or evidence_ref != evidence_ref.strip()
        ):
            raise ValueError("expected a boolean judgment and stable evidence reference")
        with self._client.row_transaction():
            envelope = self._locked(envelope_id)
            if envelope is None:
                return None
            if envelope.reason in (BUILDER_TAG, UNSCOPED_BACKFILL):
                raise ValueError("session observations cannot accept execution judgments")
            if envelope.disputed_refs:
                raise ValueError("applicability judgment conflict")
            if evidence_ref in envelope.judgments:
                if envelope.judgments[evidence_ref] is success:
                    return envelope
                envelope.disputed_refs.append(evidence_ref)
            elif evidence_ref in envelope.evidence_refs:
                raise ValueError("reference already present without a per-execution judgment")
            else:
                envelope.evidence_count += 1
                envelope.success_count += int(success)
                envelope.failure_count += int(not success)
                envelope.judgments[evidence_ref] = success
                envelope.evidence_refs.append(evidence_ref)
                envelope.confidence = round(
                    wilson_lower_bound(envelope.success_count, envelope.evidence_count), 4
                )
            envelope.updated_at = time.time()
            self._update(envelope)
        # Commit the dispute before reporting the conflict to the caller.
        if envelope.disputed_refs:
            raise ValueError("applicability judgment conflict")
        return envelope


class RegimeHistoryStore:
    """Append-only regime snapshots and transitions."""

    def __init__(self, client: Any, *, table: str = REGIME_HISTORY_TABLE) -> None:
        self._client = client
        self._table = table

    def append_snapshot(self, regime: Any) -> str:
        record = {
            "id": regime.regime_id,
            "row_kind": "snapshot",
            **regime.to_dict(),
        }
        if not isinstance(regime.regime_id, str) or not regime.regime_id.strip():
            raise ValueError("missing regime id")
        stored = _flatten(record)
        with self._client.row_transaction():
            if not self._client.claim_row(self._table, stored):
                rows = self._client.query(self._table, {"id": regime.regime_id}, limit=1)
                # SeekDB decodes array cells while fixture stores retain JSON.
                existing = _flatten(rows[0]) if rows else {}
                if any(existing.get(k) != v for k, v in stored.items()):
                    raise ValueError("regime snapshot identity conflict")
        return regime.regime_id

    def append_transition(self, transition: Any, *, robot_id: str, body_id: str) -> str:
        import uuid

        record = {
            "id": f"trans_{uuid.uuid4().hex[:16]}",
            "row_kind": "transition",
            "robot_id": robot_id,
            "body_id": body_id,
            **transition.to_dict(),
        }
        self._client.insert(self._table, _flatten(record))
        return str(record["id"])

    def transitions(self, *, robot_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        filters: dict[str, Any] = {"row_kind": "transition"}
        if robot_id:
            filters["robot_id"] = robot_id
        return self._client.query(self._table, filters=filters, limit=limit)

    def snapshots(self, *, body_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        filters: dict[str, Any] = {"row_kind": "snapshot"}
        if body_id:
            filters["body_id"] = body_id
        return self._client.query(self._table, filters=filters, limit=limit)


def _flatten(record: dict[str, Any]) -> dict[str, Any]:
    """Knowledge-store cells must be JSON primitives."""
    import json

    flat: dict[str, Any] = {}
    for key, value in record.items():
        if value is None or isinstance(value, (str, int, float, bool)):
            flat[key] = value
        else:
            flat[key] = json.dumps(value, ensure_ascii=False)
    return flat
