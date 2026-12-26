"""Scoped selective-intervention risk accounting (v4 §7.5).

The producer owns the execution and critic evidence. A statistical report is
never an execution permit. In particular a historical decision is a replay,
even if its input was originally collected on hardware.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from rosclaw.contracts.common import fact_digest
from rosclaw.how.rule_efficacy import wilson_interval
from rosclaw_receipts.states import EvidenceDomain

from .decision import InterventionAction, SelectiveInterventionDecision

LEDGER_TABLE = "selective_intervention_ledger"

OUTCOME_PENDING = "pending"
OUTCOME_HELPFUL = "helpful"
OUTCOME_HARMFUL = "harmful"
OUTCOME_NEUTRAL = "neutral"

HARM_RISK_GATE = 0.05
_FINAL = (OUTCOME_HELPFUL, OUTCOME_HARMFUL, OUTCOME_NEUTRAL)
_WRONG = ("wrong_body_apply", "wrong_joint_apply", "wrong_regime_apply")


class SelectiveRiskLedger:
    """Bind each writer and report to an explicit evidence domain."""

    def __init__(
        self, client: Any, *, domain: EvidenceDomain | str, table: str = LEDGER_TABLE
    ) -> None:
        self._client = client
        self._table = table
        self._domain = EvidenceDomain(domain)

    def _locked_row(self, key: str) -> dict | None:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("missing decision id")
        rows = self._client.query(self._table, filters={"id": key}, limit=1)
        return rows[0] if rows and rows[0]["id"] == key else None

    def _update(self, key: str, values: dict) -> None:
        if not self._client.update(self._table, key, values):
            raise RuntimeError("decision update was not persisted")

    def record_decision(
        self,
        decision: SelectiveInterventionDecision,
        *,
        body_id: str | None = None,
        source_ref: str | None = None,
    ) -> str:
        key = decision.decision_id
        if not isinstance(key, str) or not key.strip():
            raise ValueError("missing decision id")
        if self._domain in (EvidenceDomain.HARDWARE, EvidenceDomain.REPLAY) and not all(
            isinstance(v, str) and v.strip() for v in (body_id, source_ref)
        ):
            raise ValueError("decision requires body and source reference")
        identity = {
            "body_id": body_id,
            "source_ref": source_ref,
            "evidence_domain": self._domain.value,
        }
        # to_dict rounds scores for display. Compare the full decision, including
        # the proposed patch, on duplicate delivery.
        digest = fact_digest({**identity, "decision": asdict(decision)})
        row = {
            **identity,
            "id": key,
            "decision_hash": digest,
            "conflict": 0,
            "action": decision.action.value,
            "failure_signature": decision.failure_signature,
            "memory_id": decision.selected_memory_id,
            "regime_label": decision.regime_label,
            "applicability_score": decision.applicability_score,
            "reason_codes": ",".join(decision.reason_codes),
            "outcome": OUTCOME_PENDING,
            **dict.fromkeys(_WRONG, 0),
            "created_at": decision.created_at,
        }
        with self._client.row_transaction():
            if self._client.claim_row(self._table, row):
                return key
            previous = self._locked_row(key)
            if previous and previous.get("evidence_domain") == self._domain:
                if previous.get("decision_hash") == digest:
                    return key
                if previous.get("conflict") == 0:
                    self._update(key, {"conflict": 1})
        raise ValueError("decision identity conflict")

    def record_outcome(
        self,
        decision_id: str,
        outcome: str,
        *,
        wrong_body: bool = False,
        wrong_joint: bool = False,
        wrong_regime: bool = False,
    ) -> bool:
        flags = (wrong_body, wrong_joint, wrong_regime)
        if outcome not in _FINAL or not all(type(flag) is bool for flag in flags):
            raise ValueError("invalid judgment")
        if self._domain == EvidenceDomain.REPLAY:
            return False
        result = {"outcome": outcome, **dict(zip(_WRONG, map(int, flags), strict=True))}
        with self._client.row_transaction():
            row = self._locked_row(decision_id)
            if (
                not row
                or row.get("evidence_domain") != self._domain
                or row.get("action") != InterventionAction.APPLY
                or not row.get("decision_hash")
            ):
                return False
            if row.get("outcome") == OUTCOME_PENDING and row.get("conflict") == 0:
                self._update(decision_id, result)
                return True
            if all(row.get(k) == v for k, v in result.items()):
                return True
            if row.get("conflict") == 0:
                self._update(decision_id, {"conflict": 1})
        # Persist the dispute even when the caller catches this exception.
        raise ValueError("decision outcome conflict")

    def metrics(self, *, limit: int = 100_000) -> dict[str, Any]:
        if type(limit) is not int or limit <= 0:
            raise ValueError("expected a positive metric limit")
        rows = self._client.query(
            self._table, filters={"evidence_domain": self._domain.value}, limit=limit + 1
        )
        truncated = len(rows) > limit
        rows = rows[:limit]
        eligible = len(rows)
        applies = [row for row in rows if row.get("action") == "APPLY"]
        abstains = [row for row in rows if row.get("action") == "ABSTAIN"]
        helpful = [row for row in applies if row.get("outcome") == OUTCOME_HELPFUL]
        harmful = [row for row in applies if row.get("outcome") == OUTCOME_HARMFUL]
        judged = helpful + harmful
        apply_count = len(applies)
        harm_upper = wilson_interval(len(harmful), len(judged))["upper"]
        invalid = sum(
            not row.get("decision_hash")
            or (
                self._domain in (EvidenceDomain.HARDWARE, EvidenceDomain.REPLAY)
                and not all(
                    isinstance(row.get(k), str) and row[k].strip()
                    for k in ("body_id", "source_ref")
                )
            )
            or row.get("conflict") not in (0, 1)
            or row.get("action") not in tuple(InterventionAction)
            or row.get("evidence_domain") != self._domain
            or any(row.get(k) not in (0, 1) for k in _WRONG)
            or row.get("outcome") not in (*_FINAL, OUTCOME_PENDING)
            or (row.get("action") != "APPLY" and row.get("outcome") != OUTCOME_PENDING)
            for row in rows
        )
        return {
            "evidence_domain": self._domain.value,
            "truncated": truncated,
            "unattributed": self._client.count(self._table, {"evidence_domain": None}),
            "conflicts": sum(row.get("conflict") == 1 for row in rows),
            "invalid_rows": invalid,
            "pending_applies": sum(row.get("outcome") == OUTCOME_PENDING for row in applies),
            "eligible": eligible,
            "apply_count": apply_count,
            "suggest_count": sum(1 for row in rows if row.get("action") == "SUGGEST"),
            "escalate_count": sum(1 for row in rows if row.get("action") == "ESCALATE"),
            "coverage": (apply_count / eligible) if eligible else 0.0,
            "abstention_rate": (len(abstains) / eligible) if eligible else 0.0,
            "helpful_apply_precision": (len(helpful) / apply_count) if apply_count else None,
            "selective_harm_risk": (len(harmful) / len(judged)) if judged else None,
            "selective_harm_risk_upper_ci": harm_upper if judged else None,
            **{key: sum(row.get(key) == 1 for row in applies) for key in _WRONG},
            "judged_applies": len(judged),
        }

    def gate_report(self, *, limit: int = 100_000) -> dict[str, Any]:
        """Report only a complete domain cohort. A clean prefix cannot pass."""
        metrics = self.metrics(limit=limit)
        complete = not any(
            metrics[k] for k in ("truncated", "invalid_rows", "conflicts", "pending_applies")
        )
        harm_ok = (
            metrics["selective_harm_risk_upper_ci"] is not None
            and metrics["selective_harm_risk_upper_ci"] <= HARM_RISK_GATE
        )
        wrong_ok = not any(metrics[k] for k in _WRONG)
        return {
            "passed": complete and self._domain != EvidenceDomain.REPLAY and harm_ok and wrong_ok,
            "complete": complete,
            "harm_risk_upper_ci_ok": harm_ok,
            "wrong_apply_zero": wrong_ok,
            "metrics": metrics,
        }
