"""Typed locator and projection for the optional PowerContext receipt plugins."""

from __future__ import annotations

import hashlib
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

from rosclaw.kernel.contracts import AcknowledgementStage, ActionState, EvidenceDomain

SOURCE_TYPE = "rosclaw.physical-receipt"
PROJECTION = f"{SOURCE_TYPE}@1"
FAMILY = "physical-memory"

Identifier = Annotated[
    str, StringConstraints(min_length=1, max_length=160, pattern=r"^[a-zA-Z0-9_.:@/-]+$")
]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class ReceiptLocator(BaseModel):
    """The contributor supplies the identity and expected immutable digest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    body_id: Identifier
    action_id: Identifier
    evidence_domain: EvidenceDomain
    digest_sha256: Digest

    @property
    def source_id(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class HistoricalReceipt(ReceiptLocator):
    """Bounded record shared with a coding agent through PowerContext."""

    schema_version: Literal["rosclaw.physical-receipt-memory.v1"] = (
        "rosclaw.physical-receipt-memory.v1"
    )
    scope_id: Identifier
    evidence_id: Digest
    revision: str = Field(pattern=r"^[1-9][0-9]{0,19}$")
    capability_id: Identifier
    recorded_at: AwareDatetime
    final_state: ActionState
    acknowledgement_stage: AcknowledgementStage
    historical: Literal[True] = True
    usable_for_real_execution: Literal[False] = False

    @classmethod
    def from_history(cls, report: dict) -> HistoricalReceipt:
        receipt, evidence = report["value"], report["evidence"]
        return cls(
            scope_id=evidence["scope_id"],
            body_id=report["body_id"],
            action_id=report["action_id"],
            evidence_domain=report["evidence_domain"],
            digest_sha256=evidence["digest_sha256"],
            evidence_id=evidence["evidence_id"],
            revision=evidence["revision"],
            capability_id=receipt["capability_id"],
            recorded_at=report["recorded_at"],
            final_state=receipt["final_state"],
            acknowledgement_stage=receipt["acknowledgement_stage"],
        )

    def render(self) -> str:
        return (
            f"Historical {self.evidence_domain} action {self.action_id} on {self.body_id}\n"
            f"{self.capability_id}: {self.final_state} ({self.acknowledgement_stage})\n"
            f"Recorded {self.recorded_at.isoformat()}\n"
            f"SeekDB receipt {self.evidence_id}, source revision {self.revision}, "
            f"SHA-256 {self.digest_sha256}"
        )
