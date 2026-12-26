"""Typed locator and projection for the optional PowerContext receipt plugins."""

from __future__ import annotations

import hashlib
import re
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints
from pymysql import Error as SQLError

from rosclaw.kernel.contracts import AcknowledgementStage, ActionState, EvidenceDomain

SOURCE_TYPE = "rosclaw.physical-receipt"
PROJECTION = f"{SOURCE_TYPE}@1"
FAMILY = "physical-memory"

Identifier = Annotated[
    str, StringConstraints(min_length=1, max_length=160, pattern=r"^[a-zA-Z0-9_.:@/-]+$")
]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


def validate_powercontext_scope(scope: str) -> None:
    """Use the same single URL segment on both sides of receipt delivery."""
    if not isinstance(scope, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", scope):
        raise ValueError("Invalid PowerContext scope ID")


class ReceiptLocator(BaseModel):
    """The contributor supplies the identity and expected immutable digest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    body_id: Identifier
    action_id: Identifier
    evidence_domain: EvidenceDomain
    digest_sha256: Digest

    def source_position(self, record: object, scope: str, *, require_capture: bool) -> int:
        """Check the exact Source returned by delivery or a scoped viewer."""
        if not isinstance(record, dict):
            raise ValueError("Invalid receipt Source")
        key = self.source_id
        position = record.get("position")
        body = record.get("content")
        if (
            record.get("scope_id") != scope
            or record.get("source_type") != SOURCE_TYPE
            or record.get("source_id") != key
            or type(position) is not int
            or position < 1
            or not isinstance(body, dict)
        ):
            raise ValueError("Invalid receipt Source identity")
        payload = body.get("payload")
        locator = self.model_dump(mode="json", include=set(ReceiptLocator.model_fields))
        if not isinstance(payload, dict) or payload.get("locator") != locator:
            raise ValueError("Invalid receipt locator")
        # The viewer requires full persisted provenance. A compact submission
        # acknowledgement may omit metadata, but never contradict it.
        identity = {"name": key, "definition_version": "1", "materialization": "captured"}
        projection = [{"key": {"name": SOURCE_TYPE, "version": "1"}, "value": locator}]
        for data, expected in (
            (body, {**identity, "source_type": SOURCE_TYPE, "projections": projection}),
            (payload, identity),
        ):
            for field, value in expected.items():
                if (require_capture or field in data) and data.get(field) != value:
                    raise ValueError("Invalid receipt Source content")
        return position

    @property
    def source_id(self) -> str:
        # A HistoricalReceipt adds revision metadata to the same four-field locator.
        data = self.model_dump_json(include=set(ReceiptLocator.model_fields))
        return hashlib.sha256(data.encode()).hexdigest()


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

    @property
    def artifact_id(self) -> str:
        """PowerContext 1.6 stable_id for the physical-memory family."""
        return hashlib.sha256(f"{FAMILY}\0{self.evidence_id}\0".encode()).hexdigest()

    @property
    def direct_lineage(self) -> dict:
        return {
            "sources": [{"source_type": SOURCE_TYPE, "source_id": self.source_id}],
            "artifacts": [],
        }

    def render(self) -> str:
        return (
            f"Historical {self.evidence_domain} action {self.action_id} on {self.body_id}\n"
            f"{self.capability_id}: {self.final_state} ({self.acknowledgement_stage})\n"
            f"Recorded {self.recorded_at.isoformat()}\n"
            f"SeekDB receipt {self.evidence_id}, source revision {self.revision}, "
            f"SHA-256 {self.digest_sha256}"
        )


class ReceiptStoreUnavailableError(RuntimeError):
    """The physical history connection failed or has yet to be configured."""


def read_confirmed_receipt(
    scope: str, url: str, locator: ReceiptLocator
) -> HistoricalReceipt | None:
    """Resolve a locator through the exact history facade with bounded SQL I/O."""
    from rosclaw.memory.runtime_retrieval import build_retrieval_facade
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    if not scope or not url:
        raise ReceiptStoreUnavailableError("The physical receipt store is unavailable")
    store = None
    try:
        store = SeekDBSQLStore(url, pool_size=1, connect_timeout=2, read_timeout=2)
        report = build_retrieval_facade().retrieve_action_receipt(
            store,
            trusted_scope_id=scope,
            body_id=locator.body_id,
            action_id=locator.action_id,
            evidence_domain=locator.evidence_domain,
        )
    except (SQLError, OSError, ValueError):
        raise ReceiptStoreUnavailableError("The physical receipt store is unavailable") from None
    finally:
        if store is not None:
            store.disconnect()
    if report["status"] != "FOUND" or report["evidence"]["digest_sha256"] != locator.digest_sha256:
        return None
    try:
        return HistoricalReceipt.from_history(report)
    except (KeyError, ValueError):
        return None
