"""Typed locator and projection for the optional PowerContext receipt plugins."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import subprocess
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    field_validator,
)

from . import CONTRACT_FILES
from .states import TERMINAL_ACTION_STATES, AcknowledgementStage, ActionState, EvidenceDomain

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

    @field_validator("final_state")
    @classmethod
    def terminal_only(cls, value: ActionState) -> ActionState:
        if value not in TERMINAL_ACTION_STATES:
            raise ValueError("Historical receipt must be terminal")
        return value

    @classmethod
    def from_history(cls, report: dict[str, Any]) -> HistoricalReceipt:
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
    def direct_lineage(self) -> dict[str, list[dict[str, str]]]:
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
            f"SHA-256 {self.digest_sha256}\n"
            f"Source {SOURCE_TYPE}/{self.source_id} (historical only)"
        )


class ReceiptStoreUnavailableError(RuntimeError):
    """The physical history connection failed or has yet to be configured."""


class HistorySelector(BaseModel):
    """An exact capability within one physical collection, without any prompt text."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    body_id: Identifier
    evidence_domain: EvidenceDomain
    capability_id: Identifier


MAX_BATCH = 50
LocatorBatch = Annotated[list[ReceiptLocator], Field(min_length=1, max_length=MAX_BATCH)]
RESULTS = TypeAdapter(list[HistoricalReceipt | None])
_UNAVAILABLE = "The physical receipt store is unavailable"


class ReaderRequest(BaseModel):
    """Bind each read to the plugin contract, even after a reader replacement."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    contract: Digest
    request: LocatorBatch | HistorySelector


def contract_digest(root: Path) -> str:
    """Fingerprint the exact portable modules in export order."""
    digest = hashlib.sha256()
    for name in CONTRACT_FILES:
        digest.update(hashlib.sha256((root / name).read_bytes()).digest())
    return digest.hexdigest()


async def verify_reader(ctx: Any) -> None:
    """Check the deployed reader before PowerContext activates a new plugin snapshot."""
    python = os.environ.get("ROSCLAW_RECEIPT_PYTHON", "")
    error = "No matching ROSClaw receipt reader is available"
    if not os.path.isabs(python):
        raise ReceiptStoreUnavailableError(error)
    try:
        wanted = contract_digest(ctx.plugin_dir / "rosclaw_receipts")
        if wanted != contract_digest(Path(__file__).parent):
            raise ReceiptStoreUnavailableError(error)
        result = await asyncio.to_thread(
            subprocess.run,
            [python, "-I", "-B", "-m", "rosclaw.memory.physical_receipt", "--contract-digest"],
            env={},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=4,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        raise ReceiptStoreUnavailableError(error) from None
    if result.stdout != (wanted + "\n").encode():
        raise ReceiptStoreUnavailableError(error)


def _read_core(
    scope: str, url: str, request: list[ReceiptLocator] | HistorySelector, *, interactive: bool
) -> list[HistoricalReceipt | None]:
    """Use one bounded Core reader per batch, even for a single Source.

    Only the deployment chooses the interpreter and credentials. Never inherit
    the host's token, other plugin paths or Python startup configuration.
    """
    python = os.environ.get("ROSCLAW_RECEIPT_PYTHON", "")
    count = len(request) if isinstance(request, list) else 1
    if not os.path.isabs(python) or not scope or not url or not 1 <= count <= MAX_BATCH:
        raise ReceiptStoreUnavailableError(_UNAVAILABLE)
    try:
        message = ReaderRequest(contract=contract_digest(Path(__file__).parent), request=request)
        result = subprocess.run(
            [python, "-I", "-B", "-m", "rosclaw.memory.physical_receipt"],
            env={"ROSCLAW_MEMORY_SCOPE": scope, "ROSCLAW_MEMORY_SEEKDB_URL": url},
            input=message.model_dump_json().encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=3 if interactive else min(8 + count * 2, 50),
            check=True,
        )
        if len(result.stdout) > 2048 * count:
            raise ReceiptStoreUnavailableError(_UNAVAILABLE)
        receipts = RESULTS.validate_json(result.stdout)
        if len(receipts) != count or any(r is not None and r.scope_id != scope for r in receipts):
            raise ReceiptStoreUnavailableError(_UNAVAILABLE)
        return receipts
    except (OSError, ValueError, subprocess.SubprocessError):
        raise ReceiptStoreUnavailableError(_UNAVAILABLE) from None


def read_confirmed_receipts(
    scope: str, url: str, locators: list[ReceiptLocator], *, interactive: bool = False
) -> list[HistoricalReceipt | None]:
    """Share one reader. Interactive searches use the history deadline, even for a batch."""
    receipts = _read_core(scope, url, locators, interactive=interactive)
    for locator, receipt in zip(locators, receipts, strict=True):
        if receipt is not None and receipt.source_id != locator.source_id:
            raise ReceiptStoreUnavailableError(_UNAVAILABLE)
    return receipts


def read_latest_receipt(
    scope: str, url: str, selector: HistorySelector
) -> HistoricalReceipt | None:
    (receipt,) = _read_core(scope, url, selector, interactive=True)
    if receipt is not None and (
        receipt.body_id != selector.body_id
        or receipt.evidence_domain != selector.evidence_domain
        or receipt.capability_id != selector.capability_id
    ):
        raise ReceiptStoreUnavailableError(_UNAVAILABLE)
    return receipt
