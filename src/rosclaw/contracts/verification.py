"""Versioned contracts for independent preflight verification claims."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from rosclaw.contracts.common import canonical_json

MAX_PREFLIGHT_CLAIMS = 8


Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Identifier = Annotated[
    str, StringConstraints(min_length=1, max_length=160, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:@/-]*$")
]


class _VerificationProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    property_id: Identifier
    evidence_kind: Literal[
        "PHYSICS_ROLLOUT", "FORMAL_PROOF", "STATIC_CHECK", "NUMERIC_CHECK", "REPLAY_ANALYSIS"
    ]
    backend_id: Identifier
    backend_version: Identifier
    toolchain_digest: Digest
    assumption_digest: Digest
    world_digest: Digest

    def profile(self) -> dict[str, Any]:
        return self.model_dump(include=set(_VerificationProfile.model_fields))


class VerificationRequirement(_VerificationProfile):
    """A required claim and verifier pinned by a signed Robot Pack capability."""

    verifier_public_key: Digest
    max_age_seconds: int = Field(ge=1, le=86_400)


class VerificationClaim(_VerificationProfile):
    """One independently qualified property linked to a validation request and result."""

    schema_version: Literal["rosclaw.preflight-verification.v1"]
    subject_digest: Digest
    request_digest: Digest
    result_digest: Digest
    issued_at: int = Field(ge=0, le=253402300799)
    expires_at: int = Field(ge=0, le=253402300799)
    verdict: Literal["PASS", "FAIL", "UNKNOWN", "UNSUPPORTED", "ERROR", "TIMEOUT", "CANCELLED"]

    def signing_bytes(self) -> bytes:
        return b"ROSCLAW-PREFLIGHT-VERIFICATION-V1\x00" + canonical_json(self.model_dump()).encode(
            "utf-8"
        )


class SignedVerificationEvidence(BaseModel):
    """A detached Ed25519 signature over a strict verification claim."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    claim: VerificationClaim
    signature: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{128}$")]
