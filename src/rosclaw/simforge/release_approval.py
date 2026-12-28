"""Independent reviewer authorization for the simulation Champion Registry."""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from rosclaw.contracts.operator.decision import canonical_json, public_key_from_pem, verify_b64
from rosclaw.simforge.attestation import public_key_fingerprint
from rosclaw.simforge.holdout import SignedHoldoutResult

_DOMAIN = b"ROSCLAW-SIMFORGE-RELEASE-DECISION-V1\x00"


def read_release_text(path: Path) -> str:
    with path.open("rb") as handle:
        payload = handle.read(16_385)
    if len(payload) > 16_384:
        raise ValueError("simulation release key or signature file exceeds 16 KiB")
    return payload.decode("ascii").strip()


@dataclass(frozen=True)
class SimulationReleaseEvidence:
    holdout: SignedHoldoutResult
    validation: dict[str, Any]
    proof: dict[str, Any]
    stress: bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "holdout": self.holdout.to_dict(),
            "validation": self.validation,
            "proof": self.proof,
            "stress_base64": base64.b64encode(self.stress).decode("ascii"),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> SimulationReleaseEvidence:
        if (
            not isinstance(value, dict)
            or value.keys() != {"holdout", "validation", "proof", "stress_base64"}
            or not isinstance(value["validation"], dict)
            or not isinstance(value["proof"], dict)
            or not isinstance(value["stress_base64"], str)
        ):
            raise ValueError("invalid simulation evidence fields")
        return cls(
            holdout=SignedHoldoutResult.from_dict(value["holdout"]),
            validation=value["validation"],
            proof=value["proof"],
            stress=base64.b64decode(value["stress_base64"], validate=True),
        )


@dataclass(frozen=True)
class SimulationReleaseRequest:
    registry_id: str
    operation: str
    runtime_generation: int
    task_id: str
    body_snapshot_hash: str
    environment_hash: str
    current_candidate_hash: str | None
    target_candidate_hash: str
    promotion_hash: str
    reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": "rosclaw.simforge.release_request.v1", **asdict(self)}

    def signing_payload(self) -> bytes:
        return _DOMAIN + canonical_json(self.to_dict())

    def authorize(self, signature: str | None, reviewer_public_key: str) -> dict[str, Any]:
        if not isinstance(signature, str) or len(signature) != 88 or not verify_b64(
            reviewer_public_key, self.signing_payload(), signature
        ):
            raise PermissionError("independent release approval is missing or invalid")
        return {
            "request": self.to_dict(),
            "reviewer_key_fingerprint": public_key_fingerprint(
                public_key_from_pem(reviewer_public_key)
            ),
            "signature_b64": signature,
        }


def release_trust(reviewer_public_key: str, holdout_public_key: str) -> dict[str, str]:
    reviewer = public_key_from_pem(reviewer_public_key)
    reviewer_raw = reviewer.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    holdout_raw = base64.b64decode(holdout_public_key, validate=True)
    if len(holdout_raw) != 32 or base64.b64encode(holdout_raw).decode() != holdout_public_key:
        raise ValueError("invalid pinned holdout public key")
    if reviewer_raw == holdout_raw:
        raise PermissionError("release reviewer and holdout scorer must have different keys")
    return {
        "reviewer_key_fingerprint": public_key_fingerprint(reviewer),
        "holdout_key_fingerprint": public_key_fingerprint(Ed25519PublicKey.from_public_bytes(holdout_raw)),
    }

