"""Check trusted validation claims locally before REAL executor dispatch."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from rosclaw.contracts.verification import MAX_PREFLIGHT_CLAIMS, VerificationRequirement
from rosclaw.kernel.contracts import utc_now

if TYPE_CHECKING:
    from rosclaw.kernel.contracts import ActionEnvelope


@dataclass(frozen=True)
class PreflightWindow:
    """A local upper bound on starting a verified action. Never grants authority."""

    issued_at: int
    expires_at: int
    expires_monotonic: float

    @classmethod
    def capture(cls, action: ActionEnvelope) -> PreflightWindow | None:
        proofs = action.verification_evidence
        if not proofs:
            return None
        issued = max(proof.claim.issued_at for proof in proofs)
        expires = min(proof.claim.expires_at for proof in proofs)
        start = monotonic()
        now = utc_now().timestamp()
        # Freeze the remaining lifetime once. A wall-clock correction cannot
        # extend it, including time spent waiting for a resource or ledger.
        return cls(issued, expires, start + (expires - now) if issued <= now else start)

    def deadline(self) -> float:
        start = monotonic()
        now = utc_now().timestamp()
        if start >= self.expires_monotonic or not self.issued_at <= now < self.expires_at:
            return 0.0
        return min(self.expires_monotonic, start + (self.expires_at - now))

    def stale(self) -> bool:
        return self.deadline() <= monotonic()


STALE_EVIDENCE = (
    "PREFLIGHT_EVIDENCE_STALE",
    "Verification evidence is no longer current. No executor was dispatched.",
)


def verification_subject_digest(
    action: ActionEnvelope, *, pack_manifest_digest: str, calibration_digest: str
) -> str:
    """Bind one action ID, its physical intent and the configured Body/Pack revisions."""
    subject = {
        "schema_version": "rosclaw.preflight-subject.v1",
        "action_id": action.action_id,
        "intent": action.physical_intent(),
        "pack_manifest_digest": pack_manifest_digest,
        "calibration_digest": calibration_digest,
    }
    encoded = json.dumps(
        subject, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class PreflightEvidenceGuard:
    """Deterministic checks with no verifier process, network or artifacts on the dispatch path."""

    def __init__(
        self,
        requirements: tuple[VerificationRequirement, ...],
        *,
        body_id: str,
        body_snapshot_hash: str,
        pack_manifest_digest: str,
        calibration_digest: str,
    ) -> None:
        self.requirements = {
            req.property_id: (
                req,
                Ed25519PublicKey.from_public_bytes(bytes.fromhex(req.verifier_public_key)),
            )
            for req in requirements
        }
        if not 1 <= len(requirements) <= MAX_PREFLIGHT_CLAIMS or len(self.requirements) != len(
            requirements
        ):
            raise ValueError("Preflight policy requires bounded, unique properties")
        self.body_id = body_id
        self.body_snapshot_hash = body_snapshot_hash
        self.pack_manifest_digest = pack_manifest_digest
        self.calibration_digest = calibration_digest

    def check(self, action: ActionEnvelope) -> tuple[str, str] | dict[str, str]:
        """Return a rejection or the checked property-to-result digest mapping."""
        if (action.body_id, action.body_snapshot_hash) != (self.body_id, self.body_snapshot_hash):
            return (
                "PREFLIGHT_EVIDENCE_SUBJECT_MISMATCH",
                "Action does not match the configured preflight Body snapshot.",
            )
        proofs = {proof.claim.property_id: proof for proof in action.verification_evidence}
        if (
            len(proofs) != len(action.verification_evidence)
            or proofs.keys() != self.requirements.keys()
        ):
            return (
                "PREFLIGHT_EVIDENCE_REQUIRED",
                "Supply exactly one independently signed verification result for each of: "
                + ", ".join(sorted(self.requirements)),
            )
        subject = verification_subject_digest(
            action,
            pack_manifest_digest=self.pack_manifest_digest,
            calibration_digest=self.calibration_digest,
        )
        now = utc_now().timestamp()
        checked = {}
        for property_id, (requirement, verifier) in self.requirements.items():
            proof = proofs[property_id]
            claim = proof.claim
            try:
                verifier.verify(bytes.fromhex(proof.signature), claim.signing_bytes())
            except (InvalidSignature, ValueError):
                return (
                    "PREFLIGHT_EVIDENCE_UNTRUSTED",
                    f"Invalid verifier signature for {property_id}.",
                )
            if claim.subject_digest != subject:
                return (
                    "PREFLIGHT_EVIDENCE_SUBJECT_MISMATCH",
                    f"Verification for {property_id} does not cover this exact action and Body.",
                )
            if claim.profile() != requirement.profile():
                return (
                    "PREFLIGHT_EVIDENCE_MISMATCH",
                    f"Verification kind, backend, toolchain, assumptions or world differ for {property_id}.",
                )
            if claim.verdict != "PASS":
                return (
                    "PREFLIGHT_EVIDENCE_NOT_PASS",
                    f"Verification for {property_id} did not pass.",
                )
            if not (
                claim.issued_at <= now < claim.expires_at
                and claim.expires_at - claim.issued_at <= requirement.max_age_seconds
            ):
                return "PREFLIGHT_EVIDENCE_STALE", f"Verification for {property_id} is out of date."
            checked[property_id] = claim.result_digest
        return checked
