"""Verification evidence for explicit, local, bounded Sandbox requests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from rosclaw import __version__
from rosclaw.contracts.common import canonical_json

Identifier = Annotated[
    str, StringConstraints(min_length=1, max_length=160, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:@/-]*$")
]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Verdict = Literal["PASS", "FAIL", "UNKNOWN", "UNSUPPORTED", "ERROR", "TIMEOUT", "CANCELLED"]


class ValidationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal["rosclaw.validation-request.v1"]
    request_id: Identifier
    scope_id: Identifier
    backend_id: Identifier
    backend_version: Identifier
    evidence_kind: Literal[
        "REPLAY_ANALYSIS",
        "PHYSICS_ROLLOUT",
        "FORMAL_PROOF",
        "STATIC_CHECK",
        "NUMERIC_CHECK",
        "HIL_TEST",
    ]
    subject_digest: Digest
    assumption_digest: Digest
    property_ids: list[Identifier] = Field(min_length=1, max_length=32)
    details: dict

    @field_validator("property_ids")
    @classmethod
    def unique_properties(cls, ids: list[str]) -> list[str]:
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate validation property")
        return ids


@dataclass(frozen=True)
class CheckResult:
    verdict: Verdict
    reason: str
    details: dict = field(default_factory=dict)
    toolchain_digest: str | None = None
    applicability: str | None = None


def validate(request: ValidationRequest, artifact: Path) -> dict:
    started_at = datetime.now(UTC)
    request_digest = hashlib.sha256(canonical_json(request.model_dump()).encode()).hexdigest()
    scope_domain, result = _check(request, artifact)
    evidence = []
    if scope_domain is not None:
        evidence.append(
            {
                "scope_id": request.scope_id,
                "evidence_id": f"{request.backend_id}-{request.subject_digest[:16]}",
                "revision": request.backend_version,
                "domain": scope_domain,
                "digest_sha256": request.subject_digest,
                "ref": artifact.absolute().as_uri(),
            }
        )
    return {
        "schema_version": "rosclaw.validation-result.v1",
        "validation_id": f"validation-{request_digest}",
        "request_id": request.request_id,
        "request_digest": request_digest,
        "scope_id": request.scope_id,
        "backend_id": request.backend_id,
        "backend_version": request.backend_version,
        "toolchain_digest": result.toolchain_digest,
        "evidence_kind": request.evidence_kind,
        "verdict": result.verdict,
        "properties": [
            {"property_id": prop, "verdict": result.verdict, "reason": result.reason}
            for prop in request.property_ids
        ],
        "assumption_digest": request.assumption_digest,
        "applicability": result.applicability,
        "started_at": started_at.isoformat(),
        "ended_at": datetime.now(UTC).isoformat(),
        "provenance": {
            "producer_id": f"rosclaw-{__version__}",
            # Execution here means the checker ran on the named evidence kind.
            "execution_observed": result.toolchain_digest is not None,
            "trust_state": "verified-by-independent-checker"
            if result.verdict == "PASS"
            else "untrusted-candidate",
        },
        "evidence": evidence,
        "details": result.details,
        "usable_for_real_execution": False,
    }


def _check(request: ValidationRequest, artifact: Path) -> tuple[str | None, CheckResult]:
    if request.evidence_kind == "REPLAY_ANALYSIS":
        from rosclaw.sandbox.replay_analysis import MAX_RECORDING_BYTES, PROPERTY, check_recording

        backend = ("mcap", "1.0", PROPERTY, "REPLAY", MAX_RECORDING_BYTES)
        checker = check_recording
    elif request.evidence_kind == "FORMAL_PROOF":
        backend = ("lean", "4.19.0", "control.nat_clamp.upper_bound", "FORMAL", 4096)
        checker = _check_lean
    else:
        return None, CheckResult("UNSUPPORTED", "VALIDATION_KIND_UNSUPPORTED")
    backend_id, version, property_id, domain, size_limit = backend
    if (request.backend_id, request.backend_version) != (backend_id, version):
        return None, CheckResult("UNSUPPORTED", "VALIDATION_BACKEND_UNSUPPORTED")
    if request.property_ids != [property_id]:
        return None, CheckResult("UNSUPPORTED", "VALIDATION_PROPERTY_UNSUPPORTED")
    try:
        content = _read_regular_file(artifact, size_limit)
    except (OSError, ValueError):
        return None, CheckResult("FAIL", "VALIDATION_ARTIFACT_INVALID")
    if hashlib.sha256(content).hexdigest() != request.subject_digest:
        return None, CheckResult("FAIL", "SUBJECT_DIGEST_MISMATCH")
    return domain, checker(content, request.details, request.assumption_digest)


def _check_lean(content: bytes, details: dict, assumption_digest: str) -> CheckResult:
    from rosclaw.sandbox.backends.registry import SandboxPluginError, load_packaged_plugin

    try:
        checker = load_packaged_plugin("lean", "rosclaw_sandbox_lean:check_proof")
    except SandboxPluginError as exc:
        return CheckResult("UNSUPPORTED", exc.code)
    if not callable(checker):
        return CheckResult("ERROR", "PLUGIN_INCOMPATIBLE")
    result = checker(content, details, assumption_digest)
    if not isinstance(result, CheckResult):
        return CheckResult("ERROR", "PLUGIN_INCOMPATIBLE")
    return result


def _read_regular_file(path: Path, limit: int) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError("Expected a bounded regular file")
        data = source.read(limit + 1)
        if len(data) > limit:
            raise ValueError("File exceeds byte budget")
        return data


def dispatch_validation_argv(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="rosclaw sandbox validate-evidence")
    parser.add_argument("request", type=Path)
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args(argv)
    try:
        request = ValidationRequest.model_validate_json(_read_regular_file(args.request, 65536))
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": "VALIDATION_REQUEST_INVALID", "message": str(exc)}))
        return 2
    result = validate(request, args.artifact)
    print(json.dumps(result, indent=2))
    return 0 if result["verdict"] == "PASS" else 1
