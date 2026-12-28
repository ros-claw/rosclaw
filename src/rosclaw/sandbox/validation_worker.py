"""Process entry point for the built-in local evidence checkers."""

from __future__ import annotations

import hashlib
import json
import signal
import sys
from collections.abc import Callable
from dataclasses import asdict, replace
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rosclaw.sandbox.validation import CheckResult

MAX_REQUEST_BYTES = 64 * 1024
MAX_RESULT_BYTES = 128 * 1024
MAX_WORKER_SECONDS = 30


def _limit_resources() -> None:
    import resource

    # Retain a wall limit even if the caller dies before reaping the worker.
    signal.alarm(MAX_WORKER_SECONDS)
    # Darwin's address-space size includes the shared system library mapping.
    memory_limit = resource.RLIMIT_DATA if sys.platform == "darwin" else resource.RLIMIT_AS
    for name, limit in (
        (memory_limit, 2 * 1024**3),
        (resource.RLIMIT_CPU, 15),
        (resource.RLIMIT_FSIZE, MAX_RESULT_BYTES),
        (resource.RLIMIT_NOFILE, 128),
        (resource.RLIMIT_CORE, 0),
    ):
        _, hard = resource.getrlimit(name)
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        resource.setrlimit(name, (limit, limit))


def _check_physics(content: bytes, details: dict, assumption_digest: str) -> CheckResult:
    from rosclaw.sandbox.backends.fingerprints import canonical_hash
    from rosclaw.sandbox.backends.registry import create_trajectory_backend
    from rosclaw.sandbox.physics_validation import APPLICABILITY, PhysicsScenario, toolchain_digest
    from rosclaw.sandbox.sandbox_api import Sandbox
    from rosclaw.sandbox.validation import CheckResult
    from rosclaw.utils.files import parse_json_object

    if details:
        return CheckResult("FAIL", "PHYSICS_OPTIONS_INVALID")
    try:
        scenario = PhysicsScenario.model_validate(parse_json_object(content))
    except (ValueError, RecursionError):
        return CheckResult("FAIL", "PHYSICS_SCENARIO_INVALID")
    if reason := scenario.check_assumptions(assumption_digest):
        return CheckResult("FAIL", reason)

    sandbox = Sandbox.create(scenario.robot_id, scenario.world_id)
    try:
        if not sandbox.has_physics:
            code = sandbox.load_error_code
            if code == "PHYSICS_UNAVAILABLE":
                return CheckResult("FAIL", "MODEL_UNAVAILABLE")
            if code == "PLUGIN_MISSING":
                return CheckResult("UNSUPPORTED", code, {"install": "rosclaw-sandbox-mujoco"})
            return CheckResult("UNSUPPORTED", code)
        manifest = sandbox.resource_manifest()
        if manifest["model_digest"] != f"sha256:{scenario.model_digest}":
            return CheckResult("FAIL", "MODEL_DIGEST_MISMATCH")
        if manifest["mesh_digests"].get("assets") != f"sha256:{scenario.mesh_digest}":
            return CheckResult("FAIL", "MESH_DIGEST_MISMATCH")
        if canonical_hash(sandbox.world_metadata) != f"sha256:{scenario.world_digest}":
            return CheckResult("FAIL", "WORLD_DIGEST_MISMATCH")
        request = scenario.rollout_request()
        backend = create_trajectory_backend(sandbox)
        compiled = backend.compile(request.scenario)
        try:
            digest = toolchain_digest(compiled.backend_fingerprint, scenario.mesh_digest)
        except (PackageNotFoundError, ValueError):
            return CheckResult("UNSUPPORTED", "PHYSICS_TOOLCHAIN_VERSION_MISMATCH")
        with TemporaryDirectory(prefix="rosclaw-rollout-") as work:
            receipt = backend.rollout(replace(request, artifact_dir=Path(work)))
            if not receipt.physics_executed:
                return CheckResult("FAIL", receipt.reason, {"rollout": receipt.to_dict()})
            checker = Sandbox.create(scenario.robot_id, scenario.world_id)
            try:
                report = create_trajectory_backend(checker).replay(receipt, strict=True)
            finally:
                checker.close()
            payload = receipt.to_dict()
            # Include the checked hashes while keeping worker-private paths out of public evidence.
            payload["artifacts"] = []
            evidence = {"rollout": payload, "mesh_digest": scenario.mesh_digest}
            if not report.verified:
                return CheckResult(
                    "ERROR", "PHYSICS_REPLAY_MISMATCH", evidence, digest, APPLICABILITY
                )
            return CheckResult(
                "PASS" if receipt.is_safe else "FAIL",
                receipt.reason,
                evidence,
                digest,
                APPLICABILITY,
            )
    finally:
        sandbox.close()


def main() -> int:
    _limit_resources()
    # Isolated Python ignores the parent environment and cannot import from
    # the staging directory. Include the exact Core that started this file.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from rosclaw.sandbox.validation import ValidationRequest, _check_lean
    from rosclaw.utils.files import parse_json_object

    header = sys.stdin.buffer.readline(MAX_REQUEST_BYTES + 1)
    if not header.endswith(b"\n"):
        return 1
    request_bytes = header[:-1]
    request = ValidationRequest.model_validate(parse_json_object(request_bytes))
    checker: Callable[[bytes, dict, str], CheckResult]
    if request.evidence_kind == "REPLAY_ANALYSIS":
        from rosclaw.sandbox.replay_analysis import MAX_RECORDING_BYTES, check_recording

        limit, checker = MAX_RECORDING_BYTES, check_recording
    elif request.evidence_kind == "FORMAL_PROOF":
        limit, checker = 4096, _check_lean
    elif request.evidence_kind == "PHYSICS_ROLLOUT":
        from rosclaw.sandbox.physics_validation import MAX_SCENARIO_BYTES

        limit, checker = MAX_SCENARIO_BYTES, _check_physics
    else:
        return 1
    content = sys.stdin.buffer.read(limit + 1)
    subject_digest = hashlib.sha256(content).hexdigest()
    if len(content) > limit or subject_digest != request.subject_digest:
        return 1
    result = checker(content, request.details, request.assumption_digest)
    data = json.dumps(
        {
            "request_digest": hashlib.sha256(request_bytes).hexdigest(),
            "subject_digest": subject_digest,
            **asdict(result),
        },
        ensure_ascii=False,
        allow_nan=False,
    ).encode()
    if len(data) > MAX_RESULT_BYTES:
        return 1
    sys.stdout.buffer.write(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
