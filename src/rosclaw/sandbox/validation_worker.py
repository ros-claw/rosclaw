"""Process entry point for the built-in local evidence checkers."""

from __future__ import annotations

import hashlib
import json
import signal
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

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


def main() -> int:
    _limit_resources()
    # Isolated Python ignores the parent environment and cannot import from
    # the staging directory. Include the exact Core that started this file.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from rosclaw.sandbox.validation import CheckResult, ValidationRequest, _check_lean

    header = sys.stdin.buffer.readline(MAX_REQUEST_BYTES + 1)
    if not header.endswith(b"\n"):
        return 1
    request_bytes = header[:-1]
    request = ValidationRequest.model_validate_json(request_bytes)
    checker: Callable[[bytes, dict, str], CheckResult]
    if request.evidence_kind == "REPLAY_ANALYSIS":
        from rosclaw.sandbox.replay_analysis import MAX_RECORDING_BYTES, check_recording

        limit, checker = MAX_RECORDING_BYTES, check_recording
    elif request.evidence_kind == "FORMAL_PROOF":
        limit, checker = 4096, _check_lean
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
