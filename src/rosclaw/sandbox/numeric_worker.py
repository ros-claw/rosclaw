"""Standard-library worker for verifier ABI v1. Started inside Bubblewrap."""

from __future__ import annotations

import hashlib
import json
import resource
import signal
import sys
from pathlib import Path


# A successful preflight confirms that the child started inside Bubblewrap.
# The host has already selected the interpreter and bounded the invocation.
def main() -> None:
    if sys.argv[1:] == ["--probe"]:
        print("isolated-worker-ready")
        return
    signal.alarm(30)
    for kind, cap in (
        (resource.RLIMIT_AS, 2 * 1024**3),
        (resource.RLIMIT_CPU, 15),
        (resource.RLIMIT_FSIZE, 128 * 1024),
        (resource.RLIMIT_NOFILE, 128),
        (resource.RLIMIT_CORE, 0),
    ):
        _, hard = resource.getrlimit(kind)
        limit = min(cap, hard) if hard != resource.RLIM_INFINITY else cap
        resource.setrlimit(kind, (limit, limit))

    source = Path("/verification/plugin.py").read_bytes()
    target, source_digest = sys.argv[1:]
    if hashlib.sha256(source).hexdigest() != source_digest:
        raise ValueError("Staged verifier hash mismatch")
    request_bytes = sys.stdin.buffer.readline(64 * 1024 + 1)
    if not request_bytes.endswith(b"\n"):
        raise ValueError("Invalid verification request frame")
    request_bytes = request_bytes[:-1]
    request = json.loads(request_bytes)
    content = sys.stdin.buffer.read(16 * 1024 * 1024 + 1)
    subject_digest = hashlib.sha256(content).hexdigest()
    if len(content) > 16 * 1024 * 1024 or subject_digest != request["subject_digest"]:
        raise ValueError("Invalid verification subject")

    namespace = {"__name__": "rosclaw_validation_plugin", "__file__": "/verification/plugin.py"}
    exec(compile(source, namespace["__file__"], "exec"), namespace)
    checker = namespace.get(target)
    if not callable(checker):
        raise ValueError("Plugin entry point must be callable")
    result = checker(content, request["details"])
    if not isinstance(result, dict) or set(result) != {"verdict", "reason", "details"}:
        # Preserve output classification in the existing worker runner.
        print("{}")
        return
    data = json.dumps(
        {
            **result,
            "request_digest": hashlib.sha256(request_bytes).hexdigest(),
            "subject_digest": subject_digest,
            "toolchain_digest": None,
            "applicability": None,
        },
        ensure_ascii=False,
        allow_nan=False,
    ).encode()
    sys.stdout.buffer.write(data)


if __name__ == "__main__":
    main()
