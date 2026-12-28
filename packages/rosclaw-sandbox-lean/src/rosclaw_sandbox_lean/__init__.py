"""Check an application term against the fixed abstract clamp theorem."""

from __future__ import annotations

import hashlib
import platform
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from rosclaw.sandbox.validation import CheckResult, in_formal_worker
from rosclaw.utils.files import parse_json_object

PROPERTY = "control.nat_clamp.upper_bound"
APPLICABILITY = "Nat.min requested limit stays at or below limit in Lean's Nat model."
_THEOREM = "theorem rosclaw_clamp_bound (requested limit : Nat) : Nat.min requested limit ≤ limit"
THEOREM_DIGEST = hashlib.sha256(_THEOREM.encode()).hexdigest()
ASSUMPTION_DIGEST = hashlib.sha256(b"Lean Init.Data.Nat.MinMax; allowed axiom propext").hexdigest()
_IMPORTS = "import Init.Data.Nat.MinMax\nset_option warningAsError true\n"
_AUDIT = "\n#print axioms rosclaw_clamp_bound\n"
_AX_ANSWER = re.compile(r"'rosclaw_clamp_bound' depends on axioms: \[([^\[\]]*)\]")
_EXPECTED_VERSION = re.compile(
    rb"Lean \(version 4\.19\.0, [^,]+, commit 6caaee842e94, Release\)\n?"
)
_PROOF_TERM = re.compile(r"(?:\s|[()]|Nat\.[A-Za-z][A-Za-z0-9_]*|requested\b|limit\b)+", re.ASCII)
_MAX_OUTPUT_BYTES = 64 * 1024
# Released x86-64 Linux kernel, Init modules, and shared libraries.
_TOOLCHAIN_DIGEST = "f27e16229abe1cbb6a0bac90d394ed725716e8aad0fd0ad5f810db422b9191c2"


class ProofOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    theorem_digest: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    timeout_ms: int = Field(default=5000, ge=1, le=10000)


def check_proof(content: bytes, details: dict, assumption_digest: str) -> CheckResult:
    try:
        options = ProofOptions.model_validate(details)
        proof = content.decode("ascii").strip()
    except ValueError:
        return CheckResult("FAIL", "PROOF_INPUT_INVALID")
    if options.theorem_digest != THEOREM_DIGEST:
        return CheckResult("FAIL", "THEOREM_DIGEST_MISMATCH")
    if assumption_digest != ASSUMPTION_DIGEST:
        return CheckResult("FAIL", "ASSUMPTION_DIGEST_MISMATCH")
    if not _PROOF_TERM.fullmatch(proof):
        return CheckResult("FAIL", "PROOF_TERM_UNSUPPORTED")

    if not in_formal_worker() or platform.machine() != "x86_64":
        return CheckResult("UNSUPPORTED", "LEAN_ISOLATION_UNAVAILABLE")
    root = Path("/lean")
    if not (root / "bin/lean").is_file() or not (root / "lib/lean/Init.olean").is_file():
        return CheckResult("UNSUPPORTED", "LEAN_TOOLCHAIN_MISSING")
    try:
        if _fingerprint(root) != _TOOLCHAIN_DIGEST:
            return CheckResult("UNSUPPORTED", "LEAN_TOOLCHAIN_DIGEST_MISMATCH")
    except OSError:
        return CheckResult("ERROR", "LEAN_TOOLCHAIN_UNREADABLE")

    command = [
        "/usr/bin/prlimit",
        "--as=2147483648",
        f"--fsize={_MAX_OUTPUT_BYTES}",
        "--cpu=12",
        "--core=0",
        "--",
        "/lean/bin/lean",
    ]
    deadline = time.monotonic() + options.timeout_ms / 1000
    source = (_IMPORTS + _THEOREM + " :=\n  (" + proof + ")" + _AUDIT).encode()
    try:
        version, output = _run(command + ["--version"], deadline)
        if version != 0:
            return CheckResult("ERROR", "LEAN_WORKER_FAILED")
        if not _EXPECTED_VERSION.fullmatch(output):
            return CheckResult("UNSUPPORTED", "LEAN_TOOLCHAIN_VERSION_MISMATCH")
        status, output = _run(command + ["--json", "--stdin"], deadline, source)
    except subprocess.TimeoutExpired:
        return CheckResult("TIMEOUT", "LEAN_CHECK_TIMEOUT")
    except OSError:
        return CheckResult("ERROR", "LEAN_WORKER_FAILED")
    if status != 0:
        if status == 1 and _has_lean_error(output):
            return CheckResult("FAIL", "LEAN_PROOF_REJECTED")
        return CheckResult("ERROR", "LEAN_WORKER_FAILED")
    axioms = _read_axioms(output)
    if axioms is None or set(axioms) - {"propext"}:
        return CheckResult("FAIL", "LEAN_AXIOM_AUDIT_REJECTED")
    return CheckResult(
        "PASS",
        "FORMAL_PROOF_CHECKED",
        {
            "theorem_digest": THEOREM_DIGEST,
            "axioms": axioms,
            "checker_output": output.decode("utf-8").strip(),
        },
        _TOOLCHAIN_DIGEST,
        APPLICABILITY,
    )


def _run(command: list[str], deadline: float, source: bytes = b"") -> tuple[int, bytes]:
    with tempfile.TemporaryFile() as stdout:
        process = subprocess.run(
            command,
            input=source,
            stdout=stdout,
            stderr=subprocess.DEVNULL,
            env={"LC_ALL": "C", "LD_LIBRARY_PATH": "/lean/lib/lean"},
            timeout=max(0.001, deadline - time.monotonic()),
            check=False,
        )
        stdout.seek(0)
        return process.returncode, stdout.read(_MAX_OUTPUT_BYTES)


def _read_axioms(output: bytes) -> list[str] | None:
    try:
        report = parse_json_object(output)
    except (ValueError, RecursionError):
        return None
    if report.get("severity") != "information":
        return None
    message = report.get("data")
    if message == "'rosclaw_clamp_bound' does not depend on any axioms":
        return []
    match = _AX_ANSWER.fullmatch(message) if isinstance(message, str) else None
    return match[1].split(", ") if match else None


def _has_lean_error(output: bytes) -> bool:
    for line in output.splitlines():
        try:
            diagnostic = parse_json_object(line)
        except (ValueError, RecursionError):
            continue
        if diagnostic.get("severity") == "error":
            return True
    return False


def _fingerprint(root: Path) -> str:
    digest = hashlib.sha256()
    library = root / "lib/lean"
    files = [root / "bin/lean", library / "Init.olean", *library.glob("*.so")]
    files.extend((library / "Init").rglob("*.olean"))
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        with path.open("rb") as binary:
            digest.update(hashlib.file_digest(binary, "sha256").digest())
    return digest.hexdigest()
