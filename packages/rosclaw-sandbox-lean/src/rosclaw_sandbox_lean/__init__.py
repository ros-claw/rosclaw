"""Check an application term against the fixed abstract clamp theorem."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from rosclaw.sandbox.validation import CheckResult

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
_ALLOWED_SYSTEM_DIRS = ("/usr/lib", "/lib", "/lib64")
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

    bwrap, prlimit = shutil.which("bwrap"), shutil.which("prlimit")
    if platform.system() != "Linux" or platform.machine() != "x86_64" or not bwrap or not prlimit:
        return CheckResult("UNSUPPORTED", "LEAN_ISOLATION_UNAVAILABLE")
    toolchain = os.environ.get("ROSCLAW_LEAN_HOME")
    if not toolchain:
        return CheckResult("UNSUPPORTED", "LEAN_TOOLCHAIN_MISSING")
    root = Path(toolchain).resolve()
    if not (root / "bin/lean").is_file() or not (root / "lib/lean/Init.olean").is_file():
        return CheckResult("UNSUPPORTED", "LEAN_TOOLCHAIN_MISSING")
    try:
        if _fingerprint(root) != _TOOLCHAIN_DIGEST:
            return CheckResult("UNSUPPORTED", "LEAN_TOOLCHAIN_DIGEST_MISMATCH")
    except OSError:
        return CheckResult("ERROR", "LEAN_TOOLCHAIN_UNREADABLE")

    command = [
        prlimit,
        "--as=2147483648",
        f"--fsize={_MAX_OUTPUT_BYTES}",
        "--cpu=12",
        "--core=0",
        "--",
        bwrap,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--ro-bind",
        str(root),
        "/lean",
        "--chdir",
        "/",
        "--setenv",
        "LC_ALL",
        "C",
        "--setenv",
        "LD_LIBRARY_PATH",
        "/lean/lib/lean",
    ]
    for directory in _ALLOWED_SYSTEM_DIRS:
        if Path(directory).is_dir():
            command.extend(["--ro-bind", directory, directory])
    deadline = time.monotonic() + options.timeout_ms / 1000
    try:
        with tempfile.TemporaryDirectory(prefix="rosclaw-lean-") as work:
            source = Path(work) / "proof.lean"
            source.write_text(
                _IMPORTS + _THEOREM + " :=\n  (" + proof + ")" + _AUDIT, encoding="utf-8"
            )
            version, output, errors = _run(
                command + ["/lean/bin/lean", "--version"], work, deadline
            )
            if version != 0:
                return CheckResult("ERROR", _failure_code(errors))
            if not _EXPECTED_VERSION.fullmatch(output):
                return CheckResult("UNSUPPORTED", "LEAN_TOOLCHAIN_VERSION_MISMATCH")
            status, output, errors = _run(
                command
                + [
                    "--ro-bind",
                    str(source),
                    "/proof.lean",
                    "/lean/bin/lean",
                    "--json",
                    "/proof.lean",
                ],
                work,
                deadline,
            )
    except subprocess.TimeoutExpired:
        return CheckResult("TIMEOUT", "LEAN_CHECK_TIMEOUT")
    except OSError:
        return CheckResult("ERROR", "LEAN_WORKER_FAILED")
    if status != 0:
        if status == 1 and _has_lean_error(output):
            return CheckResult("FAIL", "LEAN_PROOF_REJECTED")
        return CheckResult("ERROR", _failure_code(errors))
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


def _run(command: list[str], work: str, deadline: float) -> tuple[int, bytes, bytes]:
    with tempfile.TemporaryFile(dir=work) as stdout, tempfile.TemporaryFile(dir=work) as stderr:
        process = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            env={"LC_ALL": "C"},
            timeout=max(0.001, deadline - time.monotonic()),
            check=False,
        )
        stdout.seek(0)
        stderr.seek(0)
        return process.returncode, stdout.read(_MAX_OUTPUT_BYTES), stderr.read(_MAX_OUTPUT_BYTES)


def _failure_code(errors: bytes) -> str:
    return "LEAN_ISOLATION_UNAVAILABLE" if errors.startswith(b"bwrap:") else "LEAN_WORKER_FAILED"


def _read_axioms(output: bytes) -> list[str] | None:
    try:
        report = json.loads(output)
    except (ValueError, RecursionError):
        return None
    if not isinstance(report, dict) or report.get("severity") != "information":
        return None
    message = report.get("data")
    if message == "'rosclaw_clamp_bound' does not depend on any axioms":
        return []
    match = _AX_ANSWER.fullmatch(message) if isinstance(message, str) else None
    return match[1].split(", ") if match else None


def _has_lean_error(output: bytes) -> bool:
    for line in output.splitlines():
        try:
            diagnostic = json.loads(line)
        except ValueError:
            continue
        if isinstance(diagnostic, dict) and diagnostic.get("severity") == "error":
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
