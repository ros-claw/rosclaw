"""Verification evidence for explicit, local, bounded Sandbox requests."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import select
import shutil
import signal
import stat
import subprocess
import sys
import sysconfig
from collections.abc import Callable, Iterator
from concurrent.futures import Executor, Future
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Event
from time import monotonic
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from rosclaw import __version__
from rosclaw.contracts.common import canonical_json
from rosclaw.sandbox import physics_validation
from rosclaw.sandbox.validation_worker import (
    MAX_REQUEST_BYTES,
    MAX_RESULT_BYTES,
    MAX_WORKER_SECONDS,
)

if TYPE_CHECKING:
    from rosclaw.sandbox.verification_plugins import VerificationPlugin, VerificationPluginRegistry

Identifier = Annotated[
    str, StringConstraints(min_length=1, max_length=160, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:@/-]*$")
]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Verdict = Literal["PASS", "FAIL", "UNKNOWN", "UNSUPPORTED", "ERROR", "TIMEOUT", "CANCELLED"]

# Acceptance pins for the fixed Lean 4.19.0 Nat clamp property on Linux x86_64.
_CLAMP_THEOREM_DIGEST = "57f5437c6f80166cf38dad76b508c9f56c0122b94b106d14c3a6dca013759f52"
_CLAMP_ASSUMPTION_DIGEST = "0de85cc2295811fae67fcdcb381fd0135179fafb4cdce01b7c7ffc71c17f57d4"
_LEAN_TOOLCHAIN_DIGEST = "f27e16229abe1cbb6a0bac90d394ed725716e8aad0fd0ad5f810db422b9191c2"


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


class _WorkerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    request_digest: Digest
    subject_digest: Digest
    verdict: Verdict
    reason: str = Field(min_length=1, max_length=2048)
    details: dict
    toolchain_digest: Digest | None
    applicability: str | None = Field(min_length=1, max_length=4096)


@dataclass(frozen=True)
class ValidationJob:
    """Handle for a single request using the caller's existing executor."""

    _future: Future[dict]
    _cancel: Event

    def status(self) -> str:
        if self._future.done():
            if self._future.cancelled():
                return "CANCELLED"
            return "ERROR" if self._future.exception() else str(self._future.result()["verdict"])
        return "RUNNING" if self._future.running() else "QUEUED"

    def cancel(self) -> None:
        self._cancel.set()

    def result(self, timeout: float | None = None) -> dict:
        return self._future.result(timeout=timeout)


def submit_validation(
    executor: Executor,
    request: ValidationRequest,
    artifact: Path,
    *,
    timeout_s: float = 20,
    plugins: VerificationPluginRegistry | None = None,
) -> ValidationJob:
    cancellation = Event()
    future = executor.submit(
        validate, request.model_copy(deep=True), artifact.absolute(),
        timeout_s=timeout_s, cancel=cancellation, plugins=plugins,
    )
    return ValidationJob(future, cancellation)


def validate(
    request: ValidationRequest,
    artifact: Path,
    *,
    timeout_s: float = 20,
    cancel: Event | None = None,
    plugins: VerificationPluginRegistry | None = None,
) -> dict:
    """Check a local evidence snapshot with a bounded, optionally cancellable worker."""
    if not 0 < timeout_s <= MAX_WORKER_SECONDS:
        raise ValueError(f"Worker timeout must be within (0, {MAX_WORKER_SECONDS}] seconds")
    started_at = datetime.now(UTC)
    request_digest = hashlib.sha256(request.request_id.encode()).hexdigest()
    try:
        payload = request.model_dump()
        request_bytes = canonical_json(payload).encode()
        request_digest = hashlib.sha256(request_bytes).hexdigest()
        if request.evidence_kind == "NUMERIC_CHECK" and not _bounded_numeric_details(payload):
            raise ValueError("Invalid verification parameters")
    except (TypeError, ValueError, RecursionError):
        domain, result = None, CheckResult("FAIL", "VALIDATION_REQUEST_INVALID")
    else:
        domain, result = _check(request, artifact, request_bytes, request_digest, timeout_s, cancel, plugins)
    evidence = []
    if domain is not None:
        evidence.append(
            {
                "scope_id": request.scope_id,
                "evidence_id": f"{request.backend_id}-{request.subject_digest[:16]}",
                "revision": request.backend_version,
                "domain": domain,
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
            "trust_state": (
                "untrusted-candidate" if result.verdict != "PASS"
                else "signed-plugin-result" if request.evidence_kind == "NUMERIC_CHECK"
                else "verified-by-independent-checker"
            ),
        },
        "evidence": evidence,
        "details": result.details,
        "usable_for_real_execution": False,
    }


def _check(
    request: ValidationRequest,
    artifact: Path,
    request_bytes: bytes,
    request_digest: str,
    timeout_s: float,
    cancel: Event | None,
    plugins: VerificationPluginRegistry | None,
) -> tuple[str | None, CheckResult]:
    numeric = None
    if len(request_bytes) > MAX_REQUEST_BYTES:
        return None, CheckResult("FAIL", "VALIDATION_REQUEST_TOO_LARGE")
    if cancel is not None and cancel.is_set():
        return None, CheckResult("CANCELLED", "VALIDATION_WORKER_CANCELLED")
    if request.evidence_kind == "NUMERIC_CHECK":
        from rosclaw.sandbox.verification_plugins import VerificationPluginError

        if plugins is None:
            return None, CheckResult("UNSUPPORTED", "PLUGIN_TRUST_NOT_CONFIGURED")
        try:
            numeric = plugins.resolve(request.backend_id)
        except VerificationPluginError as exc:
            return None, CheckResult("UNSUPPORTED", exc.code)
        digest = hashlib.sha256(canonical_json(request.details).encode()).hexdigest()
        if digest != request.assumption_digest:
            return None, CheckResult("FAIL", "ASSUMPTION_DIGEST_MISMATCH")
        if len(request.property_ids) != 1 or request.property_ids[0] not in numeric.manifest.property_ids:
            return None, CheckResult("UNSUPPORTED", "VALIDATION_PROPERTY_UNSUPPORTED")
        backend = (
            numeric.manifest.plugin_id, numeric.manifest.backend_version,
            request.property_ids[0], "NUMERIC", numeric.manifest.max_artifact_bytes,
        )
    elif request.evidence_kind == "REPLAY_ANALYSIS":
        from rosclaw.sandbox.replay_analysis import MAX_RECORDING_BYTES, PROPERTY

        backend = ("mcap", "1.0", PROPERTY, "REPLAY", MAX_RECORDING_BYTES)
    elif request.evidence_kind == "FORMAL_PROOF":
        backend = ("lean", "4.19.0", "control.nat_clamp.upper_bound", "FORMAL", 4096)
    elif request.evidence_kind == "PHYSICS_ROLLOUT" and request.backend_id == "mujoco":
        backend = (
            "mujoco",
            physics_validation.BACKEND_VERSION,
            physics_validation.PROPERTY,
            "SIMULATION",
            physics_validation.MAX_SCENARIO_BYTES,
        )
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
    scenario = None
    if domain == "SIMULATION":
        from rosclaw.sandbox.backends.registry import (
            MUJOCO_ENTRY_POINT,
            SandboxPluginError,
            find_packaged_plugin,
        )

        if request.details:
            return None, CheckResult("FAIL", "PHYSICS_OPTIONS_INVALID")
        try:
            scenario = physics_validation.PhysicsScenario.model_validate_json(content)
        except ValueError:
            return None, CheckResult("FAIL", "PHYSICS_SCENARIO_INVALID")
        if reason := scenario.check_assumptions(request.assumption_digest):
            return None, CheckResult("FAIL", reason)
        try:
            find_packaged_plugin(backend_id, MUJOCO_ENTRY_POINT)
        except SandboxPluginError as exc:
            details = {"install": "rosclaw-sandbox-mujoco"} if exc.code == "PLUGIN_MISSING" else {}
            return None, CheckResult("UNSUPPORTED", exc.code, details)
    if numeric is not None:
        outcome = _run_numeric_worker(numeric, request_bytes, content, timeout_s, cancel)
    elif domain == "REPLAY":
        outcome = _run_replay_worker(request_bytes, content, timeout_s, cancel)
    else:
        outcome = _run_worker(request_bytes, content, domain, timeout_s, cancel)
    if isinstance(outcome, CheckResult):
        return domain, outcome
    try:
        result = _WorkerResponse.model_validate_json(outcome)
        if domain == "NUMERIC" and not _bounded_numeric_details(result.details):
            raise ValueError("Invalid numeric measurements")
    except (ValueError, RecursionError):
        return domain, CheckResult("ERROR", "VALIDATION_WORKER_OUTPUT_INVALID")
    if (result.request_digest, result.subject_digest) != (request_digest, request.subject_digest):
        return domain, CheckResult("ERROR", "VALIDATION_WORKER_BINDING_MISMATCH")
    if numeric is not None:
        if (
            result.verdict not in {"PASS", "FAIL", "UNKNOWN", "UNSUPPORTED", "ERROR"}
            or result.toolchain_digest is not None or result.applicability is not None
        ):
            return domain, CheckResult("ERROR", "VALIDATION_WORKER_OUTPUT_INVALID")
        return domain, CheckResult(
            result.verdict, result.reason, result.details,
            numeric.manifest_sha256,
            "Signed numeric verifier for the specified inputs and assumptions",
        )
    if result.verdict == "PASS" and not _valid_pass(request, result, scenario):
        return domain, CheckResult("ERROR", "VALIDATION_WORKER_OUTPUT_INVALID")
    return domain, CheckResult(
        result.verdict, result.reason, result.details, result.toolchain_digest, result.applicability
    )


def _valid_pass(
    request: ValidationRequest,
    result: _WorkerResponse,
    scenario: physics_validation.PhysicsScenario | None = None,
) -> bool:
    if result.toolchain_digest is None or result.applicability is None:
        return False
    if request.evidence_kind == "FORMAL_PROOF":
        return _valid_proof_pass(request, result)
    if request.evidence_kind == "PHYSICS_ROLLOUT":
        return scenario is not None and physics_validation.valid_physics_pass(scenario, result)

    from rosclaw.sandbox.replay_analysis import ReplayWindow, recording_toolchain_digest

    try:
        window = ReplayWindow.model_validate(request.details)
        expected = recording_toolchain_digest()
    except (OSError, ValueError, PackageNotFoundError):
        return False
    count = result.details.get("event_count")
    first = result.details.get("first_timestamp_ns")
    last = result.details.get("last_timestamp_ns")
    return (
        result.reason == "RECORDED_OBSERVATIONS_FOUND"
        and result.toolchain_digest == expected
        and type(count) is int
        and count > 0
        and type(first) is int
        and type(last) is int
        and window.start_ns <= first <= last <= window.end_ns
    )


def _valid_proof_pass(request: ValidationRequest, result: _WorkerResponse) -> bool:
    axioms = result.details.get("axioms")
    transcript = result.details.get("checker_output")
    if (
        sys.platform != "linux"
        or platform.machine() != "x86_64"
        or result.reason != "FORMAL_PROOF_CHECKED"
        or result.toolchain_digest != _LEAN_TOOLCHAIN_DIGEST
        or request.assumption_digest != _CLAMP_ASSUMPTION_DIGEST
        or request.details.get("theorem_digest") != _CLAMP_THEOREM_DIGEST
        or result.details.get("theorem_digest") != _CLAMP_THEOREM_DIGEST
        or axioms not in ([], ["propext"])
        or not isinstance(transcript, str)
    ):
        return False
    try:
        audit = json.loads(transcript)
    except (ValueError, RecursionError):
        return False
    expected = (
        "'rosclaw_clamp_bound' depends on axioms: [propext]"
        if axioms
        else "'rosclaw_clamp_bound' does not depend on any axioms"
    )
    return (
        isinstance(audit, dict)
        and audit.get("severity") == "information"
        and audit.get("data") == expected
    )


def _worker_argv(domain: str = "") -> list[str]:
    if domain == "REPLAY":
        return ["/verification/lib/rosclaw/sandbox/validation_worker.py"]
    worker = Path(__file__).resolve().with_name("validation_worker.py")
    return [sys.executable, "-I", "-B", str(worker)]


def _bounded_numeric_details(value: Any, depth: int = 0) -> bool:
    if depth > 8:
        return False
    if isinstance(value, dict):
        return len(value) <= 128 and all(_bounded_numeric_details(v, depth + 1) for v in value.values())
    if isinstance(value, list):
        return len(value) <= 1024 and all(_bounded_numeric_details(v, depth + 1) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def _run_numeric_worker(
    plugin: VerificationPlugin, request_bytes: bytes, content: bytes,
    timeout_s: float, cancel: Event | None,
) -> bytes | CheckResult:
    try:
        with TemporaryDirectory(prefix="rosclaw-numeric-") as workspace:
            source = Path(workspace) / "plugin.py"
            source.write_bytes(plugin.source)
            _, target = plugin.manifest.entry_point.split(":")
            worker = Path(__file__).with_name("numeric_worker.py").resolve()
            return _run_namespaced_worker(
                [(worker, "/verification/worker.py"), (source, "/verification/plugin.py")],
                ["/verification/worker.py", target, plugin.manifest.source_sha256],
                request_bytes, content, timeout_s, cancel,
            )
    except OSError:
        return CheckResult("ERROR", "VALIDATION_WORKER_FAILED")


_REPLAY_DEPENDENCIES = (
    "pydantic", "pydantic-core", "annotated-types", "typing-extensions",
    "typing-inspection", "packaging", "pyyaml", "mcap", "zstandard",
)


def _distribution_mounts(dependency: str) -> list[tuple[Path, str]]:
    installed = distribution(dependency)
    if installed.files is None:
        raise ValueError("Missing wheel inventory")
    roots = {path.parts[0] for path in installed.files if path.parts}
    mounts = []
    for name in sorted(roots):
        if not (name.isidentifier() or name.endswith((".py", ".libs", ".dist-info"))):
            continue
        source = Path(str(installed.locate_file(PurePosixPath(name)))).resolve()
        if not source.exists() or source.name != name:
            raise ValueError("Invalid installed wheel entry")
        mounts.append((source, f"/verification/lib/{name}"))
    if not mounts:
        raise ValueError("Empty installed wheel payload")
    return mounts


def _run_replay_worker(
    request_bytes: bytes, content: bytes, timeout_s: float, cancel: Event | None,
) -> bytes | CheckResult:
    if sys.platform != "linux" or shutil.which("bwrap", path=os.defpath) is None:
        return CheckResult("UNSUPPORTED", "VALIDATION_WORKER_ISOLATION_UNAVAILABLE")
    # Bind dependencies from wheel manifests, with no ambient site hooks or
    # unrelated packages. Source checkouts bind the same Core package.
    mounts = [(Path(__file__).resolve().parents[1], "/verification/lib/rosclaw")]
    try:
        for dependency in _REPLAY_DEPENDENCIES:
            mounts.extend(_distribution_mounts(dependency))
    except PackageNotFoundError as exc:
        return CheckResult("UNSUPPORTED", "PLUGIN_MISSING", {"dependency": exc.name})
    except (OSError, ValueError):
        return CheckResult("UNSUPPORTED", "PLUGIN_INSTALLATION_INVALID")
    return _run_namespaced_worker(
        mounts, _worker_argv("REPLAY"), request_bytes, content, timeout_s, cancel,
    )


def _run_namespaced_worker(
    mounts: list[tuple[Path, str]], worker_argv: list[str],
    request_bytes: bytes, content: bytes, timeout_s: float, cancel: Event | None,
) -> bytes | CheckResult:
    unavailable = CheckResult("UNSUPPORTED", "VALIDATION_WORKER_ISOLATION_UNAVAILABLE")
    bwrap = shutil.which("bwrap", path=os.defpath)
    if sys.platform != "linux" or bwrap is None:
        return unavailable
    try:
        isolated = _stdlib_namespace_argv(bwrap, mounts)
    except OSError:
        return unavailable
    deadline = monotonic() + timeout_s
    probe = _run_worker(
        b"", b"", "NAMESPACE_PROBE", timeout_s, cancel,
        argv=[*isolated, "-c", "print('isolated-worker-ready')"],
    )
    if isinstance(probe, CheckResult) and probe.verdict in {"CANCELLED", "TIMEOUT"}:
        return probe
    if probe != b"isolated-worker-ready\n":
        return unavailable
    remaining = deadline - monotonic()
    if remaining <= 0:
        return CheckResult("TIMEOUT", "VALIDATION_WORKER_TIMEOUT")
    return _run_worker(
        request_bytes, content, "ISOLATED", remaining, cancel, argv=[*isolated, *worker_argv],
    )


def _stdlib_namespace_argv(bwrap: str, mounts: list[tuple[Path, str]]) -> list[str]:
    interpreter = Path(getattr(sys, "_base_executable", sys.executable)).resolve()
    stdlib = Path(sysconfig.get_path("stdlib")).resolve()
    multiarch = sysconfig.get_config_var("MULTIARCH")
    native_libraries = {Path("/lib64"), Path("/usr/lib64")}
    if multiarch:
        native_libraries.add(Path("/lib") / multiarch)
    # No installed application packages, Python startup hooks, inherited
    # descriptors or current directory. Bind only the stdlib's own entries.
    libraries = {
        path for path in stdlib.iterdir()
        if not path.is_symlink() and path.name not in {"site-packages", "dist-packages"}
    }
    python_lib = sysconfig.get_config_var("LDLIBRARY")
    if python_lib and ".so" in python_lib:
        candidate = Path(sysconfig.get_config_var("LIBDIR")) / python_lib
        if candidate.exists():
            libraries.add(candidate)
            libraries.add(candidate.resolve())
    command = [
        bwrap, "--unshare-all", "--unshare-net", "--unshare-user",
        "--die-with-parent", "--cap-drop", "ALL",
        "--proc", "/proc", "--tmpfs", "/tmp", "--chdir", "/tmp", "--clearenv",
        "--setenv", "HOME", "/tmp",
        "--dev-bind", "/dev/null", "/dev/null",
        "--dev-bind", "/dev/urandom", "/dev/urandom",
    ]
    for path in sorted({interpreter, *native_libraries, *libraries}):
        if not path.exists():
            continue
        command.extend(["--ro-bind", str(path.resolve()), str(path)])
    for source, destination in mounts:
        command.extend(["--ro-bind", str(source), destination])
    command.extend(["--", str(interpreter), "-I", "-S", "-B"])
    return command


def _physics_worker_argv(worker_argv: list[str]) -> list[str] | None:
    bwrap = shutil.which("bwrap", path=os.defpath)
    if sys.platform != "linux" or bwrap is None:
        return None
    # Only the interpreter, its dependency libraries, and the installed code
    # are visible. The job receives the hashed scenario through stdin.
    interpreter = Path(sys.executable)
    base_interpreter = Path(getattr(sys, "_base_executable", sys.executable))
    stdlib_dir = Path(sysconfig.get_path("stdlib")).parent
    runtime_paths = {
        Path(__file__).resolve().parents[1],
        interpreter,
        interpreter.resolve(),
        base_interpreter,
        Path(sys.prefix) / "pyvenv.cfg",
        stdlib_dir,
        Path(sysconfig.get_path("purelib")),
        Path(sysconfig.get_path("platlib")),
        Path("/usr/lib"),
        Path("/usr/lib64"),
        Path("/lib"),
        Path("/lib64"),
        Path("/etc/ld.so.cache"),
    }
    if stdlib_dir.is_relative_to(sys.base_prefix):
        runtime_paths.add(base_interpreter.parent.parent / stdlib_dir.relative_to(sys.base_prefix))
    command = [
        bwrap,
        "--unshare-all",
        "--die-with-parent",
        "--cap-drop",
        "ALL",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
        "--chdir",
        "/tmp",
        "--clearenv",
        "--setenv",
        "HOME",
        "/tmp",
        "--setenv",
        "TMPDIR",
        "/tmp",
        "--setenv",
        "LC_ALL",
        "C",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
        "--dev-bind",
        "/dev/null",
        "/dev/null",
        "--dev-bind",
        "/dev/urandom",
        "/dev/urandom",
    ]
    for path in sorted(runtime_paths):
        if path.exists():
            command.extend(["--ro-bind", str(path.resolve()), str(path)])
    return command + ["--", *worker_argv]


def _run_worker(
    request_bytes: bytes, content: bytes, domain: str, timeout_s: float, cancel: Event | None,
    *, argv: list[str] | None = None,
) -> bytes | CheckResult:
    if not hasattr(os, "killpg") or not (hasattr(os, "waitid") or hasattr(select, "kqueue")):
        return CheckResult("UNSUPPORTED", "VALIDATION_WORKER_ISOLATION_UNAVAILABLE")
    argv = _worker_argv() if argv is None else argv
    if domain == "SIMULATION":
        isolated = _physics_worker_argv(argv)
        if isolated is None:
            return CheckResult("UNSUPPORTED", "VALIDATION_WORKER_ISOLATION_UNAVAILABLE")
        argv = isolated
    deadline = monotonic() + timeout_s
    try:
        with TemporaryDirectory(prefix="rosclaw-check-") as work, TemporaryFile(dir=work) as output:
            snapshot = Path(work) / "input"
            with snapshot.open("wb") as source:
                source.write(request_bytes)
                source.write(b"\n")
                source.write(content)
            # Keep local toolchain configuration out of the replay process. The
            # Lean plugin applies the actual namespace sandbox to the binary.
            env = {"LC_ALL": "C", "HOME": work, "TMPDIR": work, "PATH": os.defpath}
            if domain == "FORMAL" and (lean_home := os.environ.get("ROSCLAW_LEAN_HOME")):
                env["ROSCLAW_LEAN_HOME"] = os.path.abspath(lean_home)
            with snapshot.open("rb") as source:
                process = subprocess.Popen(
                    argv,
                    stdin=source,
                    stdout=output,
                    stderr=subprocess.DEVNULL,
                    cwd=work,
                    env=env,
                    start_new_session=True,
                    close_fds=True,
                )
                lifecycle = _wait_worker(process, deadline, cancel)
            if lifecycle is not None:
                return lifecycle
            if (
                process.returncode == -signal.SIGXFSZ
                or os.fstat(output.fileno()).st_size > MAX_RESULT_BYTES
            ):
                return CheckResult("ERROR", "VALIDATION_WORKER_OUTPUT_INVALID")
            if process.returncode != 0:
                return CheckResult("ERROR", "VALIDATION_WORKER_FAILED")
            output.seek(0)
            data = output.read(MAX_RESULT_BYTES + 1)
    except KeyboardInterrupt:
        return CheckResult("CANCELLED", "VALIDATION_WORKER_CANCELLED")
    except OSError:
        return CheckResult("ERROR", "VALIDATION_WORKER_FAILED")
    if len(data) > MAX_RESULT_BYTES:
        return CheckResult("ERROR", "VALIDATION_WORKER_OUTPUT_INVALID")
    return data


def _wait_worker(
    process: subprocess.Popen[bytes], deadline: float, cancel: Event | None
) -> CheckResult | None:
    cancellation = cancel if cancel is not None else Event()
    try:
        with _watch_worker_exit(process.pid) as exited:
            while True:
                if cancellation.is_set():
                    return CheckResult("CANCELLED", "VALIDATION_WORKER_CANCELLED")
                remaining = deadline - monotonic()
                if remaining <= 0:
                    return CheckResult("TIMEOUT", "VALIDATION_WORKER_TIMEOUT")
                if exited():
                    return None
                cancellation.wait(min(remaining, 0.025))
    finally:
        # Keep the leader unreaped until signalling its group, so its PID
        # cannot be reused between observing exit and cleaning up descendants.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


@contextmanager
def _watch_worker_exit(pid: int) -> Iterator[Callable[[], bool]]:
    if hasattr(os, "waitid"):
        yield lambda: os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
        return
    # macOS only exposes waitid in Python 3.13 and later. kqueue lets older
    # interpreters observe termination without reaping the process leader.
    kqueue_api: Any = select  # The fallback is capability-checked before worker launch.
    with kqueue_api.kqueue() as watcher:
        event = kqueue_api.kevent(
            pid,
            filter=kqueue_api.KQ_FILTER_PROC,
            flags=kqueue_api.KQ_EV_ADD | kqueue_api.KQ_EV_ONESHOT,
            fflags=kqueue_api.KQ_NOTE_EXIT,
        )
        try:
            watcher.control([event], 0, 0)
        except ProcessLookupError:
            # A fast exit can win the race with registration. The caller
            # still owns the unreaped child and will check its exit status.
            yield lambda: True
        else:
            yield lambda: bool(watcher.control(None, 1, 0))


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
    parser.add_argument("request", nargs="?", type=Path)
    parser.add_argument("artifact", nargs="?", type=Path)
    parser.add_argument("--plugin-dir", type=Path, help="Isolated wheel installation directory")
    parser.add_argument("--plugin-trust", type=Path, help="Operator-managed verifier pins and keys")
    parser.add_argument("--list-backends", action="store_true", help="Discover verification plugins")
    args = parser.parse_args(argv)
    plugins = None
    if args.plugin_dir is not None or args.plugin_trust is not None:
        if args.plugin_dir is None or args.plugin_trust is None:
            parser.error("Configure both --plugin-dir and --plugin-trust")
        from rosclaw.sandbox.verification_plugins import VerificationPluginRegistry

        plugins = VerificationPluginRegistry(args.plugin_dir, args.plugin_trust)
    if args.list_backends:
        if args.request is not None or args.artifact is not None:
            parser.error("--list-backends takes no request or artifact")
        print(json.dumps({"plugins": plugins.discover() if plugins else []}, indent=2))
        return 0
    if args.request is None or args.artifact is None:
        parser.error("A request and artifact are required")
    try:
        request = ValidationRequest.model_validate_json(
            _read_regular_file(args.request, MAX_REQUEST_BYTES)
        )
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": "VALIDATION_REQUEST_INVALID", "message": str(exc)}))
        return 2
    result = validate(request, args.artifact, plugins=plugins)
    print(json.dumps(result, indent=2))
    return 0 if result["verdict"] == "PASS" else 1
