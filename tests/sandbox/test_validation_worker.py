"""The caller owns worker lifetime and acceptance of its response."""

import hashlib
import json
import os
import select
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import pytest

from rosclaw.daemon.cli import build_daemon_runtime
from rosclaw.daemon.client import DaemonClient
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.sandbox import validation
from rosclaw.sandbox.replay_analysis import recording_toolchain_digest


@pytest.fixture
def replay_request(tmp_path):
    artifact = tmp_path / "recording.mcap"
    artifact.write_bytes(b"recording fixture for worker transport tests")
    request = validation.ValidationRequest(
        schema_version="rosclaw.validation-request.v1",
        request_id="recording-check",
        scope_id="site-a",
        backend_id="mcap",
        backend_version="1.0",
        evidence_kind="REPLAY_ANALYSIS",
        subject_digest=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        assumption_digest="a" * 64,
        property_ids=["practice.observations.present"],
        details={"robot_id": "body-a", "practice_id": "episode-a", "start_ns": 10, "end_ns": 30},
    )
    return request, artifact


def _command(monkeypatch, code):
    monkeypatch.setattr(validation, "_worker_argv", lambda: [sys.executable, "-I", "-c", code])


@pytest.mark.parametrize(
    ("code", "verdict", "reason"),
    [
        ("import os; os._exit(37)", "ERROR", "VALIDATION_WORKER_FAILED"),
        ("print('{}')", "ERROR", "VALIDATION_WORKER_OUTPUT_INVALID"),
        ("print('x' * 200000)", "ERROR", "VALIDATION_WORKER_OUTPUT_INVALID"),
        ("import time; time.sleep(30)", "TIMEOUT", "VALIDATION_WORKER_TIMEOUT"),
    ],
)
def test_worker_failure_has_a_terminal_verdict(monkeypatch, replay_request, code, verdict, reason):
    _command(monkeypatch, code)
    result = validation.validate(*replay_request, timeout_s=0.5)
    assert result["verdict"] == verdict, result
    assert result["properties"][0]["reason"] == reason
    assert result["provenance"]["trust_state"] == "untrusted-candidate"
    assert result["usable_for_real_execution"] is False


def test_worker_cancellation_reaps_the_process(monkeypatch, replay_request, tmp_path):
    pid_file = tmp_path / "worker.pid"
    _command(
        monkeypatch,
        "import os, subprocess, sys, time; from pathlib import Path; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        f"pid_file = Path({str(pid_file)!r}); staged = pid_file.with_suffix('.tmp'); "
        "staged.write_text(f'{os.getpid()} {child.pid}'); staged.rename(pid_file); time.sleep(30)",
    )
    cancel = Event()

    def cancel_once_started():
        deadline = monotonic() + 4
        while not pid_file.exists() and monotonic() < deadline:
            sleep(0.01)
        cancel.set()

    waiter = Thread(target=cancel_once_started)
    waiter.start()
    try:
        result = validation.validate(*replay_request, cancel=cancel, timeout_s=5)
    finally:
        waiter.join()

    assert result["verdict"] == "CANCELLED", result
    assert result["properties"][0]["reason"] == "VALIDATION_WORKER_CANCELLED"
    worker, child = map(int, pid_file.read_text().split())
    with pytest.raises(ProcessLookupError):
        os.kill(worker, 0)
    deadline = monotonic() + 1
    while monotonic() < deadline:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        if sys.platform == "linux":
            try:
                state = Path(f"/proc/{child}/stat").read_text().rpartition(")")[2].split()[0]
            except FileNotFoundError:
                break
            if state == "Z":
                break
        sleep(0.01)
    else:
        pytest.fail("Worker descendant was still running after cancellation")


def test_daemon_stop_reaches_driver_during_validation(monkeypatch, replay_request, tmp_path):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / "home"))
    runtime = build_daemon_runtime("verification-boundary-fixture")
    touching_driver = Event()

    class StopDriver:
        def emergency_stop(self):
            touching_driver.set()
            return {"acknowledged": True, "physical_stop_observed": False}

    runtime.register_driver("test-stop", StopDriver())
    daemon = RosclawDaemon(
        service=DaemonControlPlane(runtime=runtime), socket_path=tmp_path / "control.sock"
    )
    worker_ready = tmp_path / "worker-ready"
    _command(
        monkeypatch,
        "import time; from pathlib import Path; "
        f"Path({str(worker_ready)!r}).touch(); time.sleep(30)",
    )
    cancel = Event()
    try:
        daemon.start()
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(validation.validate, *replay_request, cancel=cancel, timeout_s=10)
            try:
                deadline = monotonic() + 4
                while not worker_ready.is_file() and monotonic() < deadline:
                    sleep(0.01)
                assert worker_ready.is_file()
                client = DaemonClient(socket_path=daemon.socket_path)
                assert runtime.sandbox is None
                receipt = client.emergency_stop("isolated validation fixture")
                assert touching_driver.is_set()
                assert receipt["driver_acknowledged"] is True
                assert receipt["physical_stop_observed"] is False
                assert not result.done()
                assert client.get_runtime_status()["hardware_actions_executed"] == 0
            finally:
                cancel.set()
            assert result.result(timeout=2)["verdict"] == "CANCELLED"
    finally:
        daemon.stop()
        runtime.stop()


def test_replay_worker_drops_ambient_configuration(monkeypatch, replay_request):
    monkeypatch.setenv("ROSCLAW_WORKER_CREDENTIAL_FIXTURE", "credential")
    monkeypatch.setenv("ROSCLAW_LEAN_HOME", "/unneeded/toolchain")
    _command(
        monkeypatch,
        "import hashlib, json, os, sys\n"
        "request = sys.stdin.buffer.readline().rstrip(b'\\n')\n"
        "assert not {'ROSCLAW_WORKER_CREDENTIAL_FIXTURE', 'ROSCLAW_LEAN_HOME', 'PYTHONPATH'} "
        "& os.environ.keys()\n"
        "print(json.dumps({'request_digest': hashlib.sha256(request).hexdigest(), "
        "'subject_digest': hashlib.sha256(sys.stdin.buffer.read()).hexdigest(), "
        "'verdict': 'UNKNOWN', 'reason': 'WORKER_ENVIRONMENT_CLEAN', 'details': {}, "
        "'toolchain_digest': None, 'applicability': None}))\n",
    )
    result = validation.validate(*replay_request)
    assert result["verdict"] == "UNKNOWN", result
    assert result["properties"][0]["reason"] == "WORKER_ENVIRONMENT_CLEAN"


@pytest.mark.skipif(not hasattr(os, "waitid"), reason="emulates kqueue using waitid")
@pytest.mark.parametrize("already_exited", [False, True])
def test_worker_uses_kqueue_if_waitid_is_unavailable(monkeypatch, replay_request, already_exited):
    waitid = os.waitid

    class Kqueue:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def control(self, changes, _max_events, _timeout):
            if changes is not None:
                (self.pid,) = changes
                if already_exited:
                    waitid(os.P_PID, self.pid, os.WEXITED | os.WNOWAIT)
                    raise ProcessLookupError
                return []
            status = waitid(os.P_PID, self.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            return [status] if status else []

    monkeypatch.delattr(os, "waitid")
    monkeypatch.setattr(select, "kqueue", Kqueue, raising=False)
    monkeypatch.setattr(select, "kevent", lambda pid, **_: pid, raising=False)
    for constant in ("KQ_FILTER_PROC", "KQ_EV_ADD", "KQ_EV_ONESHOT", "KQ_NOTE_EXIT"):
        monkeypatch.setattr(select, constant, 1, raising=False)
    _command(monkeypatch, "import os; os._exit(37)")

    result = validation.validate(*replay_request, timeout_s=2)
    assert result["verdict"] == "ERROR"
    assert result["properties"][0]["reason"] == "VALIDATION_WORKER_FAILED"


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"request_digest": "0" * 64}, "VALIDATION_WORKER_BINDING_MISMATCH"),
        ({"subject_digest": "0" * 64}, "VALIDATION_WORKER_BINDING_MISMATCH"),
        ({"toolchain_digest": None}, "VALIDATION_WORKER_OUTPUT_INVALID"),
        ({"toolchain_digest": "3" * 64}, "VALIDATION_WORKER_OUTPUT_INVALID"),
        (
            {"details": {"event_count": 1, "first_timestamp_ns": 9, "last_timestamp_ns": 20}},
            "VALIDATION_WORKER_OUTPUT_INVALID",
        ),
    ],
)
def test_worker_pass_must_bind_request_and_evidence(monkeypatch, replay_request, changes, reason):
    pytest.importorskip("mcap")
    pytest.importorskip("zstandard")
    toolchain = recording_toolchain_digest()
    _command(
        monkeypatch,
        "import hashlib, json, sys\n"
        "request = sys.stdin.buffer.readline().rstrip(b'\\n')\n"
        "result = {"
        "'request_digest': hashlib.sha256(request).hexdigest(), "
        "'subject_digest': hashlib.sha256(sys.stdin.buffer.read()).hexdigest(), "
        "'verdict': 'PASS', 'reason': 'RECORDED_OBSERVATIONS_FOUND', "
        "'details': {'event_count': 1, 'first_timestamp_ns': 20, 'last_timestamp_ns': 20}, "
        f"'toolchain_digest': {toolchain!r}, 'applicability': 'historical only'}}\n"
        f"result.update(json.loads({json.dumps(changes)!r}))\n"
        "print(json.dumps(result))\n",
    )
    result = validation.validate(*replay_request)
    assert result["verdict"] == "ERROR", result
    assert result["properties"][0]["reason"] == reason
    assert result["provenance"]["execution_observed"] is False
