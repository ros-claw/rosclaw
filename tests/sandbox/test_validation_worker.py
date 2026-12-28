"""The caller owns worker lifetime and acceptance of its response."""

import hashlib
import json
import os
import select
import shutil
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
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


def _command(code):
    return [sys.executable, "-I", "-c", code]


def _checker_command(monkeypatch, code):
    monkeypatch.setattr(validation, "_worker_argv", lambda domain: ["-c", code])


requires_isolation = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("bwrap", path=os.defpath) is None,
    reason="Linux Bubblewrap is required for worker isolation",
)


def _require_backend(domain):
    if domain == "REPLAY":
        return
    name = {"FORMAL": "lean", "SIMULATION": "mujoco"}[domain]
    try:
        metadata.distribution(f"rosclaw-sandbox-{name}")
    except metadata.PackageNotFoundError:
        pytest.skip(f"requires the installed {name} verification wheel")


@pytest.mark.parametrize(
    ("code", "verdict", "reason"),
    [
        ("import os; os._exit(37)", "ERROR", "VALIDATION_WORKER_FAILED"),
        ("print('x' * 200000)", "ERROR", "VALIDATION_WORKER_OUTPUT_INVALID"),
        ("import time; time.sleep(30)", "TIMEOUT", "VALIDATION_WORKER_TIMEOUT"),
    ],
)
def test_worker_failure_has_a_terminal_verdict(code, verdict, reason):
    result = validation._run_worker(b"", b"", "TEST", 0.5, None, argv=_command(code))
    assert isinstance(result, validation.CheckResult)
    assert (result.verdict, result.reason) == (verdict, reason)


@requires_isolation
def test_malformed_replay_worker_result_fails_closed(monkeypatch, replay_request):
    _checker_command(monkeypatch, "print('{}')")
    result = validation.validate(*replay_request)
    assert result["verdict"] == "ERROR", result
    assert result["properties"][0]["reason"] == "VALIDATION_WORKER_OUTPUT_INVALID"
    assert result["provenance"]["trust_state"] == "untrusted-candidate"
    assert result["usable_for_real_execution"] is False


def test_worker_cancellation_reaps_the_process(tmp_path):
    pid_file = tmp_path / "worker.pid"
    argv = _command(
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
        result = validation._run_worker(b"", b"", "TEST", 5, cancel, argv=argv)
    finally:
        waiter.join()

    assert isinstance(result, validation.CheckResult)
    assert (result.verdict, result.reason) == ("CANCELLED", "VALIDATION_WORKER_CANCELLED")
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


def test_daemon_stop_reaches_driver_during_validation(monkeypatch, tmp_path):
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
    argv = _command(
        "import time; from pathlib import Path; "
        f"Path({str(worker_ready)!r}).touch(); time.sleep(30)",
    )
    cancel = Event()
    try:
        daemon.start()
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(validation._run_worker, b"", b"", "TEST", 10, cancel, argv=argv)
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
            outcome = result.result(timeout=2)
            assert isinstance(outcome, validation.CheckResult) and outcome.verdict == "CANCELLED"
    finally:
        daemon.stop()
        runtime.stop()


@requires_isolation
def test_replay_worker_drops_ambient_configuration(monkeypatch, replay_request):
    monkeypatch.setenv("ROSCLAW_WORKER_CREDENTIAL_FIXTURE", "credential")
    monkeypatch.setenv("ROSCLAW_LEAN_HOME", "/unneeded/toolchain")
    _checker_command(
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
def test_worker_uses_kqueue_if_waitid_is_unavailable(monkeypatch, already_exited):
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
    argv = _command("import os; os._exit(37)")
    result = validation._run_worker(b"", b"", "TEST", 2, None, argv=argv)
    assert isinstance(result, validation.CheckResult)
    assert (result.verdict, result.reason) == ("ERROR", "VALIDATION_WORKER_FAILED")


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
@requires_isolation
def test_worker_pass_must_bind_request_and_evidence(monkeypatch, replay_request, changes, reason):
    pytest.importorskip("mcap")
    pytest.importorskip("zstandard")
    toolchain = recording_toolchain_digest()
    _checker_command(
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


@requires_isolation
def test_replay_worker_cannot_view_host_credentials_socket_or_device(monkeypatch, replay_request, tmp_path):
    credential = tmp_path / "credential"
    credential.write_text("only-a-fixture")
    fake_device = tmp_path / "fake-device"
    os.mkfifo(fake_device)
    socket_path = tmp_path / "fixture.sock"
    unrelated_package = str(metadata.distribution("pytest").locate_file("pytest"))
    monkeypatch.setenv("ROSCLAW_TEST_CREDENTIAL", "only-a-fixture")
    netns = os.readlink("/proc/self/ns/net")
    _checker_command(monkeypatch, f"""
import hashlib, json, os, socket, sys
request = sys.stdin.buffer.readline().rstrip(b'\\n')
subject = sys.stdin.buffer.read()
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
    try:
        connection.connect({str(socket_path)!r})
    except OSError:
        reached_socket = False
    else:
        reached_socket = True
print(json.dumps({{
    'request_digest': hashlib.sha256(request).hexdigest(),
    'subject_digest': hashlib.sha256(subject).hexdigest(),
    'verdict': 'UNKNOWN',
    'reason': 'ISOLATION_PROBE',
    'details': {{
        'credential_visible': os.path.exists({str(credential)!r}),
        'credentials_environment': 'ROSCLAW_TEST_CREDENTIAL' in os.environ,
        'device_visible': os.path.exists({str(fake_device)!r}) or os.path.exists('/dev/tty'),
        'socket_reachable': reached_socket,
        'host_network_namespace': os.readlink('/proc/self/ns/net') == {netns!r},
        'unrelated_package_visible': os.path.exists({str(unrelated_package)!r}),
        'startup_hooks_enabled': not bool(sys.flags.no_site),
    }},
    'toolchain_digest': None,
    'applicability': None,
}}))
""")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(socket_path))
        listener.listen(1)
        result = validation.validate(*replay_request)

    assert result["properties"][0]["reason"] == "ISOLATION_PROBE", result
    assert result["details"] == {
        "credential_visible": False,
        "credentials_environment": False,
        "device_visible": False,
        "socket_reachable": False,
        "host_network_namespace": False,
        "unrelated_package_visible": False,
        "startup_hooks_enabled": False,
    }


@requires_isolation
def test_running_replay_worker_can_be_cancelled(monkeypatch, replay_request):
    marker = f"replay-cancel-{os.getpid()}"
    monkeypatch.setattr(
        validation,
        "_worker_argv",
        lambda domain: ["-c", "import time; time.sleep(10)", marker],
    )
    cancel = Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        outcome = executor.submit(validation.validate, *replay_request, timeout_s=10, cancel=cancel)
        try:
            deadline = monotonic() + 4
            worker_pid = None
            while worker_pid is None and monotonic() < deadline:
                for process in Path("/proc").glob("[0-9]*/cmdline"):
                    try:
                        if (
                            marker.encode() in process.read_bytes().split(b"\x00")
                            and not Path(os.readlink(process.parent / "exe")).name.startswith("bwrap")
                        ):
                            worker_pid = int(process.parent.name)
                            break
                    except (PermissionError, ProcessLookupError, FileNotFoundError):
                        continue
                if worker_pid is None:
                    sleep(0.025)
            assert worker_pid is not None
        finally:
            cancel.set()
        result = outcome.result(timeout=3)
    assert result["verdict"] == "CANCELLED", result
    assert result["properties"][0]["reason"] == "VALIDATION_WORKER_CANCELLED"


def test_replay_fails_closed_without_namespace_provider(monkeypatch, replay_request):
    monkeypatch.setattr(validation.shutil, "which", lambda *_args, **_kwargs: None)
    result = validation.validate(*replay_request)
    assert result["verdict"] == "UNSUPPORTED"
    assert result["properties"][0]["reason"] == "VALIDATION_WORKER_ISOLATION_UNAVAILABLE"
    assert not result["provenance"]["execution_observed"]


def test_namespace_exit_is_required_before_accepting_a_result():
    """A successful supervisor exit by itself says nothing about its PID namespace."""
    if sys.platform != "linux":
        pytest.skip("Linux worker namespaces")
    # An empty launcher can exit 0 but never reports the namespace child.
    result = validation._run_worker(
        b"", b"", "ISOLATED", 2, None, argv=[sys.executable, "-c", "print('success')"]
    )
    assert isinstance(result, validation.CheckResult)
    assert result.verdict == "ERROR"
    assert result.reason == "VALIDATION_WORKER_CLEANUP_UNCONFIRMED"


@requires_isolation
@pytest.mark.parametrize("result", ["PASS", "CANCELLED", "TIMEOUT"])
def test_cleanup_failure_takes_priority_over_worker_outcome(monkeypatch, result):
    cancel = Event()
    if result == "CANCELLED":
        cancel.set()
    observed = []

    def unconfirmed(*args):
        observed.append(True)
        return False

    monkeypatch.setattr(validation, "_namespace_stopped", unconfirmed, raising=False)
    argv = validation._stdlib_namespace_argv(shutil.which("bwrap", path=os.defpath), [])
    result = validation._run_worker(
        b"", b"", "ISOLATED", 0.06 if result == "TIMEOUT" else 2, cancel,
        argv=[*argv, "-c", "import time; time.sleep(2)" if result == "TIMEOUT" else "print(1)"],
    )
    assert observed == [True]
    assert isinstance(result, validation.CheckResult)
    assert (result.verdict, result.reason) == ("ERROR", "VALIDATION_WORKER_CLEANUP_UNCONFIRMED")


@pytest.mark.parametrize(
    "marker", [b"", b"null", b'{"child-pid":true}', b'{"child-pid":-7}', b'{"child-pid":1}']
)
def test_cleanup_cannot_be_confirmed_from_invalid_launcher_report(marker):
    from io import BytesIO

    assert not validation._namespace_stopped(BytesIO(marker))


@pytest.mark.skipif(sys.platform != "linux", reason="Linux worker namespaces")
def test_cleanup_is_bounded_and_does_not_signal_reported_pid(monkeypatch):
    from io import BytesIO

    monkeypatch.setattr(validation, "_CLEANUP_SECONDS", 0.01)
    monkeypatch.setattr(os, "kill", lambda *_: pytest.fail("unexpected PID signal"))
    monkeypatch.setattr(os, "killpg", lambda *_: pytest.fail("unexpected group signal"))
    marker = BytesIO(json.dumps({
        "child-pid": os.getpid(), "mnt-namespace": 17, "pid-namespace": 18, "net-namespace": 19,
    }).encode())
    assert not validation._namespace_stopped(marker)


@requires_isolation
def test_formal_worker_cannot_see_host_files_or_control_socket(tmp_path, monkeypatch):
    _require_backend("FORMAL")
    credential = tmp_path / "synthetic"
    credential.write_text("private canary", encoding="utf-8")
    control = tmp_path / "control.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(control))
        server.listen(1)
        code = (
            "import json, os, socket, pathlib\n"
            f"p = pathlib.Path({str(credential)!r})\n"
            "with socket.socket(socket.AF_UNIX) as probe:\n"
            f"    reached = probe.connect_ex({str(control)!r}) == 0\n"
            "print(json.dumps([p.exists(), reached, "
            "'ROSCLAW_FIXTURE_SECRET' in os.environ, os.readlink('/proc/self/ns/net')]))\n"
        )
        monkeypatch.setenv("ROSCLAW_FIXTURE_SECRET", "unexported-test-fixture")
        monkeypatch.delenv("ROSCLAW_LEAN_HOME", raising=False)
        _checker_command(monkeypatch, code)
        result = validation._run_builtin_worker(b"", b"", "FORMAL", 3, None)
    assert isinstance(result, bytes)
    visible, reachable, inherited, network = json.loads(result)
    assert not (visible or reachable or inherited)
    assert network != os.readlink("/proc/self/ns/net")


def test_formal_worker_refuses_missing_isolation(monkeypatch):
    monkeypatch.setattr(validation.shutil, "which", lambda *_args, **_kwargs: None)
    result = validation._run_builtin_worker(b"", b"", "FORMAL", 3, None)
    assert isinstance(result, validation.CheckResult)
    assert result.verdict == "UNSUPPORTED"
    assert result.reason == "VALIDATION_WORKER_ISOLATION_UNAVAILABLE"


@pytest.mark.parametrize("prefix", ['"scope_id":"other",', '"assumption_digest":"unrelated",'])
def test_ambiguous_request_is_rejected_before_launch(replay_request, tmp_path, prefix, capsys):
    request, artifact = replay_request
    path = tmp_path / "request.json"
    path.write_text("{" + prefix + request.model_dump_json()[1:])
    assert validation.dispatch_validation_argv([str(path), str(artifact)]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "VALIDATION_REQUEST_INVALID"


def test_contradictory_worker_verdict_is_never_accepted(replay_request, monkeypatch):
    def response(header, content, *args):
        response = json.dumps({
            "request_digest": hashlib.sha256(header).hexdigest(),
            "subject_digest": hashlib.sha256(content).hexdigest(),
            "verdict": "PASS",
            "reason": "RECORDED_OBSERVATIONS_FOUND",
            "details": {"event_count": 1, "first_timestamp_ns": 20, "last_timestamp_ns": 20},
            "toolchain_digest": recording_toolchain_digest(),
            "applicability": "historical only",
        })
        return ('{"verdict":"FAIL",' + response[1:]).encode()

    monkeypatch.setattr(validation, "_run_builtin_worker", response)
    result = validation.validate(*replay_request)
    assert result["verdict"] == "ERROR", result
    assert result["properties"][0]["reason"] == "VALIDATION_WORKER_OUTPUT_INVALID"


def test_formal_audit_with_duplicate_severity_is_rejected():
    request = validation.ValidationRequest(
        schema_version="rosclaw.validation-request.v1", request_id="proof-a",
        scope_id="site-a", backend_id="lean", backend_version="4.19.0",
        evidence_kind="FORMAL_PROOF", subject_digest="0" * 64,
        assumption_digest=validation._CLAMP_ASSUMPTION_DIGEST,
        property_ids=["control.nat_clamp.upper_bound"],
        details={"theorem_digest": validation._CLAMP_THEOREM_DIGEST},
    )
    audit = json.dumps({
        "severity": "information",
        "data": "'rosclaw_clamp_bound' depends on axioms: [propext]",
    })
    response = validation._WorkerResponse(
        request_digest="0" * 64, subject_digest="0" * 64, verdict="PASS",
        reason="FORMAL_PROOF_CHECKED", toolchain_digest=validation._LEAN_TOOLCHAIN_DIGEST,
        applicability="Lean Nat model",
        details={
            **request.details,
            "axioms": ["propext"],
            "checker_output": '{"severity":"error",' + audit[1:],
        },
    )
    assert not validation._valid_proof_pass(request, response)


@requires_isolation
@pytest.mark.parametrize("domain", ["FORMAL", "SIMULATION"])
def test_builtin_checker_does_not_inherit_host_packages(domain, monkeypatch):
    _require_backend(domain)
    monkeypatch.delenv("ROSCLAW_LEAN_HOME", raising=False)
    unrelated = str(metadata.distribution("pytest").locate_file("pytest"))
    script = (
        "import sys, pathlib, importlib.util, json\n"
        "print(json.dumps([bool(sys.flags.no_site), "
        f"pathlib.Path({unrelated!r}).exists(), "
        "importlib.util.find_spec('pytest') is not None]))\n"
    )
    _checker_command(monkeypatch, script)
    result = validation._run_builtin_worker(b"", b"", domain, 3, None)
    assert isinstance(result, bytes)
    assert json.loads(result) == [True, False, False]


@requires_isolation
def test_isolated_worker_starts_only_once(monkeypatch):
    spawn = validation.subprocess.Popen
    calls = []

    def record(argv, **kwargs):
        calls.append(argv)
        return spawn(argv, **kwargs)

    monkeypatch.setattr(validation.subprocess, "Popen", record)
    result = validation._run_namespaced_worker([], ["-c", "print('ok')"], b"", b"", 3, None)
    assert result == b"ok\n"
    assert len(calls) == 1
    assert "--info-fd" in calls[0]


@requires_isolation
@pytest.mark.parametrize("domain", ["REPLAY", "FORMAL", "SIMULATION"])
@pytest.mark.parametrize("outcome", ["COMPLETED", "CANCELLED", "TIMEOUT"])
def test_builtin_worker_reaps_detached_session_before_return(domain, outcome, monkeypatch):
    _require_backend(domain)
    marker = f"verify-child-{os.getpid()}-{domain}-{outcome}"
    monkeypatch.delenv("ROSCLAW_LEAN_HOME", raising=False)
    _checker_command(monkeypatch, (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-I', '-S', '-c', 'import time; time.sleep(10)', "
        f"{marker!r}], start_new_session=True)\n"
        f"time.sleep({0.35 if outcome == 'COMPLETED' else 10})\n"
        "print('returned')\n"
    ))

    def live_child():
        for cmd in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                if marker.encode() in cmd.read_bytes().split(b"\x00"):
                    return True
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                pass
        return False

    cancel = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        checking = pool.submit(
            validation._run_builtin_worker, b"", b"", domain,
            1.5 if outcome == "TIMEOUT" else 5, cancel,
        )
        deadline = monotonic() + 4
        try:
            while not live_child() and not checking.done() and monotonic() < deadline:
                sleep(0.005)
            assert live_child()
            if outcome == "CANCELLED":
                cancel.set()
            result = checking.result(timeout=3)
            assert not live_child()
        finally:
            cancel.set()
    if outcome == "COMPLETED":
        assert result == b"returned\n"
    else:
        assert isinstance(result, validation.CheckResult) and result.verdict == outcome


@pytest.mark.parametrize("count, reason", [(0, "PLUGIN_MISSING"), (2, "PLUGIN_DUPLICATE")])
def test_formal_backend_is_checked_before_worker_launch(replay_request, monkeypatch, count, reason):
    request, artifact = replay_request
    request = request.model_copy(update={
        "backend_id": "lean", "backend_version": "4.19.0", "evidence_kind": "FORMAL_PROOF",
        "property_ids": ["control.nat_clamp.upper_bound"],
    })
    monkeypatch.setattr(metadata, "entry_points", lambda **kw: [object()] * count)
    monkeypatch.setattr(validation, "_run_builtin_worker", lambda *a: pytest.fail("checker started"))
    result = validation.validate(request, artifact)
    assert result["verdict"] == "UNSUPPORTED"
    assert result["properties"][0]["reason"] == reason
    assert result["details"] == ({"install": "rosclaw-sandbox-lean"} if count == 0 else {})


@pytest.mark.skipif(sys.platform != "linux", reason="Linux worker namespaces")
@pytest.mark.parametrize("name", ["mnt", "pid", "net"])
def test_incomplete_isolation_report_is_never_accepted(name):
    from io import BytesIO

    report = {"child-pid": 99999999, "mnt-namespace": 17, "pid-namespace": 18, "net-namespace": 19}
    report[f"{name}-namespace"] = os.stat(f"/proc/self/ns/{name}").st_ino
    assert not validation._namespace_stopped(BytesIO(json.dumps(report).encode()))


@requires_isolation
def test_standard_library_mounts_are_bounded_and_mask_package_trees(tmp_path, monkeypatch):
    # Use real package directories in the fixture even when the host's
    # interpreter was installed without global third-party packages.
    fake = tmp_path / "lib" / "python"
    fake.mkdir(parents=True)
    for n in range(250):
        (fake / f"module_{n}.py").touch()
    private = ["site-packages", "dist-packages"]
    for name in private:
        (fake / name).mkdir()
        (fake / name / "ambient.py").write_text("enabled = True")
    monkeypatch.setattr(validation.sysconfig, "get_path", lambda name: str(fake))
    argv = validation._stdlib_namespace_argv(shutil.which("bwrap", path=os.defpath), [])
    assert argv.count("--ro-bind") < 20
    for name in private:
        target = str(fake / name)
        i = argv.index(target)
        assert argv[i-1:i+3] == ["--tmpfs", target, "--remount-ro", target]


@requires_isolation
def test_system_interpreter_packages_are_not_visible():
    script = (
        "import sysconfig, pathlib, json\n"
        "p = pathlib.Path(sysconfig.get_path('stdlib'))\n"
        "print(json.dumps([list(map(str, (p/k).iterdir())) if (p/k).is_dir() else [] "
        "for k in ('site-packages','dist-packages')]))\n"
    )
    result = validation._run_namespaced_worker([], ["-c", script], b"", b"", 3, None)
    assert isinstance(result, bytes)
    assert json.loads(result) == [[], []]


@requires_isolation
def test_interpreter_package_alias_cannot_hide_mount_target(tmp_path, monkeypatch):
    fake = tmp_path / "lib"
    fake.mkdir()
    (fake / "site-packages").symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setattr(validation.sysconfig, "get_path", lambda name: str(fake))
    result = validation._run_namespaced_worker([], ["-c", "print('ran')"], b"", b"", 2, None)
    assert isinstance(result, validation.CheckResult)
    assert result.reason == "VALIDATION_WORKER_ISOLATION_UNAVAILABLE"


def test_request_snapshot_binds_every_field_during_check(monkeypatch, replay_request):
    request, artifact = replay_request
    expected = request.model_dump()
    digest = hashlib.sha256(validation.canonical_json(expected).encode()).hexdigest()

    def mutate(header, *_):
        assert json.loads(header) == expected
        request.scope_id = "other-site"
        request.request_id = "other-request"
        request.property_ids[0] = "other.property"
        request.assumption_digest = "b" * 64
        request.subject_digest = "c" * 64
        request.details["robot_id"] = "other-body"
        return validation.CheckResult("UNKNOWN", "FIXTURE")

    monkeypatch.setattr(validation, "_run_builtin_worker", mutate)
    report = validation.validate(request, artifact)
    assert report["request_digest"] == digest
    for name in ("scope_id", "request_id", "assumption_digest"):
        assert report[name] == expected[name]
    assert report["properties"][0]["property_id"] == expected["property_ids"][0]
    assert report["evidence"][0]["scope_id"] == expected["scope_id"]
    assert report["evidence"][0]["digest_sha256"] == expected["subject_digest"]


def test_job_result_is_a_detached_copy(monkeypatch, replay_request):
    monkeypatch.setattr(
        validation, "_run_builtin_worker",
        lambda *_: validation.CheckResult("UNKNOWN", "FIXTURE", {"measurements": [1]}),
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        job = validation.submit_validation(executor, *replay_request)
        first = job.result(timeout=3)
    first["verdict"] = first["properties"][0]["verdict"] = "PASS"
    first["details"]["measurements"].append(7)
    first["evidence"].clear()
    second = job.result()
    assert job.status() == second["verdict"] == second["properties"][0]["verdict"] == "UNKNOWN"
    assert second["details"] == {"measurements": [1]}
    assert len(second["evidence"]) == 1


@pytest.mark.parametrize("update", [{"scope_id": ""}, {"unknown_field": True}, {"property_ids": []}])
def test_invalid_envelope_cannot_reach_worker(monkeypatch, replay_request, update):
    request, artifact = replay_request
    monkeypatch.setattr(validation, "_run_builtin_worker", lambda *_: pytest.fail("invalid input"))
    with pytest.raises(ValueError):
        validation.validate(request.model_copy(update=update), artifact)


@pytest.mark.parametrize("value", [{1: "mixed"}, {"a": float("inf")}, {"b": float("nan")}])
def test_lossy_assumptions_do_not_reach_worker(monkeypatch, replay_request, value):
    request, artifact = replay_request
    request.details["input"] = value
    monkeypatch.setattr(validation, "_run_builtin_worker", lambda *_: pytest.fail("invalid input"))
    result = validation.validate(request, artifact)
    assert result["verdict"] == "FAIL"
    assert result["properties"][0]["reason"] == "VALIDATION_REQUEST_INVALID"
    assert not result["evidence"]


def test_queued_request_cannot_rebind_replaced_artifact(monkeypatch, replay_request):
    request, artifact = replay_request
    monkeypatch.setattr(validation, "_run_builtin_worker", lambda *_: pytest.fail("changed input"))
    with ThreadPoolExecutor(max_workers=1) as executor:
        gate = Event()
        executor.submit(gate.wait)
        try:
            job = validation.submit_validation(executor, request, artifact)
            artifact.write_bytes(b"replacement")
            request.subject_digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            request.scope_id = "other-site"
        finally:
            gate.set()
        result = job.result(timeout=3)
    assert job.status() == "FAIL" and result["scope_id"] == "site-a"
    assert result["properties"][0]["reason"] == "SUBJECT_DIGEST_MISMATCH"
    assert not result["evidence"]
