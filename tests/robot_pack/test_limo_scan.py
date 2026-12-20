"""Diagnostic scan sampling must not give the caller actuator access."""

import json
import subprocess
import sys
import time

import pytest

from rosclaw.daemon import cli
from rosclaw.daemon.client import DaemonClient, DaemonRequestError
from rosclaw.daemon.server import _ALLOWED_METHODS, RosclawDaemon
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.robot_pack.limo_observation import LimoScanCollector
from rosclaw.robot_pack.runtime_loader import RobotPackRuntimeError
from tests.robot_pack.test_limo_observation import create_adapter, install_fixture


def reply():
    now = time.time()
    secs, nsecs = divmod(int((now - 0.2) * 1e9), 10**9)
    return {
        "protocol": "rosclaw.limo.readiness-worker.v1",
        "ok": True,
        "observation": "laser_scan",
        "received_wall_time": now,
        "message": {
            "header": {"seq": 2, "frame_id": "laser_link", "stamp": {"secs": secs, "nsecs": nsecs}},
            "angle_min": -1.0,
            "angle_max": 1.0,
            "angle_increment": 0.5,
            "scan_time": 0.1,
            "time_increment": 0.02,
            "range_min": 0.1,
            "range_max": 10.0,
            "ranges": [0.01, 1.0, "inf", 0.42, 12.0],
        },
    }


def test_scan_is_bounded_and_preserves_the_source_stamp():
    sample = reply()
    state = LimoScanCollector.decode("limo", sample)
    assert state.source == "ros1:limo_scan"
    assert state.raw["source_time"] == sample["message"]["header"]["stamp"]
    assert state.timestamp == pytest.approx(sample["received_wall_time"] - 0.2, abs=0.001)
    assert state.raw["scan"]["nearest_return_m"] == 0.42
    assert state.raw["scan"]["valid_count"] == 2
    assert state.raw["scan"]["sample_count"] == 5
    assert state.raw["scan"]["frame_id"] == "laser_link"
    assert "ranges" not in json.dumps(state.raw)


@pytest.mark.parametrize(
    "field,value",
    [
        ("header.stamp.secs", 0),
        ("header.stamp.nsecs", True),
        ("header.frame_id", ""),
        ("ranges", []),
        ("ranges", [False] * 5),
        ("ranges", [float("nan")] * 5),
        ("ranges", ["inf"] * 5),
        ("ranges", [1.0] * 8193),
        ("ranges", ["1.0"] * 5),
        ("range_min", -1),
        ("range_max", 0.01),
        ("angle_increment", 0),
        ("angle_max", float("inf")),
    ],
)
def test_scan_rejects_unusable_samples(field, value):
    sample = reply()
    part = sample["message"]
    for name in field.split(".")[:-1]:
        part = part[name]
    part[field.split(".")[-1]] = value
    with pytest.raises((TypeError, ValueError)):
        LimoScanCollector.decode("limo", sample)


def test_scan_rejects_future_source_time():
    sample = reply()
    sample["message"]["header"]["stamp"]["secs"] += 600
    with pytest.raises(ValueError, match="Inconsistent laser timestamp"):
        LimoScanCollector.decode("limo", sample)


def test_observation_option_shared_by_both_launchers(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "run_daemon", lambda **kw: seen.append(kw) or 0)
    assert cli.main(["--observe-only", "limo-scan"]) == 0
    assert cli.dispatch_daemon_argv(["daemon", "serve", "--observe-only", "limo-scan"]) == 0
    assert [kw["observe_only"] for kw in seen] == ["limo-scan"] * 2


@pytest.mark.parametrize("bound_endpoint", ["fixture", "other"])
def test_scan_socket_only_serves_diagnostics(tmp_path, monkeypatch, bound_endpoint, capsys):
    source, _ = create_adapter(tmp_path)
    path = source / LimoScanCollector.worker
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"""import json, os, sys, time
def main():
    request=json.load(sys.stdin)
    assert request=={LimoScanCollector.request!r}
    assert os.environ["HOME"] == os.environ["ROS_LOG_DIR"]
    data={reply()!r}
    now=time.time()
    data["received_wall_time"]=now
    data["message"]["header"]["stamp"]={{"secs":int(now)-1,"nsecs":0}}
    print(json.dumps(data))
    return 0
if __name__=="__main__": sys.exit(main())
"""
    )
    git = ["git", "-C", str(source)]
    subprocess.run([*git, "add", "--", str(LimoScanCollector.worker)], check=True)
    subprocess.run(
        [
            *git,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.org",
            "commit",
            "-qm",
            "Scan fixture",
        ],
        check=True,
    )
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    instance = install_fixture((source, revision), tmp_path, monkeypatch, bound_endpoint)
    # A different signed digest may not opt itself into the legacy worker.
    with pytest.raises(RobotPackRuntimeError, match="signed Limo"):
        cli.build_daemon_runtime(instance.instance_id, observe_only="limo-scan")
    monkeypatch.setattr(
        "rosclaw.robot_pack.runtime_loader._LIMO_SCAN_PACK_DIGEST", instance.pack.manifest_digest
    )

    class FixtureScan(LimoScanCollector):
        def __init__(self, *args, **kwargs):
            assert kwargs.pop("python_executable") == "/usr/bin/python2"
            super().__init__(*args, python_executable=sys.executable, **kwargs)

    monkeypatch.setattr("rosclaw.robot_pack.limo_observation.LimoScanCollector", FixtureScan)
    runtime = cli.build_daemon_runtime(instance.instance_id, observe_only="limo-scan")
    service = DaemonControlPlane(runtime=runtime)
    socket = tmp_path / "scan.sock"
    daemon = RosclawDaemon(service=service, socket_path=socket)
    try:
        daemon.start()
        client = DaemonClient(socket_path=socket, timeout_sec=1)
        status = client.get_runtime_status()
        assert status["observe_only"] == "limo-scan"
        assert not status["registered_executors"]
        assert service.ledger is None
        inventory = client.get_capability_inventory()
        assert inventory["body"]["actuation"] == "forbidden"
        assert inventory["capabilities"]
        for entry in inventory["capabilities"].values():
            assert entry["status"] == "disabled"
            assert entry["registered_modes"] == []
        for method in _ALLOWED_METHODS - {
            "runtime.shutdown",
            "observation.robot_state",
            "runtime.status",
            "capability.inventory",
        }:
            with pytest.raises(DaemonRequestError) as rejected:
                client.call(method)
            assert rejected.value.code == "OBSERVATION_ONLY", method
        if bound_endpoint == "other":
            assert runtime.sense is None
            assert (
                inventory["observation"]["reason"]
                == "OBSERVATION_ENDPOINT_UNCONFIGURED_OR_MISMATCHED"
            )
            return
        # The client handles startup without asking the agent to poll.
        observation = client.get_robot_state()
        assert observation["mode"] == "diagnostic" and observation["trust_level"] == "DIAGNOSTIC"
        assert observation["readiness"] == observation["body_sense"] == {}
        assert observation["usable_for_real_execution"] is False
        assert set(observation["body_state"]) == {"robot_id", "timestamp", "raw", "source"}
        assert observation["body_state"]["raw"]["scan"]["valid_count"] == 2
        capsys.readouterr()
        assert (
            cli.dispatch_daemon_argv(["daemon", "robot-state", "--socket", str(socket), "--json"])
            == 0
        )
        assert json.loads(capsys.readouterr().out)["mode"] == "diagnostic"
        monkeypatch.setattr(runtime.sense, "observation_freshness", lambda state: (True, 2501))
        with pytest.raises(DaemonRequestError) as stale:
            client.get_robot_state()
        assert stale.value.code == "STALE_OBSERVATION"
        assert client.get_runtime_status()["hardware_actions_executed"] == 0
    finally:
        daemon.stop()
        service.close()
        runtime.stop()


@pytest.mark.parametrize(
    "args",
    [
        ["--ledger", "unwanted"],
        ["--ledger-key", "unwanted"],
        ["--socket", "/run/rosclaw/rosclawd.sock"],
        ["--receipt-feed-dir", "unwanted", "--receipt-feed-scope", "fixture"],
    ],
)
def test_observer_refuses_control_resources(tmp_path, monkeypatch, args):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setattr(
        cli, "build_daemon_runtime", lambda *args, **kw: pytest.fail("unexpected startup")
    )
    assert cli.main(["--observe-only", "limo-scan", *args]) == 1


@pytest.mark.parametrize(
    "failure,code",
    [
        ("ImportError: environment detail", "OBSERVATION_DEPENDENCY_UNAVAILABLE"),
        ("ROSException: topic detail", "OBSERVATION_TOPIC_UNAVAILABLE"),
        ("timeout", "OBSERVATION_TIMEOUT"),
        ("unrecognized detail", "STATE_PROVENANCE_UNAVAILABLE"),
    ],
)
def test_worker_failures_report_only_known_diagnostics(monkeypatch, tmp_path, failure, code):
    from rosclaw.core.event_bus import EventBus
    from rosclaw.sense.config import SenseConfig
    from rosclaw.sense.observation import SenseObservationError, project_robot_state
    from rosclaw.sense.runtime import SenseRuntime

    def fail(*args, **kwargs):
        if failure == "timeout":
            raise TimeoutError
        return 1, json.dumps({"ok": False, "error": failure})

    monkeypatch.setattr(
        "rosclaw.robot_pack.limo_observation.locked_worker_source", lambda *a: "fixture"
    )
    monkeypatch.setattr(LimoScanCollector, "_exchange", fail)
    collector = LimoScanCollector(
        "limo", tmp_path, "fixture", max_age_ms=2500, python_executable="fixture", environment={}
    )
    runtime = SenseRuntime(
        SenseConfig(collector=collector.name, publish_events=False),
        EventBus(),
        collector=collector,
        observation_max_age_ms=2500,
    )
    runtime.tick()
    with pytest.raises(SenseObservationError) as error:
        project_robot_state(runtime, "limo")
    assert error.value.code == code
    assert failure not in str(error.value)


@pytest.fixture
def scan_process(tmp_path, monkeypatch):
    from rosclaw.robot_pack import limo_observation

    log = tmp_path / "calls"
    script = f"""import json, os, sys, time
def main():
    assert json.load(sys.stdin)=={LimoScanCollector.request!r}
    with open({str(log)!r}, 'a') as f:
        print(os.getpid(), os.environ['HOME'], file=f)
    mode=open({str(tmp_path / "mode")!r}).read()
    if mode=='hang': time.sleep(30)
    if mode=='exit': sys.exit(1)
    if mode=='oversize': print('x'*300000); return 0
    if mode=='partial': sys.stdout.write('{{'); sys.stdout.flush(); time.sleep(30)
    if mode=='topic':
        print(json.dumps(dict(ok=False,error='ROSException: fixture')))
        return 1
    data={reply()!r}
    now=time.time_ns()
    data["received_wall_time"]=time.time()
    data["message"]["header"]["stamp"]=dict(zip(('secs','nsecs'),divmod(now,10**9)))
    print(json.dumps(data))
    return 0
if __name__=='__main__': sys.exit(main())
"""
    monkeypatch.setattr(limo_observation, "locked_worker_source", lambda *args: script)
    mode = tmp_path / "mode"
    mode.write_text("normal")
    collector = LimoScanCollector(
        "limo",
        tmp_path,
        "fixture",
        max_age_ms=2500,
        python_executable=sys.executable,
        environment={},
    )
    collector.start()
    try:
        yield collector, log, mode
    finally:
        collector.stop()


def test_scans_are_requested_once_per_tick_and_reuse_only_the_sensor_process(scan_process):
    from pathlib import Path

    collector, log, mode = scan_process
    first = collector.collect()
    mode.write_text("topic")
    with pytest.raises(ValueError, match="OBSERVATION_TOPIC_UNAVAILABLE"):
        collector.collect()
    mode.write_text("normal")
    assert collector.collect().timestamp > first.timestamp
    calls = log.read_text().splitlines()
    assert len(calls) == 3 and len(set(calls)) == 1
    collector.stop()
    collector.stop()
    assert not Path(calls[0].split(" ", 1)[1]).exists()
    with pytest.raises(ValueError):
        collector.collect()
    collector.start()
    collector.collect()
    assert log.read_text().splitlines()[-1] != calls[0]


@pytest.mark.parametrize("mode_name", ["hang", "exit", "partial", "oversize"])
def test_scan_failures_discard_the_channel_without_retry(scan_process, mode_name):
    collector, log, mode = scan_process
    collector.collect()
    collector.worker_timeout_sec = 0.3
    mode.write_text(mode_name)
    code = "TIMEOUT" if mode_name in {"hang", "partial"} else "WORKER_UNAVAILABLE"
    with pytest.raises(ValueError, match="OBSERVATION_" + code):
        collector.collect()
    assert len(log.read_text().splitlines()) == 2
    mode.write_text("normal")
    collector.collect()
    first, second, last = log.read_text().splitlines()
    assert first == second and second != last


def test_shutdown_interrupts_stalled_scan_startup(scan_process):
    from rosclaw.core.event_bus import EventBus
    from rosclaw.sense.config import SenseConfig
    from rosclaw.sense.runtime import SenseRuntime

    collector, log, mode = scan_process
    mode.write_text("hang")
    runtime = SenseRuntime(SenseConfig(collector=collector.name), EventBus(), collector=collector)
    runtime.initialize()
    runtime.start()
    try:
        deadline = time.monotonic() + 4
        while not log.exists():
            assert time.monotonic() < deadline
            time.sleep(0.01)
    finally:
        before = time.monotonic()
        runtime.stop()
    assert time.monotonic() - before < 2
    assert not runtime._thread.is_alive()


def test_wait_is_bounded_and_only_retries_a_first_sample(tmp_path, monkeypatch):
    from unittest.mock import Mock

    client = DaemonClient(socket_path=tmp_path / "observe.sock")
    starting = DaemonRequestError("OBSERVATION_STARTING", "waiting")
    read = Mock(side_effect=[starting, _diagnostic_reply()])
    monkeypatch.setattr(client, "call", read)
    assert client.get_robot_state()["mode"] == "diagnostic"
    assert read.call_count == 2
    assert all(args.args[0] == "observation.robot_state" for args in read.call_args_list)
    for code in ("STALE_OBSERVATION", "OBSERVATION_TIMEOUT", "OBSERVATION_TOPIC_UNAVAILABLE"):
        read.reset_mock(side_effect=True)
        read.side_effect = DaemonRequestError(code, "failed")
        with pytest.raises(DaemonRequestError) as failure:
            client.get_robot_state()
        assert failure.value.code == code and read.call_count == 1
    read.reset_mock(side_effect=True)
    read.side_effect = starting
    with pytest.raises(DaemonRequestError) as failure:
        client.get_robot_state(wait_for_first_sec=0)
    assert failure.value.code == "OBSERVATION_STARTING" and read.call_count == 1
    with pytest.raises(DaemonRequestError) as failure:
        client.get_robot_state(wait_for_first_sec=0.02)
    assert failure.value.code == "OBSERVATION_STARTING" and read.call_count == 2


def test_first_scan_pending_is_not_an_invalid_observation(scan_process):
    from rosclaw.core.event_bus import EventBus
    from rosclaw.sense.config import SenseConfig
    from rosclaw.sense.observation import SenseObservationError, project_robot_state
    from rosclaw.sense.runtime import SenseRuntime

    collector, log, mode = scan_process
    runtime = SenseRuntime(
        SenseConfig(collector=collector.name, update_hz=0),
        EventBus(),
        collector=collector,
        observation_max_age_ms=2500,
    )
    with pytest.raises(SenseObservationError) as exc:
        project_robot_state(runtime, "limo")
    assert exc.value.code == "OBSERVATION_STARTING"
    assert not log.exists()
    runtime.initialize()
    runtime.tick()
    assert project_robot_state(runtime, "limo")["mode"] == "diagnostic"
    runtime.stop()
    runtime.initialize()
    assert runtime.get_latest_state() is None and runtime.get_body_sense() is None
    mode.write_text("hang")
    collector.startup_timeout_sec = 0.2
    runtime.tick()
    with pytest.raises(SenseObservationError) as exc:
        project_robot_state(runtime, "limo")
    assert exc.value.code == "OBSERVATION_TIMEOUT"
    runtime.stop()


@pytest.mark.parametrize("value", [True, -1, 31, float("inf"), float("nan"), None])
def test_first_sample_budget_rejected_before_read(tmp_path, monkeypatch, value):
    from rosclaw.daemon.client import DaemonClientError

    client = DaemonClient(socket_path=tmp_path / "observe.sock")
    monkeypatch.setattr(client, "call", lambda *a, **kw: pytest.fail("unexpected RPC"))
    with pytest.raises(DaemonClientError) as exc:
        client.get_robot_state(wait_for_first_sec=value)
    assert exc.value.code == "INVALID_ARGUMENT"


def _diagnostic_reply():
    data = LimoScanCollector.decode("limo", reply()).to_dict()
    return {
        "mode": "diagnostic",
        "execution_mode": "UNKNOWN",
        "observation_owner": "rosclawd",
        "daemon_instance_id": "fixture",
        "robot_id": "limo",
        "trust_level": "DIAGNOSTIC",
        "usable_for_real_execution": False,
        "is_stale": False,
        "age_ms": 203,
        "body_sense": {},
        "readiness": {},
        "body_state": {key: data[key] for key in ("robot_id", "timestamp", "source", "raw")},
    }


@pytest.mark.parametrize("case", [
    "missing", "different_body", "timestamp", "zero_scan", "frame", "nan", "bool_time", "old",
    "delayed", "readiness", "wrong_clock", "stamp", "order", "valid_count", "late_receive",
])
def test_sdk_rejects_damaged_or_delayed_diagnostics_without_retry(tmp_path, monkeypatch, case):
    from unittest.mock import Mock

    from rosclaw.daemon.client import DaemonClientError

    client = DaemonClient(socket_path=tmp_path / "observe.sock")
    report = _diagnostic_reply()
    from rosclaw.contracts.observation import valid_observation

    assert valid_observation(report, now=time.time())
    body = report["body_state"]
    raw = body["raw"]
    if case == "missing":
        del report["robot_id"]
    elif case == "different_body":
        body["robot_id"] = "other"
    elif case == "timestamp":
        body["timestamp"] -= 0.5
    elif case == "zero_scan":
        raw["scan"]["valid_count"] = 0
    elif case == "frame":
        raw["scan"]["frame_id"] = " "
    elif case == "nan":
        raw["scan"]["nearest_return_m"] = float("nan")
    elif case == "bool_time":
        report["age_ms"] = True
    elif case == "old":
        report["age_ms"] = 2501
    elif case == "delayed":
        raw["source_time"]["secs"] -= 3
        body["timestamp"] -= 3
        raw["received_wall_time"] -= 3
    elif case == "readiness":
        report["readiness"] = {"overall_status": "ready"}
    elif case == "wrong_clock":
        raw["source_clock"] = "ros_wall"
    elif case == "stamp":
        raw["source_time"]["nsecs"] = -1
    elif case == "order":
        raw["received_wall_time"] = body["timestamp"] - 0.1
    elif case == "valid_count":
        raw["scan"]["valid_count"] = True
    elif case == "late_receive":
        raw["received_wall_time"] += 3
    read = Mock(return_value=report)
    monkeypatch.setattr(client, "call", read)
    with pytest.raises(DaemonClientError) as error:
        client.get_robot_state()
    assert error.value.code == "STATE_PROVENANCE_UNAVAILABLE"
    read.assert_called_once()
