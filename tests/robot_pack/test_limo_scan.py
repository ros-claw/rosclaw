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
request=json.load(sys.stdin)
assert request=={LimoScanCollector.request!r}
assert os.environ["HOME"] == os.environ["ROS_LOG_DIR"]
data={reply()!r}
now=time.time()
data["received_wall_time"]=now
data["message"]["header"]["stamp"]={{"secs":int(now)-1,"nsecs":0}}
print(json.dumps(data))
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
        end = time.monotonic() + 4
        while True:
            try:
                observation = client.get_robot_state()
                break
            except DaemonRequestError as exc:
                assert exc.code == "STATE_PROVENANCE_UNAVAILABLE" and time.monotonic() < end
                time.sleep(0.05)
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
            raise subprocess.TimeoutExpired("worker", 4)
        return subprocess.CompletedProcess(
            [], 1, stdout=json.dumps({"ok": False, "error": failure})
        )

    monkeypatch.setattr(
        "rosclaw.robot_pack.limo_observation.locked_worker_source", lambda *a: "fixture"
    )
    monkeypatch.setattr(subprocess, "run", fail)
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
