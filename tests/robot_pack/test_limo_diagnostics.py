"""Joint observation has no actuator, readiness, or clock fallback."""

import asyncio
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from rosclaw.contracts.observation import diagnostic_provenance
from rosclaw.daemon import cli
from rosclaw.daemon.client import DaemonClient, DaemonRequestError, project_daemon_status
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.mcp.adapters.runtime_client import RuntimeClient
from rosclaw.robot_pack import limo_observation
from rosclaw.robot_pack.runtime_loader import RobotPackRuntimeError
from tests.robot_pack.test_limo_observation import WORKER, create_adapter, install_fixture
from tests.robot_pack.test_limo_scan import reply

PROTOCOL = "rosclaw.limo.diagnostics.v1"


def joint():
    laser = reply()
    now = int(laser["received_wall_time"] * 1_000_000_000)

    def stamp(age):
        secs, nsecs = divmod(now - age, 10**9)
        return {"secs": secs, "nsecs": nsecs}

    return {
        "protocol": PROTOCOL,
        "ok": True,
        "scan": laser["message"],
        "odometry": {
            "source_time": stamp(300_000_000),
            "parent_frame": "odom",
            "child_frame": "base_link",
            "linear": [0.1, 0, 0],
            "angular": [0, 0, 0.2],
        },
        "pose": {
            "parent_frame": "map",
            "child_frame": "base_link",
            "source_clock": "ros_wall",
            "source_time": stamp(120_000_000),
            "received_ros_time": stamp(0),
            "received_wall_time": laser["received_wall_time"],
            "source_age_sec": 0.12,
            "translation": {"x": 1, "y": 2, "z": 0},
            "rotation": {"x": 0, "y": 0, "z": 0, "w": 1, "yaw_rad": 0},
        },
    }


@pytest.mark.parametrize(
    "case",
    ["stale", "skew", "future", "frame", "nonfinite", "clock", "age", "scan", "extra", "zero"],
)
def test_joint_rejects_invalid_constituent(case):
    data = joint()
    odom = data["odometry"]
    if case == "stale":
        odom["source_time"]["secs"] -= 3
    if case == "skew":
        odom["source_time"]["secs"] -= 1
    if case == "future":
        odom["source_time"]["secs"] += 1
    if case == "frame":
        odom["child_frame"] = "wheel"
    if case == "nonfinite":
        odom["linear"][1] = float("nan")
    if case == "clock":
        data["pose"]["source_clock"] = "ros_sim"
    if case == "age":
        data["pose"]["source_age_sec"] = 0
    if case == "scan":
        data["scan"]["ranges"] = []
    if case == "extra":
        data["readiness"] = {"navigation": True}
    if case == "zero":
        data["scan"]["header"]["stamp"] = {"secs": 0, "nsecs": 0}
    with pytest.raises(ValueError):
        limo_observation.LimoDiagnosticsCollector.decode("limo", data, max_age_ms=2500)


def test_pose_contract_alone_cannot_open_diagnostics(tmp_path, monkeypatch):
    instance = install_fixture(create_adapter(tmp_path), tmp_path, monkeypatch)
    with pytest.raises(RobotPackRuntimeError, match="diagnostics"):
        cli.build_daemon_runtime(instance.instance_id, observe_only="limo-diagnostics")


def test_signed_observer_joint_samples_over_daemon_and_mcp(tmp_path, monkeypatch):
    source, _ = create_adapter(tmp_path)
    (source / WORKER).write_text(
        """
import sys,json,time

def serve_diagnostics():
    data= """
        + repr(joint())
        + """
    while sys.stdin.read(1)=="?":
        now=time.time_ns()
        def stamp(age):
            secs,nsecs=divmod(now-age,10**9)
            return {"secs":secs,"nsecs":nsecs}
        data["pose"].update(source_time=stamp(120_000_000), received_ros_time=stamp(0),
                            received_wall_time=now/1_000_000_000)
        data["odometry"]["source_time"]=stamp(300_000_000)
        data["scan"]["header"]["stamp"]=stamp(200_000_000)
        print("0"+json.dumps(data),flush=True)
"""
    )
    git = ["git", "-C", str(source)]
    subprocess.run(
        [
            *git,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.org",
            "commit",
            "-qam",
            "Joint channel",
        ],
        check=True,
    )
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    instance = install_fixture((source, revision), tmp_path, monkeypatch, diagnostics=PROTOCOL)

    class Fixture(limo_observation.LimoDiagnosticsCollector):
        def __init__(self, *args, **kwargs):
            assert kwargs.pop("python_executable") == "/usr/bin/python2"
            super().__init__(*args, python_executable=sys.executable, **kwargs)

    monkeypatch.setattr(limo_observation, "LimoDiagnosticsCollector", Fixture)
    runtime = cli.build_daemon_runtime(instance.instance_id, observe_only="limo-diagnostics")
    service = DaemonControlPlane(runtime=runtime)
    sock = tmp_path / "joint.sock"
    server = RosclawDaemon(service=service, socket_path=sock)
    try:
        server.start()
        client = DaemonClient(socket_path=sock)
        status = client.get_runtime_status()
        assert project_daemon_status(status)["observe_only"] == "limo-diagnostics"
        assert not status["registered_executors"] and service.ledger is None
        assert client.get_capability_inventory()["body"]["actuation"] == "forbidden"
        with pytest.raises(DaemonRequestError, match="diagnostic") as denied:
            client.call("action.request")
        assert denied.value.code == "OBSERVATION_ONLY"
        mcp = RuntimeClient(
            project_root=Path(tmp_path),
            robot_id=instance.instance_id,
            runtime_profile={},
            daemon_client=client,
            tool_profile="harness",
        )
        state = asyncio.run(mcp.get_robot_state())
        assert state["mode"] == "diagnostic" and state["usable_for_real_execution"] is False
        assert state["readiness"] == state["body_sense"] == {}
        body = state["body_state"]
        raw = body["raw"]
        assert body["source"] == "ros1:limo_diagnostics"
        assert (
            raw["source_clock"] == "ros_wall"
            and raw["source_time"] == raw["odometry"]["source_time"]
        )
        assert raw["scan"]["nearest_return_m"] == 0.42 and "ranges" not in raw["scan"]
        assert raw["pose"]["translation"]["x"] == 1
        assert raw["odometry"]["linear"] == [0.1, 0, 0]
        assert raw["source_span_ns"] == 180_000_000
    finally:
        server.stop()
        service.close()
        runtime.stop()


def test_regression_of_one_stream_invalidates_joint_read(tmp_path):
    collector = limo_observation.LimoDiagnosticsCollector(
        "fixture",
        *create_adapter(tmp_path),
        max_age_ms=2500,
        python_executable=sys.executable,
        environment={},
    )
    data = joint()
    body = collector._state_from_reply(data).to_dict()
    assert diagnostic_provenance(body)
    forged = deepcopy(body)
    forged["raw"]["source_time"] = forged["raw"]["pose"]["source_time"]
    assert not diagnostic_provenance(forged)
    data["scan"]["header"]["stamp"] = data["odometry"]["source_time"]
    with pytest.raises(ValueError, match="regressed"):
        collector._state_from_reply(data)
