"""An RPC reply can never stand in for observing a specific robot at rest."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from rosclaw.connectors.ros.cli.ros_cli import cmd_ros_emergency_stop
from rosclaw.connectors.ros.mcp import register_ros_tools
from rosclaw.daemon.cli import dispatch_daemon_argv
from rosclaw.daemon.client import DaemonClient, DaemonResponseLostError
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.mcp.adapters.runtime_client import RuntimeClient
from rosclaw.mcp.tools import ToolSession, emergency_stop, tool_session
from tests.connectors.ros.test_mcp_tools import FakeMCP
from tests.daemon.test_cli import _runtime


class Driver:
    calls = 0

    def emergency_stop(self):
        self.calls += 1
        return {
            "acknowledged": True,
            "execution_mode": "REAL",
            "verification_source": "test-only",
            "observed_at": datetime.now(UTC).isoformat(),
            "observed_velocity": 0.0,
            "physical_stop_observed": True,
        }


@pytest.fixture
def live(tmp_path):
    runtime = _runtime()
    driver = Driver()
    runtime.register_driver("arm", driver)
    socket = tmp_path / "daemon.sock"
    service = DaemonControlPlane(runtime=runtime)
    daemon = RosclawDaemon(service=service, socket_path=socket)
    daemon.start()
    try:
        yield driver, DaemonClient(socket_path=socket)
    finally:
        daemon.stop()


@pytest.mark.parametrize("reason", ["", "   ", "停" * 2048, "\ud800"])
def test_human_annotation_cannot_prevent_emergency_dispatch(live, reason):
    driver, daemon = live
    receipt = daemon.emergency_stop(reason, timeout_sec=float("nan"))
    assert receipt["ok"] is True
    assert 0 < len(receipt["reason"].strip()) <= 1024
    assert driver.calls == 1


async def test_emergency_does_not_require_composing_a_reason(live, capsys):
    driver, daemon = live
    client = RuntimeClient(
        project_root=None,
        robot_id="cli-test",
        runtime_profile={},
        daemon_client=daemon,
        tool_profile="harness",
    )
    token = tool_session.set(ToolSession(client=client))
    try:
        assert json.loads(await emergency_stop())["data"]["stopped"] is True
    finally:
        tool_session.reset(token)
        await client.aclose()
    assert (
        dispatch_daemon_argv(
            ["daemon", "emergency-stop", "--socket", str(daemon.socket_path), "--json"]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["stopped"] is True
    assert driver.calls == 2


async def invoke(daemon, expected="cli-test"):
    client = RuntimeClient(
        project_root=None,
        robot_id=expected,
        runtime_profile={},
        daemon_client=daemon,
        tool_profile="harness",
    )
    token = tool_session.set(ToolSession(client=client))
    try:
        return json.loads(await emergency_stop("operator halt"))
    finally:
        tool_session.reset(token)
        await client.aclose()


async def test_only_actual_driver_target_and_authenticated_daemon_are_confirmed(live, capsys):
    driver, daemon = live
    status = daemon.get_runtime_status()
    result = await invoke(daemon)
    assert result["ok"] is True
    receipt = result["data"]
    assert receipt["robot_id"] == status["robot_id"] == "cli-test"
    assert receipt["daemon_instance_id"] == status["daemon_instance_id"]
    assert receipt["stopped"] is True and receipt["physical_stop_observed"] is True
    assert "daemon_peer" not in receipt and "authenticated_peer" not in receipt
    assert (
        dispatch_daemon_argv(
            [
                "daemon",
                "emergency-stop",
                "--socket",
                str(daemon.socket_path),
                "--reason",
                "operator halt",
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["stopped"] is True
    args = SimpleNamespace(_daemon_client=daemon, robot_id="cli-test", json=True)
    assert cmd_ros_emergency_stop(args) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    mcp = FakeMCP()
    register_ros_tools(mcp, daemon_client=daemon)
    assert mcp.tools["ros_emergency_stop"]("cli-test")["ok"] is True
    assert driver.calls == 4


async def test_wrong_body_is_detected_after_stopping_the_connected_target(live, capsys):
    driver, daemon = live
    result = await invoke(daemon, expected="other")
    assert result["ok"] is False
    assert result["error"]["code"] == "STOP_TARGET_MISMATCH"
    assert result["data"]["robot_id"] == "cli-test"
    assert result["data"]["requested_robot_id"] == "other"
    assert result["data"]["stopped"] is False
    args = SimpleNamespace(_daemon_client=daemon, robot_id="other", json=True)
    assert cmd_ros_emergency_stop(args) != 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["robot_id"] == "cli-test" and payload["requested_robot_id"] == "other"
    mcp = FakeMCP()
    register_ros_tools(mcp, daemon_client=daemon)
    payload = mcp.tools["ros_emergency_stop"]("other")
    assert payload["ok"] is False
    assert payload["robot_id"] == "cli-test"
    assert payload["requested_robot_id"] == "other"
    assert driver.calls == 3


@pytest.mark.parametrize(
    "fault",
    ["sim", "unknown", "old", "reason", "source", "value", "partial", "feedback", "wrong_ack"],
)
async def test_clients_reject_former_stop_false_positives(fault, monkeypatch, capsys):
    runtime = _runtime()
    runtime.register_driver("arm", Driver())
    original = runtime.request_emergency_stop("operator halt").to_dict()
    daemon = DaemonClient()
    calls = []

    def response(method, params, **kwargs):
        assert method == "safety.emergency_stop"
        calls.append(params)
        data = dict(
            original,
            robot_id="cli-test",
            daemon_instance_id="test",
            stop_call_id=params["stop_call_id"],
            reason=params["reason"],
            requested_source=params["source"],
        )
        if fault == "sim":
            data.update(execution_mode="SIMULATION", mode="simulation")
        elif fault == "unknown":
            data["execution_mode"] = "UNKNOWN"
        elif fault == "old":
            data.pop("driver_results")
        elif fault == "reason":
            data["reason"] = "unrelated"
        elif fault == "source":
            data["requested_source"] = "another"
        elif fault == "value":
            data["physical_stop_observed"] = "false"
        elif fault == "partial":
            data["unacknowledged_drivers"] = ["second"]
        elif fault == "feedback":
            data["driver_results"] = {"arm": {"physical_stop_observed": True}}
        elif fault == "wrong_ack":
            data["driver_acknowledged"] = False
        return data

    monkeypatch.setattr(daemon, "call", response)
    monkeypatch.setattr("rosclaw.daemon.cli._client", lambda _args: daemon)
    sdk = daemon.emergency_stop("halt")
    assert sdk["stopped"] is False
    assert sdk["physical_stop_observed"] is False
    assert sdk["trust_level"] != "VERIFIED"
    assert sdk["final_status"] != "PHYSICALLY_VERIFIED"
    assert dispatch_daemon_argv(["daemon", "emergency-stop", "--reason", "halt", "--json"]) == 3
    assert json.loads(capsys.readouterr().out)["stopped"] is False
    result = await invoke(daemon)
    assert result["ok"] is False
    assert result["data"]["stopped"] is False
    assert result["error"]["code"] == "STOP_UNVERIFIED"
    mcp = FakeMCP()
    register_ros_tools(mcp, daemon_client=daemon)
    assert mcp.tools["ros_emergency_stop"]("cli-test")["ok"] is False
    assert (
        cmd_ros_emergency_stop(
            SimpleNamespace(_daemon_client=daemon, robot_id="cli-test", json=True)
        )
        != 0
    )
    assert not json.loads(capsys.readouterr().out)["ok"]
    assert len(calls) == 5


async def test_lost_stop_reply_never_becomes_a_claim_of_no_dispatch(capsys, monkeypatch):
    attempted = []

    def lost(*args, **kwargs):
        attempted.append(args)
        raise DaemonResponseLostError("DAEMON_UNAVAILABLE", "private-path")

    daemon = SimpleNamespace(emergency_stop=lost)
    mcp = FakeMCP()
    register_ros_tools(mcp, daemon_client=daemon)
    args = SimpleNamespace(_daemon_client=daemon, robot_id="cli-test", json=True)
    assert cmd_ros_emergency_stop(args) != 0
    cli = json.loads(capsys.readouterr().out)
    monkeypatch.setattr("rosclaw.daemon.cli._client", lambda _args: daemon)
    assert dispatch_daemon_argv(["daemon", "emergency-stop", "--reason", "halt", "--json"]) != 0
    direct = json.loads(capsys.readouterr().out)
    for payload in (direct, cli, mcp.tools["ros_emergency_stop"]("cli-test")):
        assert payload["request_dispatched"] is None
        assert payload["error_code"] == "OUTCOME_UNKNOWN"
        assert payload["final_status"] == "UNVERIFIED"
        assert payload["stopped"] is False
        assert "private-path" not in str(payload)
    result = await invoke(daemon)
    assert result["ok"] is False
    assert result["error"]["code"] == "OUTCOME_UNKNOWN"
    assert result["error"]["details"]["request_dispatched"] is None
    assert result["error"]["details"]["final_status"] == "UNVERIFIED"
    assert len(attempted) == 4


@pytest.mark.parametrize("fault", ["wrong-receipt", "no-id", "dispatch-failed", "stale"])
async def test_past_stop_is_not_the_reply_to_a_new_identical_operation(live, monkeypatch, fault):
    driver, daemon = live
    recorded = daemon.emergency_stop("operator halt", source="mcp.emergency_stop")
    assert recorded["ok"] is True
    if fault == "wrong-receipt":
        recorded["request_id"] = None
    elif fault == "no-id":
        recorded.pop("robot_id")
    elif fault == "dispatch-failed":
        recorded.update(ok=False, error_code="STOP_UNVERIFIED")

    def reply(_method, params, **kwargs):
        if fault != "stale":
            recorded["stop_call_id"] = params["stop_call_id"]
        return recorded

    monkeypatch.setattr(daemon, "call", reply)
    result = await invoke(daemon)
    assert result["ok"] is False
    assert result["data"]["stopped"] is False
    assert driver.calls == 1


@pytest.mark.parametrize("error", ["INTERNAL_ERROR", "INVALID_ESTOP_RECEIPT"])
async def test_server_failure_after_possible_delivery_is_unknown(error, monkeypatch, capsys):
    from rosclaw.daemon.client import DaemonRequestError

    def failed(*a, **kw):
        raise DaemonRequestError(error, "private-path")

    daemon = SimpleNamespace(emergency_stop=failed)
    monkeypatch.setattr("rosclaw.daemon.cli._client", lambda _args: daemon)
    assert dispatch_daemon_argv(["daemon", "emergency-stop", "--reason", "halt", "--json"]) != 0
    direct = json.loads(capsys.readouterr().out)
    assert direct["error_code"] == "OUTCOME_UNKNOWN"
    assert direct["final_status"] == "UNVERIFIED"
    assert direct["request_dispatched"] is None
    result = await invoke(daemon)
    assert result["error"]["code"] == "OUTCOME_UNKNOWN"
    assert result["error"]["details"]["request_dispatched"] is None
    assert result["error"]["details"]["final_status"] == "UNVERIFIED"


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"reason": False},
        {"reason": "停" * 1500},
        {"reason": "stop", "timeout_sec": 10**500},
        {"reason": "stop", "timeout_sec": -1},
        {"reason": "stop", "timeout_sec": "bad"},
    ],
    ids=["empty", "bool", "long", "overflow", "negative", "text"],
)
def test_explicit_stop_rpc_uses_defaults_for_bad_annotations(live, params):
    driver, daemon = live
    receipt = daemon.call("safety.emergency_stop", params)
    assert driver.calls == 1
    assert 0 < len(receipt["reason"]) <= 1024
    assert receipt["physical_stop_observed"] is True


def test_stop_connection_failure_before_dispatch_is_definitive():
    from rosclaw.daemon.client import DaemonUnavailableError, request_stop

    def offline(*args, **kwargs):
        raise DaemonUnavailableError("DAEMON_UNAVAILABLE", "connect failed")

    result = request_stop(SimpleNamespace(emergency_stop=offline), "halt", source="test")
    assert result["error_code"] == "DAEMON_UNAVAILABLE"
    assert result["request_dispatched"] is False
    assert result["final_status"] == "FAILED"
    assert result["stopped"] is False
