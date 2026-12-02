"""Exercise the public SDK and MCP facade against the same Unix socket."""

from __future__ import annotations

import asyncio
import json
import threading
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
import pytest_asyncio

from rosclaw.daemon.client import DaemonClient, DaemonResponseLostError
from rosclaw.daemon.ledger import DaemonLedger
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.harness import HarnessClient, HarnessError
from rosclaw.interaction import ActionDisplay
from rosclaw.mcp import tools
from rosclaw.mcp.adapters.runtime_client import RuntimeClient
from rosclaw.operatord.server import OperatorDaemon, default_operatord_socket
from tests.operator_proof import make_identity, register_identity


@pytest_asyncio.fixture
async def harness(tmp_path, monkeypatch):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.delenv("ROSCLAW_AGENT_SESSION", raising=False)
    monkeypatch.setattr(tools, "_CLIENT", None)
    monkeypatch.setattr(tools, "_HARNESS", None)
    started = threading.Event()
    release = threading.Event()
    dispatched = []

    def submit(action):
        dispatched.append(action.to_dict())
        started.set()
        release.wait(4)
        return {
            "action_id": action.action_id,
            "body_id": action.body_id,
            "capability_id": action.capability_id,
            "execution_mode": action.execution_mode.value,
            "final_state": "COMPLETED",
            "dispatch_result": {"accepted": True},
        }

    runtime = SimpleNamespace(
        submit_action=submit,
        action_gateway=SimpleNamespace(
            registered_executors=("fixture.check:SHADOW", "fixture.check:REAL"),
            request_executor_cancel=lambda _action: True,
        ),
        request_emergency_stop=lambda *_args, **_kwargs: {
            "request_dispatched": True,
            "driver_acknowledged": True,
            "physical_stop_observed": False,
        },
        stop=release.set,
    )
    with DaemonLedger(tmp_path / "ledger.sqlite3") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        socket_path = tmp_path / "daemon.sock"
        daemon = RosclawDaemon(service=service, socket_path=socket_path)
        daemon.start()
        tool_client = RuntimeClient(
            project_root=tmp_path,
            robot_id="fixture",
            runtime_profile={},
            daemon_client=DaemonClient(socket_path=socket_path),
            supervise_real=True,
        )
        try:
            async with HarnessClient(socket_path=socket_path, robot_id="fixture") as direct:
                tools.set_client(tool_client)
                yield direct, started, release, dispatched, socket_path
        finally:
            release.set()
            await tool_client.aclose()
            daemon.stop()


def _data(raw):
    envelope = json.loads(raw)
    assert envelope["ok"], envelope
    return envelope["data"]


def _request(action_id):
    return {
        "action_id": action_id,
        "capability_id": "fixture.check",
        "body_snapshot_hash": "sha256:fixture",
        "arguments": {"target": 0.25, "constraints": {"speed": 0.1}},
        "deadline_at": (datetime.now(UTC) + timedelta(seconds=30)).isoformat(),
        "wait_timeout_sec": 0.0,
    }


async def test_same_exact_action_is_readable_and_dispatched_once(harness):
    direct, started, release, dispatched, socket_path = harness
    request = _request("shared-shadow")
    ticket = await direct.submit(**request)
    assert ticket["action_id"] == "shared-shadow"
    assert ticket["admission_state"] == "ADMITTED"
    assert await asyncio.to_thread(started.wait, 2)
    assert (await direct.status(ticket["action_id"]))["dispatch_state"] == "UNKNOWN"
    assert _data(await tools.request_action(**request))["action_id"] == ticket["action_id"]

    changed = {**request, "arguments": {"target": 1.0}}
    with pytest.raises(HarnessError) as sdk_error:
        await direct.submit(**changed)
    tool_error = json.loads(await tools.request_action(**changed))["error"]
    assert sdk_error.value.code == tool_error["code"] == "ACTION_ID_CONFLICT"
    assert sdk_error.value.details == tool_error["details"]

    release.set()
    daemon_client = DaemonClient(socket_path=socket_path)
    await asyncio.to_thread(daemon_client.wait_for_action, ticket["action_id"], timeout_sec=2)
    assert (await direct.submit(**request))["action_id"] == ticket["action_id"]
    assert await direct.status(ticket["action_id"]) == _data(
        await tools.get_action_status(ticket["action_id"])
    )
    receipt = await direct.receipt(ticket["action_id"])
    assert receipt == _data(await tools.get_execution_receipt(action_id=ticket["action_id"]))
    assert receipt["dispatch_state"] == "DISPATCHED"
    assert await direct.explain(ticket["action_id"]) == _data(
        await tools.explain_execution(action_id=ticket["action_id"])
    )
    assert len(dispatched) == 1
    assert dispatched[0]["arguments"] == request["arguments"]


async def test_real_without_elicitation_uses_daemon_owned_approval(harness):
    direct, _, _, dispatched, _ = harness
    request = _request("shared-approval")
    display = ActionDisplay(
        title="Check the fixture",
        summary="Run one bounded check.",
        body={"body_id": "fixture", "capability_id": request["capability_id"]},
        physical_effects=["Check the fixture target."],
    )
    pending = await direct.submit(execution_mode="REAL", display=display, **request)
    mcp = _data(
        await tools.request_guarded_action(
            ctx=None,
            title=display.title,
            summary=display.summary,
            physical_effects=display.physical_effects,
            **request,
        )
    )
    assert pending["decision"] == mcp["decision"] == "APPROVAL_PENDING"
    assert pending["admission_state"] == mcp["admission_state"] == "PENDING_APPROVAL"
    assert pending["proposal"]["request_id"] == mcp["proposal"]["request_id"]
    assert pending["dispatch_state"] == mcp["dispatch_state"] == "NOT_DISPATCHED"
    assert pending["needs_human"] is True
    assert "permit" not in str(pending).lower()
    assert await direct.approval_status(pending["proposal"]["request_id"]) == _data(
        await tools.get_approval_status(pending["proposal"]["request_id"])
    )
    assert (await direct.cancel_approval(pending["proposal"]["request_id"]))[
        "command_dispatched"
    ] is False
    assert dispatched == []


async def test_unconfirmed_submission_uses_unknown_dispatch(harness, monkeypatch):
    direct, started, release, dispatched, _ = harness
    call = DaemonClient.call

    def lose_admission_replies(self, method, params=None, **kwargs):
        if method == "action.request":
            call(self, method, params, **kwargs)
            assert started.wait(2)
            raise DaemonResponseLostError("DAEMON_RESPONSE_LOST", "reply lost")
        if method == "action.reconcile" and dispatched:
            raise DaemonResponseLostError("DAEMON_RESPONSE_LOST", "reconciliation reply lost")
        return call(self, method, params, **kwargs)

    monkeypatch.setattr(DaemonClient, "call", lose_admission_replies)
    release.set()
    request = _request("uncertain-shadow")
    with pytest.raises(HarnessError) as error:
        await direct.submit(**request)
    assert error.value.code == "OUTCOME_UNKNOWN"
    assert error.value.details["action_id"] == "uncertain-shadow"
    assert error.value.details["admission_state"] == "UNKNOWN"
    assert error.value.details["dispatch_state"] == "UNKNOWN"
    assert error.value.details["command_dispatched"] is None
    assert error.value.details["retryable"] is False
    assert (await direct.status("uncertain-shadow"))["action_id"] == "uncertain-shadow"
    assert len(dispatched) == 1


async def test_guarded_replay_queries_existing_action_before_new_form(harness, tmp_path):
    _, started, release, dispatched, socket_path = harness
    daemon_client = DaemonClient(socket_path=socket_path)
    identity = make_identity(tmp_path / "operator")
    register_identity(daemon_client, identity)
    operator = OperatorDaemon(
        identity=identity,
        socket_path=default_operatord_socket(tmp_path),
        daemon_client=daemon_client,
    )
    prompted = []

    def host_context(request_id):
        async def elicit_form(**_kwargs):
            prompted.append(request_id)
            return SimpleNamespace(action="accept")

        negotiated = SimpleNamespace(elicitation=SimpleNamespace(form=object()))
        session = SimpleNamespace(
            client_params=SimpleNamespace(capabilities=negotiated), elicit_form=elicit_form
        )
        return SimpleNamespace(
            request_id=request_id,
            request_context=SimpleNamespace(session=session),
        )

    await operator.start()
    try:
        request = {
            **_request("confirmed-fixture"),
            "title": "Check the fixture",
            "summary": "Identify a single fixture action.",
            "physical_effects": ["Run the fixture check."],
        }
        first = _data(await tools.request_guarded_action(ctx=host_context("first"), **request))
        assert first["admission_state"] == "ADMITTED", first
        assert await asyncio.to_thread(started.wait, 2)
        release.set()
        await asyncio.to_thread(daemon_client.wait_for_action, request["action_id"], timeout_sec=2)

        changed = {**request, "arguments": {"target": 0.5}}
        replay = _data(await tools.request_guarded_action(ctx=host_context("second"), **changed))
        assert replay["decision"] == "ACTION_ALREADY_ADMITTED"
        assert replay["action_id"] == request["action_id"]
        assert replay["dispatch_state"] == "DISPATCHED"
        assert prompted == ["first"]
        assert len(dispatched) == 1
        assert dispatched[0]["arguments"] == request["arguments"]
    finally:
        await operator.stop()


async def test_controls_and_observation_error_match_mcp(harness):
    direct, started, release, _, _ = harness
    assert await direct.capabilities() == _data(await tools.list_body_capabilities())
    assert (await direct.capabilities())["registered_executors"] == [
        "fixture.check:SHADOW",
        "fixture.check:REAL",
    ]
    with pytest.raises(HarnessError) as state_error:
        await direct.get_robot_state()
    assert (
        json.loads(await tools.get_robot_state())["error"]["details"] == state_error.value.details
    )

    action_id = (await direct.submit(**_request("cancel-fixture")))["action_id"]
    assert await asyncio.to_thread(started.wait, 2)
    cancel = await direct.cancel(action_id)
    assert cancel == _data(await tools.cancel_action(action_id))
    assert cancel["cancel_requested"] is True
    assert cancel["physical_stop_observed"] is False
    stop = await direct.stop("fixture stop")
    mcp_stop = _data(await tools.emergency_stop("fixture stop"))
    sdk_request_id = stop.pop("request_id")
    mcp_request_id = mcp_stop.pop("request_id")
    assert sdk_request_id and mcp_request_id and sdk_request_id != mcp_request_id
    assert stop == mcp_stop
    assert stop["driver_acknowledged"] is True
    assert stop["physical_stop_observed"] is False
    release.set()
