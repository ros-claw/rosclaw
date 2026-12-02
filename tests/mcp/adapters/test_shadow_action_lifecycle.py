"""Exercise the MCP/Unix-socket action lifecycle with a local SHADOW executor."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from rosclaw.daemon.client import DaemonClient, DaemonResponseLostError, DaemonUnavailableError
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.mcp.adapters.runtime_client import RuntimeClient
from rosclaw.mcp.schemas.common import MCPError


@pytest.fixture
def shadow_boundary(tmp_path, monkeypatch):
    monkeypatch.delenv("ROSCLAW_AGENT_SESSION", raising=False)
    released = threading.Event()
    dispatched = []

    def submit(action):
        dispatched.append(action.action_id)
        released.wait(timeout=4)
        return {"action_id": action.action_id, "final_state": "COMPLETED"}

    def reject(action, *, state, **_kwargs):
        return SimpleNamespace(to_dict=lambda: {"final_state": state.value})

    runtime = SimpleNamespace(
        submit_action=submit,
        action_gateway=SimpleNamespace(reject=reject),
        request_emergency_stop=lambda *_args, **_kwargs: released.set(),
        stop=released.set,
    )
    service = DaemonControlPlane(runtime=runtime)
    socket_path = tmp_path / "daemon.sock"
    daemon = RosclawDaemon(service=service, socket_path=socket_path)
    daemon.start()
    client = DaemonClient(socket_path=socket_path)
    facade = RuntimeClient(
        project_root=tmp_path, robot_id="fixture", runtime_profile={}, daemon_client=client
    )
    try:
        yield facade, client, released, dispatched
    finally:
        released.set()
        daemon.stop()


async def _submit(facade, **kwargs):
    return await facade.request_action(
        capability_id="fixture.shadow",
        body_snapshot_hash="sha256:fixture",
        arguments={},
        wait_timeout_sec=0.03,
        **kwargs,
    )


async def test_short_shadow_wait_returns_same_ticket_and_renews_without_polling(
    shadow_boundary, monkeypatch
):
    facade, daemon, released, dispatched = shadow_boundary
    build_action = facade._build_action

    def short_lease(**kwargs):
        action, mode = build_action(**kwargs)
        action.lease_ttl_ms = 500
        action.renew_interval_ms = 100
        return action, mode

    monkeypatch.setattr(facade, "_build_action", short_lease)
    ticket = await _submit(facade)
    assert ticket["state"] in {"QUEUED", "RUNNING"}
    action_id = ticket["action_id"]
    await asyncio.sleep(0.8)
    status = daemon.call("action.status", {"action_id": action_id})
    assert status["state"] == "RUNNING"
    assert status["action_lease"]["last_renewed_at"] > ticket["action_lease"]["last_renewed_at"]

    released.set()
    final = await asyncio.to_thread(daemon.wait_for_action, action_id, timeout_sec=2)
    assert final["receipt"]["final_state"] == "COMPLETED"
    assert dispatched == [action_id]
    async with asyncio.timeout(2):
        while daemon.get_session(ticket["session_id"])["session"]["state"] != "CLOSED":
            await asyncio.sleep(0.02)
    await facade.aclose()


async def test_tool_wait_cancel_after_admission_keeps_live_host_owner(shadow_boundary, monkeypatch):
    facade, daemon, released, _dispatched = shadow_boundary
    request = daemon.request_action
    admitted = threading.Event()
    deliver_reply = threading.Event()

    def wait_before_delivering_reply(action):
        ticket = request(action)
        admitted.set()
        assert deliver_reply.wait(2.0)
        return ticket

    monkeypatch.setattr(daemon, "request_action", wait_before_delivering_reply)
    tool = asyncio.create_task(_submit(facade, action_id="host-still-alive"))
    try:
        assert await asyncio.to_thread(admitted.wait, 2.0)
        tool.cancel()
        with pytest.raises(asyncio.CancelledError):
            await tool
        deliver_reply.set()
        await asyncio.sleep(0.25)
        assert daemon.get_session("host-still-alive")["session"]["state"] == "ACTIVE"
        assert daemon.get_action_status("host-still-alive")["state"] == "RUNNING"
        assert not released.is_set()
    finally:
        deliver_reply.set()
        await facade.aclose()


async def test_continuous_status_reads_do_not_keep_an_unowned_action_alive(
    shadow_boundary, monkeypatch
):
    facade, daemon, released, dispatched = shadow_boundary
    original = facade._build_action

    def short_lease(**kwargs):
        action, mode = original(**kwargs)
        action.lease_ttl_ms = 550
        action.renew_interval_ms = 100
        return action, mode

    monkeypatch.setattr(facade, "_build_action", short_lease)
    monkeypatch.setattr(facade, "_supervise_shadow", False)
    ticket = await _submit(facade, action_id="no-supervisor")
    renewed_at = None
    reads = 0
    async with asyncio.timeout(3):
        while True:
            status = await asyncio.to_thread(daemon.get_action_status, ticket["action_id"])
            if status["state"] == "FINISHED":
                break
            if status["state"] == "RUNNING":
                current = status["action_lease"]["last_renewed_at"]
                renewed_at = current if renewed_at is None else renewed_at
                assert current == renewed_at
                reads += 1
            await asyncio.sleep(0.05)

    assert reads >= 3
    assert status["receipt"]["final_state"] == "TIMED_OUT"
    assert status["error_code"] == "ACTION_LEASE_EXPIRED"
    assert released.is_set()
    assert dispatched == [ticket["action_id"]]


async def test_lost_create_ack_closes_new_session_without_dispatch(shadow_boundary, monkeypatch):
    facade, daemon, _released, dispatched = shadow_boundary
    create = daemon.create_session
    session_ids = []

    def lose_ack(**kwargs):
        response = create(**kwargs)
        session_ids.append(response["session"]["session_id"])
        raise DaemonUnavailableError("DAEMON_UNAVAILABLE", "injected lost session response")

    monkeypatch.setattr(daemon, "create_session", lose_ack)
    with pytest.raises(MCPError, match="injected lost session response"):
        await _submit(facade)
    assert daemon.get_session(session_ids[0])["session"]["state"] == "CLOSED"
    assert dispatched == []


@pytest.mark.parametrize("preexisting", [False, True])
async def test_lost_create_ack_with_supplied_id_closes_only_the_created_session(
    shadow_boundary, monkeypatch, preexisting
):
    facade, daemon, _released, dispatched = shadow_boundary
    create = daemon.create_session
    action_id = "caller-action-id"
    if preexisting:
        action, _ = facade._build_action(
            action_id=action_id,
            execution_mode="SHADOW",
            capability_id="fixture.shadow",
            arguments={},
            body_snapshot_hash="sha256:fixture",
        )
        create(
            session_id=action_id,
            actor_id=action.actor_id,
            agent_framework=action.agent_framework,
            body_scope=[action.body_id],
            capability_scope=[action.capability_id],
            ttl_ms=60_000,
        )

    def lose_ack(**kwargs):
        create(**kwargs)
        raise DaemonUnavailableError("DAEMON_UNAVAILABLE", "injected lost session response")

    monkeypatch.setattr(daemon, "create_session", lose_ack)
    with pytest.raises(MCPError):
        await _submit(facade, action_id=action_id)

    expected = "ACTIVE" if preexisting else "CLOSED"
    assert daemon.get_session(action_id)["session"]["state"] == expected
    assert dispatched == []


async def test_submit_ack_loss_recovers_the_same_admitted_action(shadow_boundary, monkeypatch):
    facade, daemon, released, dispatched = shadow_boundary
    original_call = daemon.call
    requests = []

    def lose_ack(method, params=None, **kwargs):
        result = original_call(method, params, **kwargs)
        if method == "action.request":
            requests.append(params["action"]["action_id"])
            raise DaemonResponseLostError("DAEMON_UNAVAILABLE", "injected lost action response")
        return result

    monkeypatch.setattr(daemon, "call", lose_ack)
    ticket = await _submit(facade)
    assert ticket["action_id"] == requests[0]
    assert ticket["state"] in {"QUEUED", "RUNNING"}

    released.set()
    final = await asyncio.to_thread(daemon.wait_for_action, ticket["action_id"], timeout_sec=2)
    assert final["receipt"]["final_state"] == "COMPLETED"
    assert dispatched == requests == [ticket["action_id"]]
    await facade.aclose()
