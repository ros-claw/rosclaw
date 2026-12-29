"""Exercise the MCP/Unix-socket action lifecycle with a local SHADOW executor."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from rosclaw.daemon.client import DaemonClient, DaemonRequestError
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.kernel import (
    ActionExecutionResult,
    ActionGateway,
    ActionState,
    EvidenceLevel,
    ExecutionMode,
)
from rosclaw.mcp.adapters.runtime_client import RuntimeClient


class _StopRequest(threading.Event):
    """Separate the driver's stop signal from publication of a worker result."""

    def __init__(self):
        super().__init__()
        self.can_finish = threading.Event()
        self.can_finish.set()


@pytest.fixture
def shadow_boundary(tmp_path, monkeypatch):
    monkeypatch.delenv("ROSCLAW_AGENT_SESSION", raising=False)
    released = _StopRequest()
    dispatched = []

    def execute(action):
        dispatched.append(action.action_id)
        released.wait(timeout=150)
        assert released.can_finish.wait(timeout=8)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
        )

    class Cancellable:
        def __call__(self, action):
            dispatched.append(action.action_id)
            assert released.wait(timeout=6)
            return ActionExecutionResult(
                final_state=ActionState.CANCELLED,
                evidence_level=EvidenceLevel.REQUESTED,
            )

        def request_cancel(self, key):
            return key in dispatched


    gateway = ActionGateway()
    gateway.register_executor("fixture.cancel", ExecutionMode.SHADOW, Cancellable())
    for capability in ("fixture.shadow", "robot.move_joints", "robot.grasp"):
        gateway.register_executor(capability, ExecutionMode.SHADOW, execute)
    gateway.register_executor("fixture.shadow", ExecutionMode.SIMULATION, execute)
    def stop(*_args, **_kwargs):
        released.set()
        return {"physical_evidence": False}

    runtime = SimpleNamespace(
        submit_action=gateway.submit,
        action_gateway=gateway,
        request_emergency_stop=stop,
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
        released.can_finish.set()
        daemon.stop()


async def _submit(facade, **kwargs):
    return await facade.request_action(
        capability_id="fixture.shadow",
        body_snapshot_hash="sha256:fixture",
        arguments={},
        wait_timeout_sec=kwargs.pop("wait_timeout_sec", 0.03),
        **kwargs,
    )


def _set_lease(facade, monkeypatch, ttl_ms=500, interval_ms=100):
    build_action = facade._build_action

    def short_lease(**kwargs):
        action, mode = build_action(**kwargs)
        action.lease_ttl_ms = ttl_ms
        action.renew_interval_ms = interval_ms
        return action, mode

    monkeypatch.setattr(facade, "_build_action", short_lease)


@pytest.mark.parametrize("delay", ["busy_pool", "slow_ack"])
async def test_renewal_does_not_wait_for_unrelated_work_or_add_interval_to_rpc_time(
    shadow_boundary, monkeypatch, delay
):
    facade, daemon, released, dispatched = shadow_boundary
    _set_lease(facade, monkeypatch, 650, 350)
    renewed = threading.Event()
    unblock = threading.Event()
    original = daemon.renew_action_lease

    def renew(*args, **kwargs):
        result = original(*args, **kwargs)
        renewed.set()
        if delay == "slow_ack":
            unblock.wait(0.4)
        return result

    monkeypatch.setattr(daemon, "renew_action_lease", renew)
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            ticket = await _submit(facade, timeout_sec=10)
            action_id = ticket["action_id"]
            assert await asyncio.to_thread(renewed.wait, 1)
            with monkeypatch.context() as patch:
                if delay == "busy_pool":
                    patch.setattr(loop, "_default_executor", pool)
                    loop.run_in_executor(None, unblock.wait, 3)
                await asyncio.sleep(1.1)
                status = daemon.get_action_status(action_id)
                assert status["state"] == "RUNNING"
                assert status["action_lease"]["last_renewed_at"] > ticket["action_lease"]["last_renewed_at"]
            released.set()
            final = await asyncio.to_thread(daemon.wait_for_action, action_id, timeout_sec=2)
            assert final["receipt"]["final_state"] == "COMPLETED"
            assert dispatched == [action_id]
        finally:
            unblock.set()
            await facade.aclose()


async def test_short_shadow_wait_returns_same_ticket_and_renews_without_polling(
    shadow_boundary, monkeypatch
):
    facade, daemon, released, dispatched = shadow_boundary
    _set_lease(facade, monkeypatch)
    idle = float(os.environ.get("ROSCLAW_TEST_SHADOW_IDLE_SEC", "0.8"))
    ticket = await _submit(
        facade, wait_timeout_sec=min(2, idle / 10), timeout_sec=max(30, idle + 10)
    )
    assert ticket["state"] in {"QUEUED", "RUNNING"}
    action_id = ticket["action_id"]
    await asyncio.sleep(idle)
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


@pytest.mark.parametrize("reuse_session", [False, True])
async def test_action_host_renews_only_new_work_and_closes_only_its_own_session(
    shadow_boundary, monkeypatch, reuse_session
):
    host, client, released, dispatched = shadow_boundary
    action_id = "shared-scope"
    build = host._build_action

    def short_lease(**kwargs):
        action, mode = build(**kwargs)
        action.lease_ttl_ms = 500
        action.renew_interval_ms = 100
        return action, mode

    monkeypatch.setattr(host, "_build_action", short_lease)
    if reuse_session:
        template, _ = build(
            action_id=action_id,
            arguments={},
            capability_id="fixture.shadow",
            execution_mode="SHADOW",
            body_snapshot_hash="sha256:fixture",
        )
        client.create_session(
            session_id=action_id,
            actor_id=template.actor_id,
            agent_framework=template.agent_framework,
            body_scope=[template.body_id],
            capability_scope=[template.capability_id],
            ttl_ms=60_000,
            creation_id="other-owner",
        )
    else:
        monkeypatch.setenv("ROSCLAW_AGENT_SESSION", "stale-environment")
    seen = []
    original = client.call

    def record(method, params=None, **kwargs):
        seen.append(method)
        result = original(method, params, **kwargs)
        if method == "action.request":
            raise DaemonRequestError("TRUNCATED_FRAME", "lost acknowledgement")
        return result

    monkeypatch.setattr(client, "call", record)
    try:
        ticket = await _submit(host, action_id=action_id)
        assert ticket["session_id"] == action_id
        await asyncio.sleep(0.8)
        current = client.get_action_status(action_id)
        assert current["state"] == "RUNNING"
        assert (
            current["action_lease"]["last_renewed_at"] > ticket["action_lease"]["last_renewed_at"]
        )
        assert seen.count("action.request") == seen.count("action.reconcile") == 1
        assert dispatched == [action_id]
    finally:
        await host.aclose()
    session = client.get_session(action_id)["session"]
    assert session["state"] == ("ACTIVE" if reuse_session else "CLOSED")
    if reuse_session:
        assert "session.close_owned" not in seen and "session.close" not in seen
    final = await asyncio.to_thread(client.wait_for_action, action_id, timeout_sec=2)
    assert final["receipt"]["final_state"] == ("TIMED_OUT" if reuse_session else "ORPHANED")
    assert released.is_set()


async def test_duplicate_host_does_not_take_over_renewal_or_close_first_host(
    shadow_boundary, tmp_path, monkeypatch
):
    host, client, released, dispatched = shadow_boundary
    peer = DaemonClient(socket_path=client.socket_path)
    observer = RuntimeClient(
        project_root=tmp_path, robot_id="fixture", runtime_profile={}, daemon_client=peer
    )
    original = peer.call
    observer_calls = []

    def replay(method, params=None, **kwargs):
        observer_calls.append(method)
        result = original(method, params, **kwargs)
        if method == "action.request":
            raise DaemonRequestError("TRUNCATED_FRAME", "lost duplicate reply")
        return result

    monkeypatch.setattr(peer, "call", replay)
    ticket = await _submit(host, action_id="single-supervisor")
    try:
        duplicate = await _submit(
            observer, action_id=ticket["action_id"], deadline_at=ticket["deadline_at"]
        )
        assert duplicate["action_id"] == ticket["action_id"]
        assert not observer._action_supervisors and not peer._action_leases
        await observer.aclose()
        assert client.get_action_status(ticket["action_id"])["state"] == "RUNNING"
        assert observer_calls.count("action.reconcile") == 1
        assert not {"session.close", "session.close_owned", "action.lease.renew", "action.lease.renew_bound"} & set(
            observer_calls
        )
        released.set()
        final = await asyncio.to_thread(client.wait_for_action, ticket["action_id"], timeout_sec=2)
        assert final["receipt"]["final_state"] == "COMPLETED"
        assert dispatched == [ticket["action_id"]]
    finally:
        await observer.aclose()
        await host.aclose()


async def test_status_reads_cannot_extend_an_unowned_lease(shadow_boundary, monkeypatch):
    facade, client, released, dispatched = shadow_boundary
    build_action = facade._build_action

    def short_lease(**kwargs):
        action, mode = build_action(**kwargs)
        action.lease_ttl_ms = 500
        action.renew_interval_ms = 100
        return action, mode

    monkeypatch.setattr(facade, "_build_action", short_lease)
    monkeypatch.setattr(facade, "_supervise_actions", False)
    ticket = await _submit(facade, wait_timeout_sec=0)
    action_id = ticket["action_id"]
    async with asyncio.timeout(3):
        while True:
            active = await facade.get_action_status(active_for_body=ticket["body_id"])
            assert active["usable_for_real_execution"] is False
            for item in active["active_actions"]:
                assert item["action_id"] == action_id
                assert item["lease_expires_at"] == ticket["action_lease"]["expires_at"]
            status = await facade.get_action_status(action_id)
            if status["state"] == "FINISHED":
                break
            assert (
                status["action_lease"]["last_renewed_at"]
                == ticket["action_lease"]["last_renewed_at"]
            )
            await asyncio.sleep(0.05)
    assert status["receipt"]["final_state"] == "TIMED_OUT"
    assert released.is_set()
    assert dispatched == [action_id]


async def test_lost_submission_reply_reconciles_original_request(shadow_boundary, monkeypatch):
    facade, client, released, dispatched = shadow_boundary
    original = client.call
    calls = []

    def drop_reply(method, params=None):
        calls.append(method)
        result = original(method, params)
        if method == "action.request":
            raise DaemonRequestError("TRUNCATED_FRAME", "injected loss after admission")
        return result

    monkeypatch.setattr(client, "call", drop_reply)
    ticket = await _submit(facade, action_id="lost-reply")
    assert ticket["action_id"] == "lost-reply"
    assert calls.count("action.request") == calls.count("action.reconcile") == 1
    assert dispatched == ["lost-reply"]
    released.set()
    terminal = await asyncio.to_thread(client.wait_for_action, "lost-reply", timeout_sec=2)
    assert terminal["receipt"]["final_state"] == "COMPLETED"
    await facade.aclose()


@pytest.mark.parametrize(
    "omit", [("action_id",), ("deadline_at",), ("action_id", "deadline_at"), ()]
)
def test_dictionary_admission_freezes_identity_and_inputs_before_ack_loss(
    shadow_boundary, monkeypatch, omit
):
    facade, client, released, dispatched = shadow_boundary
    action, _ = facade._build_action(
        capability_id="fixture.shadow",
        body_snapshot_hash="sha256:fixture",
        arguments={"nested": [1]},
        execution_mode="SHADOW",
    )
    payload = action.to_dict()
    for key in omit:
        del payload[key]
    original = client.call
    attempts = []

    def drop_reply(method, params=None):
        if method in {"action.request", "action.reconcile"}:
            attempts.append((method, deepcopy(params["action"])))
        result = original(method, params)
        if method == "action.request":
            assert all(key not in payload for key in omit)
            if not omit:
                payload["arguments"]["nested"].append(2)
            raise DaemonRequestError("TRUNCATED_FRAME", "lost acknowledgement")
        return result

    monkeypatch.setattr(client, "call", drop_reply)
    ticket = client.request_action(payload)
    frozen = attempts[0][1]
    assert attempts == [("action.request", frozen), ("action.reconcile", frozen)]
    assert frozen["deadline_at"] and frozen["action_id"] == ticket["action_id"]
    released.set()
    result = client.wait_for_action(ticket["action_id"], timeout_sec=2)
    assert result["receipt"]["final_state"] == "COMPLETED"
    assert dispatched == [ticket["action_id"]]


@pytest.mark.parametrize(
    "field",
    [
        "action_id",
        "body_id",
        "session_id",
        "action_intent_hash",
        "execution_mode",
        "capability_id",
        "action_lease",
        "state",
    ],
)
def test_corrupt_ticket_never_redirects_supervision(shadow_boundary, monkeypatch, field):
    facade, client, released, dispatched = shadow_boundary
    action, _ = facade._build_action(
        capability_id="fixture.shadow",
        body_snapshot_hash="sha256:fixture",
        arguments={},
        execution_mode="SHADOW",
    )
    original = client.call
    calls = []

    def corrupt(method, params=None):
        calls.append(method)
        result = original(method, params)
        if method in {"action.request", "action.reconcile"}:
            result[field] = "unrelated"
        return result

    monkeypatch.setattr(client, "call", corrupt)
    with pytest.raises(DaemonRequestError) as error:
        client.request_action(action)
    assert error.value.code == "OUTCOME_UNKNOWN"
    assert error.value.details["action_id"] == action.action_id
    assert calls == ["action.request", "action.reconcile"]
    assert not client._action_leases
    released.set()
    result = client.wait_for_action(action.action_id, timeout_sec=2)
    assert result["receipt"]["final_state"] == "COMPLETED"
    assert dispatched == [action.action_id]


@pytest.mark.parametrize("finished", [True, False], ids=["terminal", "host_exit"])
async def test_host_close_joins_owned_cleanup_even_if_a_waiter_is_cancelled(
    shadow_boundary, monkeypatch, finished
):
    facade, client, released, dispatched = shadow_boundary
    _set_lease(facade, monkeypatch)
    sent = threading.Event()
    reply = threading.Event()
    calls = []
    close = client.close_owned_session

    def slow_reply(session_id, *, creation_id, reason):
        calls.append((session_id, creation_id, reason))
        result = close(session_id, creation_id=creation_id, reason=reason)
        if not sent.is_set():
            sent.set()
            assert reply.wait(timeout=5)
        return result

    monkeypatch.setattr(client, "close_owned_session", slow_reply)
    ticket = await _submit(facade, action_id="close-race")
    owner = facade._action_supervisors[ticket["action_id"]]
    if finished:
        released.set()
        assert await asyncio.to_thread(sent.wait, 2)
    first = asyncio.create_task(facade.aclose())
    try:
        assert await asyncio.to_thread(sent.wait, 2)
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        joining = [asyncio.create_task(facade.aclose()) for _ in range(2)]
        done, _ = await asyncio.wait(joining, timeout=0.1)
    finally:
        reply.set()
    await asyncio.gather(*joining)
    await facade.aclose()
    assert calls == [
        (ticket["session_id"], owner.creation_id, "action_finished" if finished else "action_host_closed")
    ]
    assert not done, "shutdown returned before the outstanding close RPC finished"
    terminal = client.wait_for_action(ticket["action_id"], timeout_sec=2)
    assert terminal["receipt"]["final_state"] == ("COMPLETED" if finished else "ORPHANED")
    assert client.get_session(ticket["session_id"])["session"]["state"] == "CLOSED"
    assert dispatched == [ticket["action_id"]]
    assert not facade._action_supervisors


async def test_host_exit_closes_active_session_before_unrelated_create_returns(
    shadow_boundary, monkeypatch
):
    facade, client, released, dispatched = shadow_boundary
    _set_lease(facade, monkeypatch)
    active = await _submit(facade, action_id="active")
    entered = threading.Event()
    reply = threading.Event()
    closing_active = threading.Event()
    create = client.create_session
    close = client.close_owned_session

    def delayed_create(**kwargs):
        result = create(**kwargs)
        entered.set()
        assert reply.wait(5)
        return result

    def observe_close(session_id, **kwargs):
        if session_id == active["session_id"]:
            closing_active.set()
        return close(session_id, **kwargs)

    monkeypatch.setattr(client, "create_session", delayed_create)
    monkeypatch.setattr(client, "close_owned_session", observe_close)
    late = asyncio.create_task(_submit(facade, action_id="late"))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        closing = asyncio.create_task(facade.aclose())
        drained = await asyncio.to_thread(closing_active.wait, 1)
        assert not closing.done()
    finally:
        reply.set()
        result = (await asyncio.gather(late, return_exceptions=True))[0]
    await closing
    assert drained, "an unrelated creation blocked cleanup of an admitted action"
    assert getattr(result, "code", None) == "ACTION_TRANSPORT_CLOSED"
    assert client.get_session("late")["session"]["state"] == "CLOSED"
    assert client.get_session(active["session_id"])["session"]["state"] == "CLOSED"
    assert client.wait_for_action("active", timeout_sec=2)["receipt"]["final_state"] == "ORPHANED"
    assert dispatched == ["active"] and released.is_set()


async def test_host_exit_never_queues_close_behind_ordinary_tools(shadow_boundary, monkeypatch):
    facade, client, released, dispatched = shadow_boundary
    _set_lease(facade, monkeypatch)
    ticket = await _submit(facade, action_id="busy-host")
    gate = threading.Event()
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as tools, monkeypatch.context() as patch:
        patch.setattr(loop, "_default_executor", tools)
        occupied = loop.run_in_executor(None, gate.wait, 4)
        closing = asyncio.create_task(facade.aclose())
        try:
            done, _ = await asyncio.wait([closing], timeout=1)
        finally:
            gate.set()
            await asyncio.gather(occupied, closing)
    assert done, "a blocking tool starved the shutdown RPC"
    assert client.get_session(ticket["session_id"])["session"]["state"] == "CLOSED"
    assert client.wait_for_action("busy-host", timeout_sec=2)["receipt"]["final_state"] == "ORPHANED"
    assert dispatched == ["busy-host"] and released.is_set()


async def test_host_close_ends_supervision_of_an_accepted_action(shadow_boundary):
    facade, client, released, dispatched = shadow_boundary
    ticket = await _submit(facade, action_id="host-closed")

    await facade.aclose()

    terminal = await asyncio.to_thread(client.wait_for_action, "host-closed", timeout_sec=2)
    assert terminal["receipt"]["final_state"] == "ORPHANED"
    assert client.get_session(ticket["session_id"])["session"]["state"] == "CLOSED"
    assert released.is_set()
    assert dispatched == ["host-closed"]


async def test_reconciliation_rejects_different_request_with_same_id(shadow_boundary):
    facade, client, released, dispatched = shadow_boundary
    action, _ = facade._build_action(
        action_id="existing-action",
        capability_id="fixture.shadow",
        body_snapshot_hash="sha256:fixture",
        arguments={"value": 1},
        execution_mode="SHADOW",
    )
    client.request_action(action)
    conflict = replace(action, arguments={"value": 2})

    with pytest.raises(DaemonRequestError) as error:
        client.call("action.reconcile", {"action": conflict.to_dict()})

    assert error.value.code == "ACTION_ID_CONFLICT"
    assert client.get_action_status(action.action_id)["action_id"] == action.action_id
    # Admission can precede dispatch. Verify the original action at completion.
    released.set()
    terminal = await asyncio.to_thread(client.wait_for_action, action.action_id, timeout_sec=2)
    assert terminal["receipt"]["final_state"] == "COMPLETED"
    assert dispatched == [action.action_id]


@pytest.mark.parametrize(
    "worker", ["immediate", "after_first_read", "blocked", "slow_probe", "lost_probe"]
)
async def test_host_exit_retires_owned_action_while_its_ack_is_delayed(
    shadow_boundary, monkeypatch, worker
):
    facade, client, released, dispatched = shadow_boundary
    admitted = threading.Event()
    reply = threading.Event()
    submit = client.request_action
    close = client.close_owned_session
    closes = []
    reads = []
    probe = threading.Event()
    unblock = threading.Event()
    status = client.get_action_status
    if worker != "immediate":
        released.can_finish.clear()
    if worker in ("blocked", "slow_probe"):
        monkeypatch.setattr("rosclaw.mcp.adapters.runtime_client._SHUTDOWN_RECEIPT_GRACE_SEC", 0.1)

    def observe_status(key, **kwargs):
        if worker == "lost_probe" and reads and not unblock.is_set():
            probe.set()
            raise ConnectionResetError("shutdown status socket disappeared")
        if worker == "slow_probe" and reads and not probe.is_set():
            probe.set()
            assert unblock.wait(6)
        ticket = status(key, **kwargs)
        if released.is_set():
            reads.append((ticket["state"], ticket["action_ref"]))
            # A stop request may precede the worker's terminal commit.
            if worker == "after_first_read":
                released.can_finish.set()
        return ticket

    def delayed(action):
        ticket = submit(action)
        admitted.set()
        assert reply.wait(5)
        return ticket

    def observe(session_id, **kwargs):
        closes.append(session_id)
        return close(session_id, **kwargs)

    monkeypatch.setattr(client, "get_action_status", observe_status)
    monkeypatch.setattr(client, "request_action", delayed)
    monkeypatch.setattr(client, "close_owned_session", observe)
    tool = asyncio.create_task(_submit(facade, action_id="late-ack", wait_timeout_sec=0))
    try:
        assert await asyncio.to_thread(admitted.wait, 2)
        async with asyncio.timeout(2):
            while not dispatched:
                await asyncio.sleep(0.01)
        closing = asyncio.create_task(facade.aclose())
        stopped = await asyncio.to_thread(released.wait, 1)
    finally:
        reply.set()
    try:
        async with asyncio.timeout(4):
            ticket, _ = await asyncio.gather(tool, closing)
    finally:
        unblock.set()
        released.can_finish.set()
    assert stopped, "the action kept running until the submitter received its ACK"
    assert ticket["action_id"] == "late-ack"
    assert {ref for _, ref in reads} == {ticket["action_ref"]}
    if worker in ("blocked", "slow_probe", "lost_probe"):
        assert ticket["state"] == "RUNNING" and ticket["receipt"] is None
        assert not ticket["usable_for_real_execution"]
        if worker in ("slow_probe", "lost_probe"):
            assert probe.is_set()
        terminal = await asyncio.to_thread(
            client.wait_for_action, ticket["action_id"], timeout_sec=2,
            expected_action_ref=ticket["action_ref"],
        )
        assert terminal["receipt"]["final_state"] == "ORPHANED"
    else:
        assert ticket["receipt"]["final_state"] == "ORPHANED"
        if worker == "after_first_read":
            assert reads[0][0] == "RUNNING" and reads[-1][0] == "FINISHED"
    assert closes == dispatched == ["late-ack"]
    assert not client._action_leases and not facade._action_supervisors


async def test_tool_cancellation_during_admission_reply_keeps_host_supervision(
    shadow_boundary, monkeypatch
):
    facade, client, _released, dispatched = shadow_boundary
    original = client.request_action
    admitted = threading.Event()
    deliver = threading.Event()

    def delay_reply(action):
        ticket = original(action)
        admitted.set()
        assert deliver.wait(timeout=2)
        return ticket

    monkeypatch.setattr(client, "request_action", delay_reply)
    tool = asyncio.create_task(_submit(facade, action_id="cancelled-wait"))
    try:
        assert await asyncio.to_thread(admitted.wait, 2)
        tool.cancel()
        with pytest.raises(asyncio.CancelledError):
            await tool
        deliver.set()
        async with asyncio.timeout(2):
            while "cancelled-wait" not in facade._action_supervisors:
                await asyncio.sleep(0.01)
        assert client.get_action_status("cancelled-wait")["state"] == "RUNNING"
        assert dispatched == ["cancelled-wait"]
    finally:
        deliver.set()
        await facade.aclose()


async def test_host_process_kill_stops_renewing_without_replay(shadow_boundary):
    _, client, released, dispatched = shadow_boundary
    host_program = """
import asyncio
import sys
from pathlib import Path
from rosclaw.daemon.client import DaemonClient
from rosclaw.mcp.adapters.runtime_client import RuntimeClient

async def main():
    host = RuntimeClient(
        project_root=Path.cwd(),
        robot_id='fixture',
        runtime_profile={},
        daemon_client=DaemonClient(socket_path=sys.argv[1]),
    )
    build_action = host._build_action
    def short_lease(**kwargs):
        action, mode = build_action(**kwargs)
        action.lease_ttl_ms = 500
        action.renew_interval_ms = 100
        return action, mode
    host._build_action = short_lease
    ticket = await host.request_action(
        capability_id='fixture.shadow', body_snapshot_hash='sha256:fixture',
        action_id='killed-host', arguments={}, wait_timeout_sec=0.03,
    )
    print(ticket['action_id'], flush=True)
    await asyncio.Event().wait()

asyncio.run(main())
"""
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        host_program,
        str(client.socket_path),
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        assert proc.stdout is not None
        async with asyncio.timeout(5):
            assert await proc.stdout.readline() == b"killed-host\n"
        await asyncio.sleep(0.65)
        assert client.get_action_status("killed-host")["state"] == "RUNNING"
        proc.kill()
        assert await proc.wait() == -9

        final = await asyncio.to_thread(client.wait_for_action, "killed-host", timeout_sec=2)
        assert final["receipt"]["final_state"] == "TIMED_OUT"
        assert final["error_code"] == "ACTION_LEASE_EXPIRED"
        assert released.is_set()
        assert dispatched == ["killed-host"]
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


@pytest.mark.parametrize("fault", ["lost_read", "offline", "changed_identity", "changed_ref"])
async def test_acknowledged_shadow_wait_recovers_without_replay_or_losing_supervision(
    shadow_boundary, monkeypatch, fault
):
    from rosclaw.daemon.client import DaemonResponseLostError
    from rosclaw.mcp.schemas.common import MCPError

    facade, client, released, dispatched = shadow_boundary
    facade._tool_profile = "harness"

    async def standalone():
        return {"body": {"configured": False}}

    monkeypatch.setattr(facade, "list_body_capabilities", standalone)
    read = client.get_action_status
    attempts = []

    def drop_response(action_id, *, expected_action_ref=None):
        if attempts:
            assert expected_action_ref == read(action_id)["action_ref"]
        attempts.append(action_id)
        if len(attempts) == 1 or fault == "offline":
            raise DaemonResponseLostError("TRUNCATED_FRAME", "lost status response")
        result = read(action_id, expected_action_ref=expected_action_ref)
        if fault == "changed_identity":
            result["action_intent_hash"] = "different"
        if fault == "changed_ref":
            result["action_ref"] = "ref_" + "0" * 32
        return result

    monkeypatch.setattr(client, "get_action_status", drop_response)
    action_id = "lost-read"
    if fault == "lost_read":
        ticket = await _submit(facade, action_id=action_id)
        assert ticket["action_id"] == action_id
        assert ticket["state"] in ("QUEUED", "RUNNING")
        assert "session_id" not in ticket
        assert "action_intent_hash" not in ticket
        assert "daemon_peer" not in ticket
    else:
        with pytest.raises(MCPError) as failed:
            await _submit(facade, action_id=action_id)
        assert failed.value.code == "OUTCOME_UNKNOWN"
        assert failed.value.details["action_id"] == action_id
        assert failed.value.details["action_ref"] == read(action_id)["action_ref"]
    assert attempts == [action_id, action_id]
    monkeypatch.setattr(client, "get_action_status", read)
    assert action_id in facade._action_supervisors
    released.set()
    terminal = await asyncio.to_thread(client.wait_for_action, action_id, timeout_sec=2)
    assert dispatched == [action_id]
    assert terminal["receipt"]["final_state"] == "COMPLETED"
    await facade.aclose()


@pytest.mark.parametrize("loss", [False, True])
async def test_ros_simulation_ticket_survives_without_polling_and_accepts_bound_lease_fault(
    shadow_boundary, monkeypatch, loss
):
    from pathlib import Path

    facade, daemon, released, dispatched = shadow_boundary
    monkeypatch.setenv("ROSCLAW_ROS_EXPERT", "1")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "integrations/ros_probe/acceptance")
    )
    import governed_navigation_run as probe

    build = facade._build_action

    def short_lease(**kwargs):
        action, mode = build(**kwargs)
        action.lease_ttl_ms = 600
        action.renew_interval_ms = 125
        return action, mode

    monkeypatch.setattr(facade, "_build_action", short_lease)
    # The public SIM tool still requires the explicit ROS expert profile.
    ticket = await _submit(facade, execution_mode="SIMULATION", wait_timeout_sec=0)
    action_id = ticket["action_id"]
    try:
        await asyncio.sleep(0.9)
        status = daemon.get_action_status(action_id)
        assert status["state"] == "RUNNING"
        assert status["action_lease"]["last_renewed_at"] > ticket["action_lease"]["last_renewed_at"]
        assert status["execution_mode"] == "SIMULATION"
        if loss:
            with pytest.raises(ValueError):
                await probe.stop_simulation_renewal(
                    facade, daemon, {**ticket, "execution_mode": "REAL"}
                )
            baseline = await probe.stop_simulation_renewal(facade, daemon, ticket)
            assert baseline["action_lease"]["ttl_ms"] == 600
            async with asyncio.timeout(3):
                while True:
                    final = await facade.get_action_status(action_id)
                    if final["receipt"] is not None:
                        break
                    await asyncio.sleep(0.02)
            assert final["action_lease"]["last_renewed_at"] == baseline["action_lease"]["last_renewed_at"]
            assert "ACTION_LEASE_EXPIRED" in str(final["receipt"])
        else:
            released.set()
            final = await asyncio.to_thread(daemon.wait_for_action, action_id, timeout_sec=2)
            assert final["receipt"]["final_state"] == "COMPLETED"
        assert dispatched == [action_id]
    finally:
        await facade.aclose()


async def test_ros_simulation_does_not_expand_the_default_action_catalog(shadow_boundary, monkeypatch):
    from rosclaw.mcp.schemas.common import MCPError

    monkeypatch.delenv("ROSCLAW_ROS_EXPERT", raising=False)
    facade, _client, _released, dispatched = shadow_boundary
    with pytest.raises(MCPError) as captured:
        await _submit(facade, execution_mode="SIMULATION")
    assert captured.value.code == "INVALID_EXECUTION_MODE"
    assert not dispatched


async def test_external_simulation_journey_uses_registered_tools_and_preserves_errors(
    shadow_boundary, monkeypatch, tmp_path
):
    from pathlib import Path

    from rosclaw.mcp import tools
    from rosclaw.mcp.schemas.common import MCPError

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "integrations/ros_probe/acceptance"))
    from simulation_tools import call_simulation_tool

    facade, client, released, dispatched = shadow_boundary
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setenv("ROSCLAW_ROS_EXPERT", "1")
    token = tools.tool_session.set(tools.ToolSession(client=facade))
    try:
        args = {
            "capability_id": "fixture.shadow",
            "execution_mode": "SIMULATION",
            "body_snapshot_hash": "sha256:fixture",
            "arguments": {},
            "wait_timeout_sec": 0,
        }
        with pytest.raises(ValueError):
            await call_simulation_tool(tools.request_action, **{**args, "execution_mode": "REAL"})
        with pytest.raises(MCPError) as unknown:
            await call_simulation_tool(tools.get_action_status, action_id="not-submitted")
        assert unknown.value.code == "ACTION_NOT_FOUND"
        ticket = await call_simulation_tool(tools.request_action, **args)
        assert ticket["execution_mode"] == "SIMULATION"
        action_id = ticket["action_id"]
        assert action_id in facade._action_supervisors
        status = await call_simulation_tool(tools.get_action_status, action_id=action_id)
        assert status["action_id"] == action_id
        released.set()
        final = await asyncio.to_thread(client.wait_for_action, action_id, timeout_sec=2)
        assert final["receipt"]["final_state"] == "COMPLETED"
        assert dispatched == [action_id]
        late = await call_simulation_tool(
            tools.cancel_action, action_id=action_id, expected_action_ref=ticket["action_ref"]
        )
        assert late["state"] == "FINISHED" and late["cancelled"] is False
        assert (tmp_path / "logs/mcp/audit.jsonl").is_file()
    finally:
        await facade.aclose()
        tools.tool_session.reset(token)


@pytest.mark.parametrize("outcome", ["confirmed", "host_exit", "stalled"])
async def test_pending_cancel_does_not_close_the_owner_or_extend_its_lease(
    shadow_boundary, monkeypatch, outcome
):
    facade, client, released, dispatched = shadow_boundary
    _set_lease(facade, monkeypatch, ttl_ms=1200, interval_ms=100)
    refused = threading.Event()
    attempts = []
    renew = client.renew_action_lease

    def record(*args, **kwargs):
        try:
            return renew(*args, **kwargs)
        except DaemonRequestError as exc:
            attempts.append(exc.code)
            refused.set()
            raise

    lost = threading.Event()
    status = client.get_action_status

    def drop_first_read(action_id, *, expected_action_ref=None):
        if refused.is_set() and not lost.is_set():
            from rosclaw.daemon.client import DaemonResponseLostError

            lost.set()
            raise DaemonResponseLostError("TRUNCATED_FRAME", "lost cancellation status")
        return status(action_id, expected_action_ref=expected_action_ref)

    monkeypatch.setattr(client, "renew_action_lease", record)
    monkeypatch.setattr(client, "get_action_status", drop_first_read)
    try:
        ticket = await facade.request_action(
            capability_id="fixture.cancel",
            body_snapshot_hash="sha256:fixture",
            arguments={},
            wait_timeout_sec=0.03,
        )
        key, ref = ticket["action_id"], ticket["action_ref"]
        session = ticket["session_id"]
        async with asyncio.timeout(2):
            while not dispatched:
                await asyncio.sleep(0.01)
        ack = await facade.cancel_action(key, expected_action_ref=ref)
        assert ack["cancel_requested"] and not ack["physical_stop_observed"]
        before = status(key, expected_action_ref=ref)
        assert await asyncio.to_thread(refused.wait, 1)
        assert await asyncio.to_thread(lost.wait, 1)
        await asyncio.sleep(0.22)
        assert not released.is_set()
        assert client.get_session(session)["session"]["state"] == "ACTIVE"
        current = client.get_action_status(key, expected_action_ref=ref)
        assert current["cancel_requested"] and current["state"] == "RUNNING"
        assert current["action_lease"] == before["action_lease"]
        assert not current["action_lease"]["active"]
        if outcome == "confirmed":
            released.set()
        elif outcome == "host_exit":
            await facade.aclose()
        else:
            assert await asyncio.to_thread(released.wait, 2)
        final = await asyncio.to_thread(
            client.wait_for_action, key, expected_action_ref=ref, timeout_sec=2
        )
        assert final["final_state"] == {
            "confirmed": "CANCELLED",
            "host_exit": "ORPHANED",
            "stalled": "TIMED_OUT",
        }[outcome]
        assert attempts == ["ACTION_CANCEL_PENDING"]
        assert dispatched == [key]
        async with asyncio.timeout(2):
            while client.get_session(session)["session"]["state"] != "CLOSED":
                await asyncio.sleep(0.01)
    finally:
        released.set()
        await facade.aclose()


@pytest.mark.parametrize("code", ["ACTION_NOT_ACTIVE", "LEDGER_UNAVAILABLE"])
async def test_refused_heartbeat_is_not_a_terminal_receipt(shadow_boundary, monkeypatch, code):
    facade, client, released, dispatched = shadow_boundary
    _set_lease(facade, monkeypatch, ttl_ms=1800, interval_ms=100)
    refuse = threading.Event()
    reads = []
    original = client.renew_action_lease
    status = client.get_action_status

    def renew(*args, **kwargs):
        if refuse.is_set():
            raise DaemonRequestError(code, "no extension during terminal processing")
        return original(*args, **kwargs)

    def observe(action_id, *, expected_action_ref=None):
        if refuse.is_set():
            reads.append((action_id, expected_action_ref))
        return status(action_id, expected_action_ref=expected_action_ref)

    monkeypatch.setattr(client, "renew_action_lease", renew)
    monkeypatch.setattr(client, "get_action_status", observe)
    try:
        ticket = await _submit(facade)
        key, ref = ticket["action_id"], ticket["action_ref"]
        refuse.set()
        async with asyncio.timeout(1):
            while not reads and key in facade._action_supervisors:
                await asyncio.sleep(0.01)
        assert reads and set(reads) == {(key, ref)}
        assert client.get_session(ticket["session_id"])["session"]["state"] == "ACTIVE"
        released.set()
        async with asyncio.timeout(2):
            while key in facade._action_supervisors:
                await asyncio.sleep(0.01)
        assert client.get_session(ticket["session_id"])["session"]["state"] == "CLOSED"
        assert status(key, expected_action_ref=ref)["final_state"] == "COMPLETED"
        assert dispatched == [key]
    finally:
        released.set()
        await facade.aclose()


@pytest.mark.parametrize("shutdown", [
    "eof", "SIGINT", "SIGTERM", "partial", "inflight", "busy_stdout", "read_resume", "busy_eof", "reader_gone",
    "idle_reader_gone",
])
async def test_stdio_disconnect_retires_action_without_waiting_for_stdin(
    shadow_boundary, tmp_path, shutdown,
):
    """Model a host which signals its child while still holding both pipes."""
    import json
    import signal

    _, client, released, dispatched = shadow_boundary
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "rosclaw.entrypoint", "mcp", "serve",
        "--project", str(tmp_path), "--robot-id", "fixture", "--tool-profile", "compat",
        env={
            **os.environ,
            "ROSCLAW_HOME": str(tmp_path / "workspace"),
            "ROSCLAW_DAEMON_SOCKET": str(client.socket_path),
        },
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        limit=1024 * 1024,
    )

    async def send(method, params, request_id=None, *, read_reply=True):
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if request_id is not None:
            msg["id"] = request_id
        proc.stdin.write((json.dumps(msg) + "\n").encode())
        await proc.stdin.drain()
        if request_id is not None and read_reply:
            async with asyncio.timeout(20):
                while True:
                    data = await proc.stdout.readline()
                    assert data, proc.returncode
                    reply = json.loads(data)
                    if reply.get("id") == request_id:
                        assert "error" not in reply, reply
                        return reply["result"]

    try:
        await send("initialize", {
            "protocolVersion": "2025-11-25", "capabilities": {},
            "clientInfo": {"name": "local-test", "version": "1"},
        }, 1)
        await send("notifications/initialized", {})
        action_id = f"stdio-{shutdown.lower()}"
        waiting = shutdown == "inflight"
        result = await send("tools/call", {"name": "request_action", "arguments": {
            "capability_id": "fixture.shadow", "body_snapshot_hash": "sha256:fixture",
            "action_id": action_id, "arguments": {}, "wait_timeout_sec": 10 if waiting else 0.02,
        }}, 2, read_reply=not waiting)
        async with asyncio.timeout(5):
            while not dispatched:
                await asyncio.sleep(0.01)
        if waiting:
            ticket = client.get_action_status(action_id)
        else:
            assert not result.get("isError"), result
            ticket = result["structuredContent"]["data"]
        if shutdown in {"busy_stdout", "busy_eof", "read_resume"}:
            # Host stops reading after a burst of discovery calls. The child
            # must not postpone the stop behind a blocked write.
            proc.stdout._transport.pause_reading()
            try:
                for i in range(8):
                    await send("tools/list", {}, i + 3, read_reply=False)
                await asyncio.sleep(0.5)
                if shutdown == "read_resume":
                    proc.stdout._transport.resume_reading()
                    async with asyncio.timeout(5):
                        responses = [json.loads(await proc.stdout.readline()) for _ in range(8)]
                        assert sorted(r["id"] for r in responses) == list(range(3, 11))
                        assert all(len(r["result"]["tools"]) > 10 for r in responses)
            finally:
                if shutdown == "read_resume":
                    proc.stdout._transport.resume_reading()
        assert ticket["action_id"] == action_id, ticket
        assert not released.is_set() and dispatched == [action_id]
        if shutdown in {"reader_gone", "idle_reader_gone"}:
            proc.stdout._transport.close()
            if shutdown == "reader_gone":
                await send("tools/list", {}, 4, read_reply=False)
        elif shutdown in {"eof", "busy_eof"}:
            proc.stdin.close()
        else:
            if shutdown == "partial":
                proc.stdin.write(b'{"jsonrpc":')
                await proc.stdin.drain()
            proc.send_signal(signal.SIGINT if shutdown == "SIGINT" else signal.SIGTERM)
        assert await asyncio.to_thread(released.wait, 2), "no stop before EOF or lease expiry"
        async with asyncio.timeout(5):
            while proc.returncode is None:
                await asyncio.sleep(0.02)
        assert proc.returncode == 0
        assert client.get_session(ticket["session_id"])["session"]["state"] == "CLOSED"
        terminal = await asyncio.to_thread(client.wait_for_action, action_id, timeout_sec=2)
        assert terminal["receipt"]["final_state"] == "ORPHANED"
        assert dispatched == [action_id]
    finally:
        if proc.returncode is None:
            proc.kill()
        proc.stdin.close()
        proc.stdout._transport.resume_reading()
        await proc.stdout.read()
        await proc.wait()
