"""Drop the action ID between independent stdio hosts while supervision stays live."""

from __future__ import annotations

import asyncio
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

import rosclaw
from rosclaw.daemon.ledger import DaemonLedger
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.kernel import (
    ActionExecutionResult,
    ActionGateway,
    ActionState,
    EvidenceLevel,
    ExecutionMode,
)

_BODY = "handoff-test"
_IMMUTABLE = (
    "action_id",
    "action_ref",
    "capability_id",
    "execution_mode",
    "deadline_at",
    "required_evidence",
    "orphan_policy",
    "submitted_at",
)


@asynccontextmanager
async def _host(home, socket):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "rosclaw.entrypoint", "mcp", "serve", "--tool-profile", "harness"],
        env={
            "ROSCLAW_HOME": str(home),
            "ROSCLAW_DAEMON_SOCKET": str(socket),
            "PYTHONPATH": str(Path(rosclaw.__file__).resolve().parents[1]),
        },
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        yield session


async def _read(host, tool, **params):
    result = await host.call_tool(tool, params)
    assert not result.is_error, result.content
    return result.structured_content["data"]


async def _recover(host, body, saved_ref):
    """Only the exact body and one public reference cross the session boundary."""
    active = await _read(host, "get_action_status", active_for_body=body)
    assert active["body_id"] == body and active["truncated"] is False
    assert len(active["active_actions"]) == 2
    for private in ("session_id", "admission_id", "action_intent_hash", "arguments", "daemon_peer"):
        assert private not in str(active)
    (match,) = [row for row in active["active_actions"] if row["action_ref"] == saved_ref]
    (other,) = [row for row in active["active_actions"] if row["action_ref"] != saved_ref]
    conflict = await host.call_tool(
        "get_action_status",
        {
            "action_id": other["action_id"],
            "expected_action_ref": saved_ref,
        },
    )
    assert conflict.is_error and conflict.structured_content["error"]["code"] == "ACTION_REF_MISMATCH"
    assert other["action_ref"] not in str(conflict.content)
    status = await _read(
        host, "get_action_status", action_id=match["action_id"], expected_action_ref=saved_ref
    )
    assert status["body_id"] == body
    for field in (*_IMMUTABLE, "state", "started_at", "cancel_requested"):
        assert status[field] == match[field]
    return active, match


async def _submit_pair(owner, running, index):
    submitted = []
    for slot in range(2):
        ticket = await _read(
            owner,
            "request_action",
            capability_id="fixture.shadow",
            body_id=_BODY,
            body_snapshot_hash="sha256:" + "a" * 64,
            arguments={"sample": index * 2 + slot},
            wait_timeout_sec=0,
            timeout_sec=60,
        )
        submitted.append(ticket)
    assert await asyncio.to_thread(running.wait, 5)
    prior = await _read(owner, "get_action_status", active_for_body=_BODY)
    assert [row["state"] for row in prior["active_actions"]] == ["RUNNING", "QUEUED"]
    return submitted, prior


async def _resume(owner, reader, release, index, submitted, prior):
    target = submitted[index % 2]
    after, match = await _recover(reader, _BODY, target["action_ref"])
    assert after["daemon_instance_id"] == prior["daemon_instance_id"]
    before = prior["active_actions"][index % 2]
    # Lease renewal belongs to the live owner and can race either snapshot.
    for row in (match, before):
        assert row["lease_expires_at"]
        assert all(row[key] == target[key] for key in _IMMUTABLE)
    assert {k: v for k, v in match.items() if k != "lease_expires_at"} == {
        k: v for k, v in before.items() if k != "lease_expires_at"
    }
    release.set()
    for slot, ticket in enumerate(submitted):
        while True:
            final = await _read(
                owner,
                "get_action_status",
                action_id=ticket["action_id"],
                expected_action_ref=ticket["action_ref"],
            )
            if final["state"] == "FINISHED":
                break
            await asyncio.sleep(0.01)
        assert final["receipt"]["final_state"] == "COMPLETED"
        assert final["receipt"]["observations"] == [{"sample": index * 2 + slot}]
        if ticket is target:
            original = final["receipt"]
    retrieved = await _read(
        reader,
        "get_execution_receipt",
        run_reference=match["action_id"],
        expected_action_ref=match["action_ref"],
    )
    assert retrieved["receipt"] == original
    assert retrieved["action_ref"] == target["action_ref"]
    return [t["action_id"] for t in submitted], {
        "daemon_instance_id": prior["daemon_instance_id"],
        "body_id": prior["body_id"],
        "before": before,
        "after": match,
        "receipt": original,
        "readback": retrieved["receipt"],
    }


async def run_handoffs(root, count):
    release, running = threading.Event(), threading.Event()
    dispatches, requests, expected, records = [], [], [], []

    def execute(action):
        dispatches.append(action.action_id)
        running.set()
        assert release.wait(50)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            observations=[{"sample": action.arguments["sample"]}],
        )

    gateway = ActionGateway()
    gateway.register_executor("fixture.shadow", ExecutionMode.SHADOW, execute)
    runtime = SimpleNamespace(
        config=SimpleNamespace(robot_id=_BODY),
        submit_action=gateway.submit,
        action_gateway=gateway,
        request_emergency_stop=lambda *_a, **_k: release.set(),
        stop=release.set,
    )
    socket = root / "d.sock"
    with DaemonLedger(root / "ledger") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger, max_workers=1)
        daemon = RosclawDaemon(service=service, socket_path=socket)
        dispatch = daemon._dispatch
        renewals = []

        def trace(method, params, peer):
            requests.append((peer.pid, method))
            result = dispatch(method, params, peer)
            if method == "action.lease.renew_bound":
                renewals.append((params["action_id"], params["expected_action_ref"]))
            return result

        daemon._dispatch = trace
        daemon.start()
        try:
            async with _host(root / "owner", socket) as owner:
                for index in range(count):
                    running.clear()
                    release.clear()
                    async with asyncio.timeout(40):
                        submitted, prior = await _submit_pair(owner, running, index)
                        async with _host(root / f"reader-{index}", socket) as reader:
                            ids, report = await _resume(
                                owner, reader, release, index, submitted, prior
                            )
                            expected.extend(ids)
                            records.append(report)
        finally:
            release.set()
            daemon.stop()
        submissions = ledger.events(entity_kind="ACTION", event_type="ACTION_SUBMITTED")
        assert [event.entity_id for event in submissions] == dispatches == expected
        assert len(set(expected)) == count * 2
        assert len({event.payload["action_ref"] for event in submissions}) == count * 2
        assert sum(method == "action.request" for _, method in requests) == len(expected)
        assert all(method != "action.lease.renew" for _, method in requests)
        assert set(renewals) == {(e.entity_id, e.payload["action_ref"]) for e in submissions}
        (owner_pid,) = {pid for pid, method in requests if method == "action.request"}
        readers = {pid for pid, _ in requests if pid != owner_pid}
        assert len(readers) == count
        for pid in readers:
            assert [method for peer, method in requests if pid == peer] == [
                "action.active",
                "action.status",
                "action.status",
                "action.receipt",
            ]
        return {
            "sessions": records,
            "submissions": [e.entity_id for e in submissions],
            "dispatches": dispatches,
            "renewals": renewals,
            "requests": requests,
        }


async def test_live_handoff_with_same_body_distractor(tmp_path):
    await run_handoffs(tmp_path, 2)


async def test_cancel_after_handoff_targets_only_one_submission(tmp_path):
    import pytest

    from rosclaw.daemon.client import DaemonClient, DaemonRequestError

    running, release = threading.Event(), threading.Event()
    dispatched, cancelled = [], []

    class Executor:
        def __call__(self, action):
            dispatched.append(action.action_id)
            running.set()
            assert release.wait(30)
            return ActionExecutionResult(
                final_state=ActionState.CANCELLED, evidence_level=EvidenceLevel.REQUESTED
            )

        def request_cancel(self, action_id):
            cancelled.append(action_id)
            return True

    gateway = ActionGateway()
    gateway.register_executor("fixture.shadow", ExecutionMode.SHADOW, Executor())
    runtime = SimpleNamespace(
        config=SimpleNamespace(robot_id=_BODY),
        submit_action=gateway.submit,
        action_gateway=gateway,
        request_emergency_stop=lambda *_a, **_k: release.set(),
        stop=release.set,
    )
    socket = tmp_path / "d.sock"
    client = DaemonClient(socket_path=socket)
    with DaemonLedger(tmp_path / "ledger") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger, max_workers=1)
        daemon = RosclawDaemon(service=service, socket_path=socket)
        daemon.start()
        try:
            async with (
                _host(tmp_path / "owner", socket) as owner,
                _host(tmp_path / "reader", socket) as reader,
            ):
                (active, queued), _ = await _submit_pair(owner, running, 0)
                schema = next(
                    t.input_schema
                    for t in (await reader.list_tools()).tools
                    if t.name == "cancel_action"
                )
                assert "expected_action_ref" in schema["required"]
                for target, other in ((active, queued), (queued, active)):
                    wrong = {
                        "action_id": target["action_id"],
                        "expected_action_ref": other["action_ref"],
                    }
                    result = await reader.call_tool("cancel_action", wrong)
                    assert (
                        result.is_error
                        and result.structured_content["error"]["code"] == "ACTION_REF_MISMATCH"
                    )
                    assert target["action_ref"] not in str(result.content)
                    for method, params, code in (
                        (
                            "action.cancel",
                            {"action_id": target["action_id"]},
                            "ACTION_REF_REQUIRED",
                        ),
                        ("action.cancel", wrong, "ACTION_REF_REQUIRED"),
                        (
                            "action.lease.renew",
                            {"action_id": target["action_id"], "session_id": "stale"},
                            "ACTION_REF_REQUIRED",
                        ),
                        ("action.cancel_bound", {**wrong, "extra": True}, "INVALID_ARGUMENT"),
                    ):
                        with pytest.raises(DaemonRequestError) as caught:
                            client.call(method, params)
                        assert caught.value.code == code
                assert not cancelled
                assert not ledger.events(event_type="ACTION_CANCEL_REQUESTED")
                assert client.get_action_status(queued["action_id"])["state"] == "QUEUED"

                async def cancel(ticket):
                    ack = await _read(
                        reader,
                        "cancel_action",
                        action_id=ticket["action_id"],
                        expected_action_ref=ticket["action_ref"],
                    )
                    assert ack["action_ref"] == ticket["action_ref"]
                    return ack

                sealed = await cancel(queued)
                assert sealed["cancelled"] and sealed["receipt"]["final_state"] == "CANCELLED"
                assert not cancelled
                # Lose the reply after the daemon persisted the first request.
                from rosclaw.daemon.client import DaemonResponseLostError

                original = client.call
                attempts = []

                def lose_reply(method, params):
                    attempts.append(method)
                    original(method, params)
                    raise DaemonResponseLostError("TRUNCATED_FRAME", "lost")

                client.call = lose_reply
                try:
                    with pytest.raises(DaemonRequestError) as unknown:
                        client.cancel_action(
                            active["action_id"], expected_action_ref=active["action_ref"]
                        )
                    assert unknown.value.code == "OUTCOME_UNKNOWN"
                    assert unknown.value.details["action_ref"] == active["action_ref"]
                    assert attempts == ["action.cancel_bound"]
                finally:
                    client.call = original
                observed = await _read(
                    reader,
                    "get_action_status",
                    action_id=active["action_id"],
                    expected_action_ref=active["action_ref"],
                )
                assert observed["cancel_requested"] is True
                for _ in range(2):
                    ack = await cancel(active)
                    assert ack["cancel_requested"] and not ack["cancelled"]
                    assert ack["physical_stop_observed"] is False
                release.set()
                terminal = await asyncio.to_thread(
                    client.wait_for_action, active["action_id"], timeout_sec=3
                )
                assert terminal["receipt"]["final_state"] == "CANCELLED"
                assert (await cancel(active))["state"] == "CANCELLED"
                stale = await reader.call_tool("cancel_action", wrong)
                assert (
                    stale.is_error
                    and stale.structured_content["error"]["code"] == "ACTION_REF_MISMATCH"
                )
                assert dispatched == cancelled == [active["action_id"]]
                assert len(ledger.events(event_type="ACTION_CANCEL_REQUESTED")) == 1
        finally:
            release.set()
            daemon.stop()
