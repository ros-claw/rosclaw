"""The old Python tools must use the same supervised SHADOW path as stdio."""

from __future__ import annotations

import asyncio

import pytest

from rosclaw.core.event_bus import EventBus
from rosclaw.daemon.client import DaemonResponseLostError
from rosclaw.mcp.legacy_hub import MCPHub
from tests.mcp.adapters.test_shadow_action_lifecycle import shadow_boundary as shadow_boundary


def _hub(boundary, monkeypatch):
    _, client, _, _ = boundary
    monkeypatch.setattr(
        client, "get_capability_inventory", lambda *a, **kw: {"body": {"configured": False}}
    )
    hub = MCPHub(EventBus(), robot_id="fixture", daemon_client=client)
    hub.initialize()
    return hub


@pytest.mark.parametrize("method", ["move_joints", "grasp"])
@pytest.mark.parametrize("wait", [0, 0.02])
async def test_legacy_shadow_preserves_ticket_renews_and_stops_with_host(
    shadow_boundary, monkeypatch, method, wait
):
    _, client, released, dispatched = shadow_boundary
    hub = _hub(shadow_boundary, monkeypatch)
    original = client.call
    calls = []

    def drop_ack(method, params=None, **kwargs):
        calls.append(method)
        result = original(method, params, **kwargs)
        if method == "action.request":
            raise DaemonResponseLostError("TRUNCATED_FRAME", "lost after admission")
        return result

    monkeypatch.setattr(client, "call", drop_ack)
    try:
        result = await hub.handle_tool_call(
            method,
            {
                "action_id": "legacy-one",
                "body_snapshot_hash": "sha256:fixture",
                "joint_positions": [0.1],
                "wait_timeout_sec": wait,
            },
        )
        assert result["status"] in ("queued", "running"), result
        assert result["action_id"] == "legacy-one"
        assert result["execution_mode"] == "SHADOW"
        assert result["usable_for_real_execution"] is False
        assert (
            not {"daemon_peer", "session_id", "action_intent_hash", "action_created_by_request"}
            & result.keys()
        )
        async with asyncio.timeout(2):
            while "action.lease.renew_bound" not in calls or not dispatched:
                await asyncio.sleep(0.01)
        assert calls.count("action.request") == calls.count("action.reconcile") == 1
        assert dispatched == ["legacy-one"]
    finally:
        hub.stop()
    async with asyncio.timeout(2):
        while client.get_action_status("legacy-one")["state"] != "FINISHED":
            await asyncio.sleep(0.02)
    assert client.get_session("legacy-one")["session"]["state"] == "CLOSED"
    assert released.is_set()
    assert client.get_execution_receipt("legacy-one")["receipt"]["final_state"] == "ORPHANED"


@pytest.mark.parametrize(
    "args,expected",
    [
        ({"execution_mode": "REAL"}, "INTERACTION_REQUIRED"),
        ({"execution_mode": "SIMULATION"}, "INVALID_EXECUTION_MODE"),
        ({"wait_timeout_sec": False}, "INVALID_ARGUMENT"),
        ({"wait_timeout_sec": float("nan")}, "INVALID_ARGUMENT"),
        ({"timeout_sec": -1}, "INVALID_ARGUMENT"),
    ],
)
async def test_legacy_rejects_unsupported_request_before_admission(
    shadow_boundary, monkeypatch, args, expected
):
    hub = _hub(shadow_boundary, monkeypatch)
    _, client, _, dispatched = shadow_boundary
    calls = []
    original = client.call

    def record(method, params=None, **kwargs):
        calls.append(method)
        return original(method, params, **kwargs)

    monkeypatch.setattr(client, "call", record)
    try:
        result = await hub.handle_tool_call(
            "grasp", {"body_snapshot_hash": "sha256:fixture", "wait_timeout_sec": 0, **args}
        )
        assert result["status"] == "blocked" and result["error"] == expected
        if expected == "INTERACTION_REQUIRED":
            assert result["replacement_tool"] == "request_guarded_action"
        assert not {"action.request", "session.create_owned"} & set(calls)
        assert not dispatched
    finally:
        hub.stop()


async def test_legacy_unknown_keeps_lookup_key_without_leaking_detail(shadow_boundary, monkeypatch):
    _, client, released, dispatched = shadow_boundary
    hub = _hub(shadow_boundary, monkeypatch)
    original = client.call
    calls = []

    def lost(method, params=None, **kwargs):
        calls.append(method)
        result = original(method, params, **kwargs)
        if method in {"action.request", "action.reconcile"}:
            raise DaemonResponseLostError("INVALID_RESPONSE", "/private/daemon/secret")
        return result

    monkeypatch.setattr(client, "call", lost)
    try:
        result = await hub.handle_tool_call(
            "grasp", {"action_id": "look-up", "body_snapshot_hash": "sha256:fixture"}
        )
        assert result["action_id"] == "look-up"
        assert result["status"] == "unknown" and result["error_code"] == "OUTCOME_UNKNOWN"
        assert result["command_dispatched"] is None and result["usable_for_real_execution"] is False
        assert calls.count("action.request") == calls.count("action.reconcile") == 1
        assert "/private" not in str(result)
        assert len(dispatched) <= 1
    finally:
        released.set()
        hub.stop()


async def test_legacy_shutdown_and_reinitialization_are_balanced(shadow_boundary, monkeypatch):
    hub = _hub(shadow_boundary, monkeypatch)
    _, _, released, dispatched = shadow_boundary
    released.set()
    bus = hub.event_bus
    for _ in range(2):
        assert bus._subscribers[bus._norm("agent.response")].count(hub._on_agent_response) == 1
        await hub.aclose()
        assert not any(
            getattr(callback, "__self__", None) is hub
            for callbacks in bus._subscribers.values()
            for callback in callbacks
        )
        blocked = await hub.handle_tool_call("grasp", {"body_snapshot_hash": "sha256:fixture"})
        assert blocked["status"] == "blocked"
        hub.initialize()
    assert not dispatched
    result = await hub.handle_tool_call("grasp", {"body_snapshot_hash": "sha256:fixture"})
    assert result["status"] == "completed"
    assert dispatched == [result["action_id"]]
    await hub.aclose()


async def test_lost_stop_reply_never_claims_rejection_or_physical_stop(
    shadow_boundary, monkeypatch
):
    _, client, _, _ = shadow_boundary
    hub = _hub(shadow_boundary, monkeypatch)
    calls = []

    def lost(reason, **kwargs):
        calls.append(reason)
        raise DaemonResponseLostError("DAEMON_UNAVAILABLE", "private-device-name")

    monkeypatch.setattr(client, "emergency_stop", lost)
    result = await hub.handle_tool_call("emergency_stop", {})
    assert result["request_dispatched"] is None
    assert result["error"] == "OUTCOME_UNKNOWN"
    assert not result["physical_stop_observed"] and not result["stopped"]
    assert "private-device-name" not in str(result)
    assert calls == ["LLM emergency stop command"]
    await hub.aclose()


@pytest.mark.parametrize(
    "key,value", [("action_id", 7), ("action_id", " "), ("body_snapshot_hash", 4)]
)
async def test_invalid_compatibility_action_id_or_snapshot_blocks_early(
    shadow_boundary, monkeypatch, key, value
):
    _, _, released, dispatched = shadow_boundary
    released.set()
    hub = _hub(shadow_boundary, monkeypatch)
    try:
        result = await hub.handle_tool_call(
            "grasp", {"body_snapshot_hash": "sha256:fixture", key: value}
        )
        assert result["status"] == "blocked" and result["error"] == "INVALID_ARGUMENT"
        assert not dispatched
    finally:
        await hub.aclose()
