"""MCP wrapper coverage for the rosclawd control-plane tools."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from rosclaw.kernel import ActionEnvelope, ExecutionMode
from rosclaw.mcp.adapters.runtime_client import RuntimeClient
from rosclaw.mcp.tools import (
    cancel_action,
    cancel_approval,
    get_action_status,
    get_approval_status,
    get_runtime_status,
    request_action,
    request_guarded_action,
    set_client,
)


class _FakeDaemon:
    def __init__(self) -> None:
        self.action: ActionEnvelope | None = None
        self.created_sessions: list[str] = []
        self.closed_sessions: list[tuple[str, str]] = []

    def create_session(self, **kwargs: Any) -> dict[str, Any]:
        session_id = str(kwargs["session_id"])
        self.created_sessions.append(session_id)
        return {"session_id": session_id, "state": "ACTIVE"}

    def close_session(self, session_id: str, *, reason: str) -> dict[str, Any]:
        self.closed_sessions.append((session_id, reason))
        return {"session_id": session_id, "state": "CLOSED"}

    def get_runtime_status(self) -> dict[str, Any]:
        return {
            "running": True,
            "daemon_pid": 4242,
            "daemon_uid": 991,
            "southbound_owner": "rosclawd",
        }

    def request_action(self, action: ActionEnvelope) -> dict[str, Any]:
        self.action = action
        return {"action_id": action.action_id, "state": "QUEUED"}

    def wait_for_action(self, action_id: str, *, timeout_sec: float) -> dict[str, Any]:
        return {
            "action_id": action_id,
            "state": "FINISHED",
            "receipt": {
                "action_id": action_id,
                "execution_mode": "REAL",
                "final_state": "BLOCKED",
                "evidence_level": "REQUESTED",
                "trust_level": "UNVERIFIED",
                "usable_for_real_execution": False,
                "errors": [{"code": "AUTHORIZATION_REQUIRED"}],
            },
        }

    def get_action_status(self, action_id: str) -> dict[str, Any]:
        return {"action_id": action_id, "state": "FINISHED", "receipt": None}

    def list_active_actions(self, body_id: str) -> dict[str, Any]:
        assert body_id == "rh56-test"
        return {"active_actions": [{"action_id": "pending"}], "truncated": False}

    def get_operator_proposal(self, request_id: str) -> dict[str, Any]:
        return {
            "proposal": {"request_id": request_id, "state": "CREATED"},
            "permit_exposed": False,
        }

    def cancel_operator_proposal(self, request_id: str) -> dict[str, Any]:
        return {
            "proposal": {"request_id": request_id, "state": "CANCELLED"},
            "command_dispatched": False,
            "permit_exposed": False,
        }

    def cancel_action(self, action_id: str) -> dict[str, Any]:
        return {
            "action_id": action_id,
            "state": "FINISHED",
            "cancelled": False,
        }


@pytest.fixture(autouse=True)
def _daemon_client() -> _FakeDaemon:
    daemon = _FakeDaemon()
    set_client(
        RuntimeClient(
            project_root=Path("/tmp/rosclaw-control-plane-tools"),
            robot_id="rh56-test",
            runtime_profile={},
            daemon_client=daemon,
        )
    )
    return daemon


def _payload(raw: str) -> dict[str, Any]:
    payload = json.loads(raw)
    assert payload["ok"] is True
    return payload["data"]


async def test_runtime_status_is_reported_by_daemon() -> None:
    data = _payload(await get_runtime_status())

    assert data["running"] is True
    assert data["southbound_owner"] == "rosclawd"
    assert data["trust_level"] == "DAEMON_REPORTED"


async def test_real_action_requires_contextual_guarded_tool(
    _daemon_client: _FakeDaemon,
) -> None:
    schema = inspect.signature(request_action)
    assert "principal_id" not in schema.parameters
    assert "approval_id" not in schema.parameters

    payload = json.loads(
        await request_action(
            capability_id="rh56.finger.move",
            arguments={"finger": "index", "delta_raw": 20},
            execution_mode="REAL",
            body_snapshot_hash="sha256:body",
            action_id="action-tool-test",
        )
    )
    assert payload["ok"] is False
    assert payload["error"]["code"] == "INTERACTION_REQUIRED"
    assert _daemon_client.action is None


async def test_action_defaults_to_shadow_when_mode_is_omitted(
    _daemon_client: _FakeDaemon,
) -> None:
    _payload(
        await request_action(
            capability_id="rh56.finger.move",
            arguments={"finger": "index", "delta_raw": 0},
            body_snapshot_hash="sha256:body",
            action_id="action-tool-default-mode",
        )
    )

    assert _daemon_client.action is not None
    assert _daemon_client.action.execution_mode is ExecutionMode.SHADOW
    assert _daemon_client.created_sessions == ["action-tool-default-mode"]
    assert _daemon_client.closed_sessions == [
        ("action-tool-default-mode", "action_finished")
    ]


async def test_active_handoff_uses_explicit_body_without_mutation(_daemon_client) -> None:
    data = _payload(await get_action_status(active_for_body="rh56-test"))
    assert data["active_actions"] == [{"action_id": "pending"}]
    assert data["usable_for_real_execution"] is False
    assert data["execution_mode"] == "NONE"
    assert _daemon_client.action is None and not _daemon_client.created_sessions


@pytest.mark.parametrize(
    "params",
    [{}, {"active_for_body": " "}, {"action_id": "id", "active_for_body": "rh56-test"}],
)
async def test_active_handoff_needs_exactly_one_selector(params) -> None:
    envelope = json.loads(await get_action_status(**params))
    assert not envelope["ok"] and envelope["error"]["code"] == "INVALID_ARGUMENT"


async def test_action_status_and_cancel_are_bounded_daemon_calls() -> None:
    status = _payload(await get_action_status(action_id="action-tool-test"))
    cancelled = _payload(await cancel_action(action_id="action-tool-test"))

    assert status["state"] == "FINISHED"
    assert cancelled["cancelled"] is False


async def test_approval_status_and_cancel_never_expose_operator_material() -> None:
    status = _payload(await get_approval_status(request_id="proposal-tool-test"))
    cancelled = _payload(await cancel_approval(request_id="proposal-tool-test"))

    assert status["proposal"]["state"] == "CREATED"
    assert cancelled["proposal"]["state"] == "CANCELLED"
    assert cancelled["command_dispatched"] is False
    assert cancelled["permit_exposed"] is False


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize(
    "field,value",
    [("timeout_sec", 0), ("timeout_sec", 3601), ("wait_timeout_sec", -1),
     ("wait_timeout_sec", float("nan")), ("wait_timeout_sec", float("inf"))],
)
async def test_invalid_time_budgets_fail_before_admission(_daemon_client, guarded, field, value):
    args = {"capability_id": "fixture.check", "arguments": {}, "body_snapshot_hash": "fixture"}
    args[field] = value
    if guarded:
        raw = await request_guarded_action(
            ctx=None, title="Fixture", summary="Fixture", physical_effects=["none"], **args
        )
    else:
        raw = await request_action(**args)
    error = json.loads(raw)["error"]
    assert error["code"] == "INVALID_ARGUMENT"
    assert field in error["message"]
    assert _daemon_client.created_sessions == []
    assert _daemon_client.action is None


@pytest.mark.parametrize(
    ("snapshot", "mode", "expected"),
    [
        ("stale", "SHADOW", "ROBOT_PACK_BODY_SNAPSHOT_MISMATCH"),
        ("current", "SHADOW", "LIMO_NAVIGATION_CANCEL_PROTOCOL_REQUIRED"),
        ("current", "REAL", "REAL_EXECUTOR_UNAVAILABLE"),
    ],
)
async def test_harness_checks_daemon_pack_before_operator_interaction(
    _daemon_client, monkeypatch, tmp_path, snapshot, mode, expected
):
    from unittest.mock import Mock

    descriptor = {"supported_modes": [mode], "registered_modes": []}
    if mode == "SHADOW":
        descriptor["unavailable_modes"] = {
            "REAL": {"code": "LIMO_NAVIGATION_CANCEL_PROTOCOL_REQUIRED", "message": "Not qualified"}
        }
    inventory = {
        "body": {"configured": True, "instance_id": "limo", "body_snapshot_hash": "current"},
        "capabilities": {"limo.navigate_to_pose": descriptor},
    }
    read = Mock(return_value=inventory)
    monkeypatch.setattr(_daemon_client, "get_capability_inventory", read, raising=False)
    client = RuntimeClient(
        project_root=tmp_path,
        robot_id="limo",
        runtime_profile={},
        daemon_client=_daemon_client,
        tool_profile="harness",
    )
    set_client(client)
    interact = Mock(side_effect=AssertionError("unavailable action shown to operator"))
    monkeypatch.setattr("rosclaw.mcp.tools.InteractionCoordinator", interact)
    raw = await request_guarded_action(
        ctx=None,
        title="Fixture",
        summary="Fixture",
        physical_effects=["fixture"],
        capability_id="limo.navigate_to_pose",
        arguments={},
        body_snapshot_hash=snapshot,
    )
    assert json.loads(raw)["error"]["code"] == expected
    read.assert_called_once_with("all")
    interact.assert_not_called()
    assert not _daemon_client.created_sessions and _daemon_client.action is None
