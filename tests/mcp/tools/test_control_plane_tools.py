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

    def wait_for_action(
        self, action_id: str, *, timeout_sec: float, expected_action_ref: str | None = None
    ) -> dict[str, Any]:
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

    def get_operator_proposal(
        self, request_id: str, *, expected_daemon_instance_id: str | None = None
    ) -> dict[str, Any]:
        return {
            "proposal": {"request_id": request_id, "state": "CREATED"},
            "permit_exposed": False,
        }

    def cancel_operator_proposal(
        self, request_id: str, *, expected_daemon_instance_id: str
    ) -> dict[str, Any]:
        assert expected_daemon_instance_id == "daemon_" + "a" * 32
        return {
            "proposal": {"request_id": request_id, "state": "CANCELLED"},
            "command_dispatched": False,
            "permit_exposed": False,
        }

    def cancel_action(self, action_id: str, *, expected_action_ref: str) -> dict[str, Any]:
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
    [
        {},
        {"active_for_body": " "},
        {"action_id": "id", "active_for_body": "rh56-test"},
        {"expected_action_ref": "ref_" + "a" * 32, "active_for_body": "rh56-test"},
    ],
)
async def test_active_handoff_needs_exactly_one_selector(params) -> None:
    envelope = json.loads(await get_action_status(**params))
    assert not envelope["ok"] and envelope["error"]["code"] == "INVALID_ARGUMENT"


async def test_action_status_and_cancel_are_bounded_daemon_calls() -> None:
    status = _payload(await get_action_status(action_id="action-tool-test"))
    cancelled = _payload(await cancel_action(action_id="action-tool-test", expected_action_ref="ref_" + "a" * 32))

    assert status["state"] == "FINISHED"
    assert cancelled["cancelled"] is False


async def test_approval_status_and_cancel_never_expose_operator_material() -> None:
    status = _payload(await get_approval_status(request_id="proposal-tool-test"))
    cancelled = _payload(await cancel_approval(
        request_id="proposal-tool-test", expected_daemon_instance_id="daemon_" + "a" * 32
    ))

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

    descriptor = {
        "supported_modes": [mode],
        "registered_modes": [],
        "input_schema": {"type": "object", "additionalProperties": False},
        "required_evidence": "TASK_VERIFIED",
    }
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


@pytest.fixture
def pack_client(tmp_path, monkeypatch, _daemon_client):
    inventory = {
        "schema_version": "rosclaw.capability_inventory.v1",
        "inventory_owner": "rosclawd",
        "daemon_instance_id": "daemon_lab",
        "body": {"configured": True, "instance_id": "lab", "body_snapshot_hash": "a" * 64},
        "capabilities": {
            "lab.slide": {
                "supported_modes": ["SHADOW", "REAL"],
                "registered_modes": ["SHADOW", "REAL"],
                "input_schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "target_m": {"type": "number"},
                        "profile": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {"limit": {"type": "number"}},
                        },
                        "config": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "api_token": {"type": "string"},
                                "goal": {"type": "string"},
                            },
                        },
                    },
                },
                "required_evidence": "TASK_VERIFIED",
            }
        },
    }
    monkeypatch.setattr(
        _daemon_client, "get_capability_inventory", lambda status: inventory, raising=False
    )
    client = RuntimeClient(
        project_root=tmp_path,
        robot_id="fallback",
        runtime_profile={},
        daemon_client=_daemon_client,
        tool_profile="harness",
    )
    set_client(client)
    return inventory


async def test_snapshot_binding_can_resolve_shadow_before_creating_session(pack_client, _daemon_client):
    data = _payload(await request_action(
        capability_id="lab.slide", arguments={"target_m": 0.1}, body_id="lab", wait_timeout_sec=0,
    ))
    assert data["state"] == "QUEUED"
    action = _daemon_client.action
    assert action.body_snapshot_hash == "a" * 64 and action.body_id == "lab"
    assert _daemon_client.created_sessions == [action.action_id]


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize(
    "case,code",
    [
        ("missing", "BODY_SNAPSHOT_REQUIRED"),
        ("standalone", "BODY_SNAPSHOT_REQUIRED"),
        ("invalid", "BODY_SNAPSHOT_REQUIRED"),
        ("no_owner", "BODY_SNAPSHOT_REQUIRED"),
        ("different", "ROBOT_PACK_BODY_MISMATCH"),
        ("stale", "ROBOT_PACK_BODY_SNAPSHOT_MISMATCH"),
        ("unsupported", "ROBOT_PACK_CAPABILITY_MISMATCH"),
    ],
)
async def test_snapshot_binding_fails_closed_before_admission(
    pack_client, _daemon_client, monkeypatch, case, code, guarded
):
    def never(*args):
        pytest.fail("unbound action was shown to an operator")

    monkeypatch.setattr("rosclaw.mcp.tools.InteractionCoordinator", never)
    options = {"body_id": "lab", "capability_id": "lab.slide", "arguments": {}}
    if case == "missing":
        options.pop("body_id")
    if case == "different":
        options["body_id"] = "LAB"
    if case == "standalone":
        pack_client["body"]["configured"] = False
    if case == "invalid":
        pack_client["body"]["body_snapshot_hash"] = "missing"
    if case == "no_owner":
        pack_client.pop("inventory_owner")
    if case == "stale":
        options["body_snapshot_hash"] = "b" * 64
    if case == "unsupported":
        options["capability_id"] = "missing"
    if guarded:
        raw = await request_guarded_action(
            ctx=None, title="Lab", summary="Lab", physical_effects=["slide"], **options
        )
    else:
        raw = await request_action(**options)
    result = json.loads(raw)
    assert result.get("error", {}).get("code") == code
    assert not _daemon_client.created_sessions and _daemon_client.action is None


async def test_snapshot_binding_is_immutable_and_visible_before_confirmation(
    pack_client, _daemon_client, monkeypatch
):
    from rosclaw.interaction.schemas import ActionDisplay
    from rosclaw.kernel.contracts import action_intent_hash

    prepared = []

    async def inspect_proposal(_coordinator, ctx, *, prepared_action, approval_request, **kwargs):
        prepared.append(prepared_action)
        return {"ok": False, "command_dispatched": False}

    monkeypatch.setattr(
        "rosclaw.mcp.tools.InteractionCoordinator.complete_prepared", inspect_proposal
    )
    args = {"target_m": 0.125, "profile": {"limit": 0.25}}
    result = _payload(await request_guarded_action(
        ctx=None, title="Lab", summary="Lab", physical_effects=["slide"],
        body_id="lab", capability_id="lab.slide", arguments=args,
    ))
    assert result["command_dispatched"] is False and _daemon_client.action is None
    (item,) = prepared
    assert item.action.body_snapshot_hash == "a" * 64
    assert item.approval_request["action_intent_hash"] == action_intent_hash(item.action)
    display = item.approval_request["display"]
    assert display["parameters"] == args
    text = ActionDisplay.from_legacy(display).render_text()
    for field in ("a" * 64, "lab.slide", "0.125", "0.25", "TASK_VERIFIED", "REAL", "STOP_ON_CLIENT_LOSS"):
        assert field in text
    assert item.action.to_dict()["deadline_at"] in text
    args["profile"]["limit"] = 0.4
    assert item.action.arguments["profile"]["limit"] == 0.25
    assert display["parameters"]["profile"]["limit"] == 0.25


@pytest.mark.parametrize("bad", [{"api_token": "private-sample"}, {"goal": "x" * 32768}])
async def test_snapshot_binding_rejects_private_or_unrenderable_card(
    pack_client, _daemon_client, monkeypatch, bad
):
    def never(*args):
        pytest.fail("invalid approval card reached interactive confirmation")

    monkeypatch.setattr("rosclaw.mcp.tools.InteractionCoordinator", never)
    raw = await request_guarded_action(
        ctx=None, title="Lab", summary="Lab", physical_effects=["slide"],
        body_id="lab", capability_id="lab.slide", arguments={"config": bad},
        body_snapshot_hash="a" * 64,
    )
    assert json.loads(raw)["error"]["code"] == "INVALID_PROPOSAL_DISPLAY"
    assert "private-sample" not in raw
    assert not _daemon_client.created_sessions and _daemon_client.action is None


@pytest.mark.parametrize("guarded", [True, False])
@pytest.mark.parametrize(
    "options,code",
    [
        ({"arguments": {"target_m": True}}, "ROBOT_PACK_ARGUMENTS_INVALID"),
        ({"arguments": {"target_m": 0.21}}, "ROBOT_PACK_ARGUMENTS_INVALID"),
        (
            {"arguments": {"target_m": 0.1, "other": "private-value"}},
            "ROBOT_PACK_ARGUMENTS_INVALID",
        ),
        ({"arguments": {}}, "ROBOT_PACK_ARGUMENTS_INVALID"),
        ({"required_evidence": "DRIVER_CONFIRMED"}, "ROBOT_PACK_EVIDENCE_MISMATCH"),
        ({"required_evidence": "TASK_VERIFIED"}, "ROBOT_PACK_EVIDENCE_MISMATCH"),
    ],
)
async def test_pack_schema_blocks_before_session_and_consent(
    pack_client, _daemon_client, monkeypatch, guarded, options, code
):
    def never(*args):
        pytest.fail("Invalid intent reached human approval")

    monkeypatch.setattr("rosclaw.mcp.tools.InteractionCoordinator", never)
    descriptor = pack_client["capabilities"]["lab.slide"]
    descriptor.update(
        required_evidence="PHYSICALLY_OBSERVED",
        input_schema={
            "type": "object",
            "properties": {"target_m": {"type": "number", "maximum": 0.2}},
            "required": ["target_m"],
            "additionalProperties": False,
        },
    )
    args = {
        "body_id": "lab",
        "capability_id": "lab.slide",
        "arguments": {"target_m": 0.1},
        "required_evidence": "PHYSICALLY_OBSERVED",
        **options,
    }
    if guarded:
        raw = await request_guarded_action(
            ctx=None, title="slide", summary="move", physical_effects=["slide"], **args
        )
    else:
        raw = await request_action(**args, wait_timeout_sec=0)
    error = json.loads(raw)["error"]
    assert error["code"] == code
    assert "private-value" not in raw
    if "EVIDENCE" in code:
        assert "PHYSICALLY_OBSERVED" in error["message"]
    assert not _daemon_client.created_sessions and _daemon_client.action is None
