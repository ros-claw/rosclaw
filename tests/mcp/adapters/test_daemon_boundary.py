"""MCP adapters must use rosclawd for every physical side effect."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from rosclaw.daemon.client import DaemonClientError, DaemonResponseLostError
from rosclaw.kernel import ActionEnvelope
from rosclaw.mcp.adapters.runtime_client import RuntimeClient
from rosclaw.mcp.schemas.common import MCPError


class _FakeDaemonClient:
    def __init__(self) -> None:
        self.actions: list[ActionEnvelope] = []
        self.stop_requests: list[tuple[str, str]] = []
        self.sessions: list[dict[str, Any]] = []
        self.closed_sessions: list[tuple[str, str]] = []
        self.supervision_state = "DISARMED"
        self.arm_reasons: list[str] = []
        self.disarm_reasons: list[str] = []
        self.permit_error: Exception | None = None
        self.proposals: dict[str, ActionEnvelope] = {}
        self.cancelled_proposals: list[str] = []
        self.tracked_action_leases: list[str] = []
        self.wait_error: Exception | None = None

    def get_runtime_status(self) -> dict[str, Any]:
        return {
            "running": True,
            "daemon_pid": 4242,
            "southbound_owner": "rosclawd",
            "hardware_actions_executed": 0,
            "supervision_state": self.supervision_state,
        }

    def arm_runtime(self, reason: str) -> dict[str, Any]:
        self.arm_reasons.append(reason)
        self.supervision_state = "ARMED"
        return {"supervision_state": self.supervision_state, "reason": reason}

    def disarm_runtime(self, reason: str) -> dict[str, Any]:
        self.disarm_reasons.append(reason)
        self.supervision_state = "DISARMED"
        return {"supervision_state": self.supervision_state, "reason": reason}

    def request_action(self, action: ActionEnvelope) -> dict[str, Any]:
        if isinstance(action, dict):
            action = ActionEnvelope.from_dict(action)
        self.actions.append(action)
        return {"action_id": action.action_id, "state": "QUEUED"}

    def issue_execution_permit(
        self,
        action: ActionEnvelope,
        *,
        principal_id: str,
        target_peer_uid: int,
        expires_in_sec: float,
        reason: str,
    ) -> dict[str, Any]:
        if self.permit_error is not None:
            raise self.permit_error
        payload = action.to_dict()
        payload["authorization"] = {
            "principal_id": principal_id,
            "approved": True,
            "approval_id": "permit-secret",
            "scopes": [action.capability_id],
        }
        return {"authorized_action": payload, "permit": {"permit_id": "permit-secret"}}

    def create_session(self, **kwargs: Any) -> dict[str, Any]:
        self.sessions.append(kwargs)
        return {"session_id": kwargs["session_id"], "state": "ACTIVE"}

    def create_operator_proposal(
        self,
        action: ActionEnvelope,
        *,
        display: dict[str, Any],
        ttl_sec: float,
    ) -> dict[str, Any]:
        request_id = f"proposal-{action.action_id}"
        self.proposals[request_id] = action
        self.sessions.append(
            {
                "session_id": action.session_id,
                "actor_id": action.actor_id,
                "agent_framework": action.agent_framework,
                "body_scope": [action.body_id],
                "capability_scope": [action.capability_id],
                "ttl_ms": int(ttl_sec * 1000),
            }
        )
        return {
            "proposal": {
                "request_id": request_id,
                "daemon_instance_id": "daemon_" + "a" * 32,
                "action_intent_hash": "bound-by-runtime-test",
                "display": display,
            }
        }

    def cancel_operator_proposal(self, request_id: str, *, expected_daemon_instance_id: str) -> dict[str, Any]:
        self.cancelled_proposals.append(request_id)
        return {"proposal": {"request_id": request_id, "state": "CANCELLED"}}

    async def confirm_mcp_form(self, params: dict[str, Any]) -> dict[str, Any]:
        action = self.proposals[params["request_id"]]
        armed_here = self.supervision_state != "ARMED"
        if armed_here:
            self.arm_reasons.append(f"Operator accepted proposal {params['request_id']}")
            self.supervision_state = "ARMED"
        if self.permit_error is not None:
            if armed_here:
                self.disarm_reasons.append(
                    f"Automatic rollback after proposal {params['request_id']} failed"
                )
                self.supervision_state = "DISARMED"
            return {"ok": False, "error": str(self.permit_error)}
        payload = action.to_dict()
        payload["authorization"] = {
            "principal_id": params["requested_principal"],
            "approved": True,
            "approval_id": "permit-secret",
            "scopes": [action.capability_id],
        }
        authorized = ActionEnvelope.from_dict(payload)
        self.actions.append(authorized)
        return {
            "ok": True,
            "approved": True,
            "action": {"action_id": action.action_id, "state": "QUEUED"},
        }

    def track_action_lease(self, action_id: str) -> dict[str, Any]:
        self.tracked_action_leases.append(action_id)
        return {"action_id": action_id, "state": "QUEUED"}

    def close_session(self, session_id: str, *, reason: str) -> dict[str, Any]:
        self.closed_sessions.append((session_id, reason))
        return {"session_id": session_id, "state": "CLOSED"}

    def wait_for_action(
        self, action_id: str, *, timeout_sec: float, expected_action_ref: str | None = None
    ) -> dict[str, Any]:
        if self.wait_error is not None:
            raise self.wait_error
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
        return {"action_id": action_id, "state": "QUEUED", "receipt": None}

    def cancel_action(self, action_id: str, *, expected_action_ref: str) -> dict[str, Any]:
        return {"action_id": action_id, "cancelled": True, "state": "CANCELLED"}

    def emergency_stop(self, reason: str, *, source: str) -> dict[str, Any]:
        self.stop_requests.append((reason, source))
        return {
            "reason": reason,
            "request_dispatched": True,
            "driver_acknowledged": True,
            "physical_stop_observed": False,
            "stopped": False,
            "final_status": "ACKNOWLEDGED",
            "execution_mode": "REAL",
            "trust_level": "UNVERIFIED",
            "usable_for_real_execution": False,
        }


@pytest.fixture
def client() -> tuple[RuntimeClient, _FakeDaemonClient]:
    daemon = _FakeDaemonClient()
    runtime_client = RuntimeClient(
        project_root=Path("/tmp/rosclaw-daemon-mcp"),
        robot_id="rh56-test",
        runtime_profile={},
        daemon_client=daemon,
        operator_confirm=daemon.confirm_mcp_form,
    )
    return runtime_client, daemon


async def test_emergency_stop_never_initializes_local_runtime(
    client: tuple[RuntimeClient, _FakeDaemonClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_client, daemon = client

    def forbidden_runtime(*args, **kwargs) -> None:
        raise AssertionError("physical MCP path attempted to initialize local Runtime")

    monkeypatch.setattr("rosclaw.core.runtime.Runtime.__init__", forbidden_runtime)

    result = await runtime_client.emergency_stop("operator halt")

    assert result["final_status"] == "ACKNOWLEDGED"
    assert daemon.stop_requests == [("operator halt", "mcp.emergency_stop")]


async def test_request_action_builds_unapproved_envelope_for_daemon(
    client: tuple[RuntimeClient, _FakeDaemonClient],
) -> None:
    runtime_client, daemon = client

    result = await runtime_client.request_action(
        capability_id="rh56.finger.move",
        arguments={"finger": "index", "delta_raw": 20},
        execution_mode="REAL",
        body_snapshot_hash="sha256:body",
        principal_id="operator-1",
        approval_id="permit-1",
        wait_timeout_sec=2.0,
    )

    assert result["receipt"]["final_state"] == "BLOCKED"
    assert len(daemon.actions) == 1
    action = daemon.actions[0]
    assert action.body_id == "rh56-test"
    assert action.authorization.approved is False
    assert action.authorization.approval_id == "permit-1"
    assert daemon.sessions[-1]["session_id"] == action.session_id
    assert action.session_id == action.action_id
    assert daemon.closed_sessions == [(action.session_id, "action_finished")]


async def test_request_action_preserves_operator_proposal_deadline(
    client: tuple[RuntimeClient, _FakeDaemonClient],
) -> None:
    runtime_client, daemon = client

    await runtime_client.request_action(
        capability_id="limo.set_initial_pose",
        arguments={"schema_version": "limo.initial-pose.v1"},
        execution_mode="REAL",
        body_snapshot_hash="sha256:body",
        deadline_at="2030-01-02T03:04:05Z",
        wait_timeout_sec=0.0,
    )

    assert daemon.actions[0].to_dict()["deadline_at"] == "2030-01-02T03:04:05Z"


async def test_default_shadow_sessions_are_unique_and_scoped_per_action(
    client: tuple[RuntimeClient, _FakeDaemonClient],
) -> None:
    runtime_client, daemon = client

    for capability_id in ("limo.play_tone", "limo.set_initial_pose"):
        await runtime_client.request_action(
            capability_id=capability_id,
            arguments={"schema_version": "test.v1"},
            execution_mode="SHADOW",
            body_snapshot_hash="sha256:body",
            wait_timeout_sec=0.0,
        )

    assert len({action.session_id for action in daemon.actions}) == 2
    assert all(action.session_id == action.action_id for action in daemon.actions)
    assert [session["capability_scope"] for session in daemon.sessions] == [
        ["limo.play_tone"],
        ["limo.set_initial_pose"],
    ]


async def test_interactive_confirmation_injects_permit_without_exposing_it(
    client: tuple[RuntimeClient, _FakeDaemonClient],
) -> None:
    runtime_client, daemon = client
    prepared = runtime_client.prepare_operator_action(
        capability_id="limo.set_initial_pose",
        arguments={"target_pose": {"frame_id": "map", "x": 0.75, "y": -1.25}},
        body_snapshot_hash="sha256:body",
        action_id="action-interactive",
        deadline_at="2030-01-02T03:04:05Z",
        display={"summary": "Set LIMO initial pose"},
    )

    result = await runtime_client.confirm_operator_action(
        prepared,
        principal_id="operator-1",
        confirmation={
            "accepted": True,
            "action_intent_hash": prepared.approval_request["action_intent_hash"],
        },
        wait_timeout_sec=0.0,
    )

    assert result["operator_confirmation"]["permit_injected"] is True
    assert result["operator_confirmation"]["permit_exposed"] is False
    assert result["operator_confirmation"]["supervision_armed"] is True
    assert result["operator_confirmation"]["separate_arm_required"] is False
    assert result["operator_confirmation"]["session_closed"] is False
    assert "permit" not in result
    assert "permit-secret" not in str(result)
    assert daemon.actions[-1].authorization.approved is True
    assert daemon.sessions[-1]["session_id"] == "action-interactive"
    assert daemon.tracked_action_leases == ["action-interactive"]
    assert daemon.arm_reasons == ["Operator accepted proposal proposal-action-interactive"]
    assert daemon.closed_sessions == []


async def test_interactive_confirmation_closes_terminal_action_session(
    client: tuple[RuntimeClient, _FakeDaemonClient],
) -> None:
    runtime_client, daemon = client
    prepared = runtime_client.prepare_operator_action(
        capability_id="limo.play_tone",
        arguments={"frequency_hz": 660, "duration_sec": 0.8},
        body_snapshot_hash="sha256:body",
        action_id="action-terminal",
        deadline_at="2030-01-02T03:04:05Z",
    )

    result = await runtime_client.confirm_operator_action(
        prepared,
        principal_id="operator-1",
        confirmation={
            "accepted": True,
            "action_intent_hash": prepared.approval_request["action_intent_hash"],
        },
        wait_timeout_sec=2.0,
    )

    assert result["state"] == "FINISHED"
    assert result["operator_confirmation"]["session_closed"] is True
    assert result["operator_confirmation"]["session_cleanup_error"] is None
    assert daemon.closed_sessions == [("action-terminal", "confirmed_action_finished")]


async def test_interactive_confirmation_returns_live_ticket_on_bounded_wait_timeout(
    client: tuple[RuntimeClient, _FakeDaemonClient],
) -> None:
    runtime_client, daemon = client
    daemon.wait_error = DaemonClientError(
        "ACTION_WAIT_TIMEOUT",
        "The accepted speech action is still running.",
    )
    prepared = runtime_client.prepare_operator_action(
        capability_id="limo.speak_text",
        arguments={"text": "Inspection still running"},
        body_snapshot_hash="sha256:body",
        action_id="action-long-speech",
        deadline_at="2030-01-02T03:04:05Z",
    )

    result = await runtime_client.confirm_operator_action(
        prepared,
        principal_id="operator-1",
        confirmation={
            "accepted": True,
            "action_intent_hash": prepared.approval_request["action_intent_hash"],
        },
        wait_timeout_sec=0.1,
    )

    assert result["state"] == "QUEUED"
    assert result["operator_confirmation"]["session_closed"] is False
    assert daemon.tracked_action_leases == ["action-long-speech"]
    assert daemon.cancelled_proposals == []
    assert daemon.closed_sessions == []


async def test_interactive_confirmation_does_not_rearm_armed_generation(
    client: tuple[RuntimeClient, _FakeDaemonClient],
) -> None:
    runtime_client, daemon = client
    daemon.supervision_state = "ARMED"
    prepared = runtime_client.prepare_operator_action(
        capability_id="limo.play_tone",
        arguments={"frequency_hz": 660, "duration_sec": 0.6},
        body_snapshot_hash="sha256:body",
        action_id="action-already-armed",
        deadline_at="2030-01-02T03:04:05Z",
    )

    result = await runtime_client.confirm_operator_action(
        prepared,
        principal_id="operator-1",
        confirmation={
            "accepted": True,
            "action_intent_hash": prepared.approval_request["action_intent_hash"],
        },
        wait_timeout_sec=0.0,
    )

    assert result["operator_confirmation"]["supervision_armed"] is False
    assert result["operator_confirmation"]["separate_arm_required"] is False
    assert daemon.arm_reasons == []


async def test_interactive_confirmation_rolls_back_just_in_time_arm_on_failure(
    client: tuple[RuntimeClient, _FakeDaemonClient],
) -> None:
    runtime_client, daemon = client
    daemon.permit_error = RuntimeError("permit broker unavailable")
    prepared = runtime_client.prepare_operator_action(
        capability_id="limo.play_tone",
        arguments={"frequency_hz": 660, "duration_sec": 0.6},
        body_snapshot_hash="sha256:body",
        action_id="action-arm-rollback",
        deadline_at="2030-01-02T03:04:05Z",
    )

    with pytest.raises(MCPError, match="permit broker unavailable"):
        await runtime_client.confirm_operator_action(
            prepared,
            principal_id="operator-1",
            confirmation={
                "accepted": True,
                "action_intent_hash": prepared.approval_request["action_intent_hash"],
            },
            wait_timeout_sec=0.0,
        )

    assert daemon.supervision_state == "DISARMED"
    assert len(daemon.arm_reasons) == 1
    assert daemon.disarm_reasons == [
        "Automatic rollback after proposal proposal-action-arm-rollback failed"
    ]
    assert daemon.actions == []


async def test_interactive_confirmation_rejects_mismatched_intent(
    client: tuple[RuntimeClient, _FakeDaemonClient],
) -> None:
    runtime_client, daemon = client
    prepared = runtime_client.prepare_operator_action(
        capability_id="limo.set_initial_pose",
        arguments={"target_pose": {"frame_id": "map", "x": 0.75, "y": -1.25}},
        body_snapshot_hash="sha256:body",
        action_id="action-interactive-mismatch",
        deadline_at="2030-01-02T03:04:05Z",
    )

    with pytest.raises(MCPError, match="did not match the exact action"):
        await runtime_client.confirm_operator_action(
            prepared,
            principal_id="operator-1",
            confirmation={"accepted": True, "action_intent_hash": "sha256:wrong"},
        )

    assert daemon.actions == []
    assert daemon.arm_reasons == []


async def test_snapshot_binding_revalidates_the_displayed_intent_before_broker_call(client) -> None:
    runtime_client, daemon = client
    prepared = runtime_client.prepare_operator_action(
        capability_id="lab.slide", arguments={"target_m": 0.1}, body_snapshot_hash="a" * 64
    )
    prepared.action.arguments["target_m"] = 0.2
    with pytest.raises(MCPError) as error:
        await runtime_client.confirm_operator_action(
            prepared, principal_id="operator-1",
            confirmation={
                "accepted": True,
                "action_intent_hash": prepared.approval_request["action_intent_hash"],
            },
        )
    assert error.value.code == "OPERATOR_CONFIRMATION_INVALID"
    assert not daemon.proposals and not daemon.actions


async def test_runtime_status_and_cancel_are_daemon_calls(
    client: tuple[RuntimeClient, _FakeDaemonClient],
) -> None:
    runtime_client, _daemon = client

    status = await runtime_client.get_runtime_status()
    cancelled = await runtime_client.cancel_action("action-1", expected_action_ref="ref_" + "a" * 32)

    assert status["southbound_owner"] == "rosclawd"
    assert cancelled["cancelled"] is True


@pytest.mark.parametrize("received", [None, "a" * 64])
def test_receipt_digest_cannot_silently_fall_back_to_same_id(monkeypatch, received):
    from rosclaw.daemon.client import DaemonClient, DaemonRequestError

    client = DaemonClient()
    reply = {"action_id": "one", "receipt": {"action_id": "one"}}
    if received:
        reply["receipt_fact_sha256"] = received
    monkeypatch.setattr(client, "call", lambda *args: reply)
    with pytest.raises(DaemonRequestError) as error:
        client.get_execution_receipt("one", expected_fact_sha256="b" * 64)
    assert error.value.code == ("RECEIPT_FACT_MISMATCH" if received else "RECEIPT_FACT_UNAVAILABLE")
    assert "receipt" not in error.value.details


def test_invalid_fact_digest_rejected_before_lookup(monkeypatch):
    from rosclaw.daemon.client import DaemonClient, DaemonRequestError

    client = DaemonClient()
    monkeypatch.setattr(client, "call", lambda *args: pytest.fail("unexpected lookup"))
    for digest in (123, "", "b" * 63, "G" * 64):
        with pytest.raises(DaemonRequestError) as error:
            client.get_execution_receipt("one", expected_fact_sha256=digest)
        assert error.value.code == "INVALID_FACT_DIGEST"


@pytest.mark.parametrize("fault", ["receipt", "lost", "wrong_id", "wrong_hash"])
async def test_admitted_confirmation_preserves_original_identity_on_status_failures(
    client, monkeypatch, fault
):
    from rosclaw.daemon.client import DaemonResponseLostError

    runtime_client, daemon = client
    prepared = runtime_client.prepare_operator_action(
        capability_id="limo.play_tone",
        arguments={"frequency_hz": 660, "duration_sec": 0.6},
        body_snapshot_hash="sha256:body",
        action_id="action-admitted",
        deadline_at="2030-01-02T03:04:05Z",
    )
    reads = []

    def read(action_id):
        reads.append(action_id)
        if fault == "lost":
            raise DaemonResponseLostError("TRUNCATED_FRAME", "secret")
        if fault == "wrong_id":
            return {"action_id": "different", "state": "QUEUED"}
        if fault == "wrong_hash":
            return {"action_id": action_id, "action_intent_hash": "different", "state": "QUEUED"}
        return {"action_id": action_id, "state": "RUNNING"}

    monkeypatch.setattr(daemon, "get_action_status", read)
    daemon.wait_error = DaemonResponseLostError("TRUNCATED_FRAME", "lost after admission")
    confirmation = runtime_client.confirm_operator_action(
        prepared,
        principal_id="operator-1",
        confirmation={
            "accepted": True,
            "action_intent_hash": prepared.approval_request["action_intent_hash"],
        },
    )
    if fault == "receipt":
        ticket = await confirmation
        assert ticket["action_id"] == "action-admitted"
        assert ticket["state"] == "RUNNING"
    else:
        with pytest.raises(MCPError) as raised:
            await confirmation
        assert raised.value.code == "OUTCOME_UNKNOWN"
        assert raised.value.details["request_id"] == "proposal-action-admitted"
        assert raised.value.details["action_id"] == "action-admitted"
    assert reads == ["action-admitted"]
    assert len(daemon.actions) == 1
    assert daemon.cancelled_proposals == []
    assert daemon.closed_sessions == []


async def test_harness_results_hide_private_fields_across_action_and_approval_reads(
    client, monkeypatch
):
    runtime_client, daemon = client
    runtime_client._tool_profile = "harness"
    public = {"action_id": "action-a", "state": "RUNNING", "body_snapshot_hash": "sha256:body"}
    private = {
        "session_id": "secret",
        "action_intent_hash": "secret",
        "permit_id": "secret",
        "daemon_peer": {"uid": "secret"},
        "errors": [{"authenticated_peer": {"uid": "secret"}}],
        "decision_receipt": {"signature": "secret"},
        "operator_confirmation": {"text": "secret"},
    }
    raw = {**public, **private}
    monkeypatch.setattr(daemon, "emergency_stop", lambda *_, **kw: raw)
    for method in (
        "get_action_status",
        "cancel_action",
        "get_operator_proposal",
        "cancel_operator_proposal",
    ):
        monkeypatch.setattr(daemon, method, lambda _, **kw: raw, raising=False)
    monkeypatch.setattr(daemon, "list_active_actions", lambda _: {"actions": [raw]}, raising=False)
    monkeypatch.setattr(
        daemon, "get_execution_receipt", lambda *_, **kw: {"receipt": raw}, raising=False
    )
    for result in (
        await runtime_client.emergency_stop("stop"),
        await runtime_client.get_action_status("action-a"),
        await runtime_client.get_action_status(active_for_body="rh56-test"),
        await runtime_client.get_approval_status("proposal-a"),
        await runtime_client.cancel_action("action-a", expected_action_ref="ref_" + "a" * 32),
        await runtime_client.cancel_approval("proposal-a", expected_daemon_instance_id="daemon_" + "a" * 32),
        await runtime_client.read_execution_receipt("action-a"),
    ):
        assert "secret" not in str(result)
        assert "action-a" in str(result)
        assert "sha256:body" in str(result)
    assert raw["session_id"] == "secret"


async def test_harness_unknown_submission_exposes_only_the_original_lookup_key(client, monkeypatch):
    runtime_client, daemon = client
    runtime_client._tool_profile = "harness"

    def lost(_, *, expected_action_ref):
        raise DaemonClientError(
            "OUTCOME_UNKNOWN",
            "private-path",
            details={
                "action_id": "other-id",
                "session_id": "private-path",
                "dispatch_state": "UNKNOWN",
                "nested": "private-path",
            },
        )

    monkeypatch.setattr(daemon, "cancel_action", lost)
    with pytest.raises(MCPError) as failure:
        await runtime_client.cancel_action("action-1", expected_action_ref="ref_" + "a" * 32)
    envelope = failure.value.to_envelope()
    assert failure.value.code == "OUTCOME_UNKNOWN"
    assert failure.value.details["action_id"] == "action-1"
    assert failure.value.details["dispatch_state"] == "UNKNOWN"
    assert "private-path" not in str(envelope)


@pytest.mark.parametrize(
    "lost",
    [
        TimeoutError("reply lost"),
        DaemonResponseLostError("DAEMON_UNAVAILABLE", "decision response lost"),
        DaemonClientError("TRUNCATED_FRAME", "incomplete response"),
    ],
)
async def test_unknown_decision_never_cancels_a_possibly_admitted_proposal(
    client, monkeypatch, lost
):
    runtime_client, daemon = client
    prepared = runtime_client.prepare_operator_action(
        capability_id="limo.play_tone",
        arguments={"frequency_hz": 660, "duration_sec": 0.6},
        body_snapshot_hash="sha256:body",
        action_id="action-unknown",
        deadline_at="2030-01-02T03:04:05Z",
    )

    async def confirm(params):
        await daemon.confirm_mcp_form(params)
        raise lost

    def cannot_read(request_id):
        raise DaemonClientError("UNAVAILABLE", "not available")

    runtime_client._operator_confirm = confirm
    monkeypatch.setattr(daemon, "get_operator_proposal", cannot_read, raising=False)
    with pytest.raises(MCPError) as failure:
        await runtime_client.confirm_operator_action(
            prepared,
            principal_id="operator-1",
            confirmation={
                "accepted": True,
                "action_intent_hash": prepared.approval_request["action_intent_hash"],
            },
        )
    assert failure.value.code == "OPERATOR_DECISION_UNKNOWN"
    assert failure.value.details["action_id"] == "action-unknown"
    assert len(daemon.actions) == 1
    assert daemon.cancelled_proposals == []
    assert daemon.closed_sessions == []


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "repeat",
        "other_body",
        "same_id_other_receipt",
        "missing_capture_fields",
        "wrong_measurement_type",
        "wrong_frame",
        "other_action",
        "other_scope",
        "incomplete",
        "other_capability",
        "failed",
        "wrong_domain",
        "not_camera",
    ],
)
async def test_harness_rgbd_recheck_bound_to_original_receipt(client, monkeypatch, fault):
    from rosclaw.contracts.common import fact_digest

    facade, daemon = client
    facade._tool_profile = "harness"
    hashes = {"color": "sha256:" + "0" * 64, "depth": "sha256:" + "1" * 64}
    files = {"color": "file:///frame/color.png", "depth": "file:///frame/depth.png"}
    frame = {
        "kind": "rgbd_capture",
        "artifact_hashes": hashes,
        "artifacts": files,
        "metrics": {"width": 640, "height": 480, "aligned": True},
        "captured_at": "2026-01-02T00:00:00Z",
    }
    receipt = {
        "action_id": "original",
        "body_id": "cam",
        "capability_id": "camera.capture_rgbd",
        "final_state": "COMPLETED",
        "execution_mode": "REAL",
        "verified": True,
        "observations": [frame],
        "evidence_level": "PHYSICALLY_OBSERVED",
        "evidence_domain": "HARDWARE",
    }
    if fault == "missing_capture_fields":
        del frame["metrics"]
    if fault == "failed":
        receipt["final_state"] = "FAILED"
    if fault == "wrong_domain":
        receipt["evidence_domain"] = "REPLAY"
    if fault == "not_camera":
        receipt["capability_id"] = "arm.move"
    calls = []

    def original(ref, *, expected_fact_sha256=None):
        calls.append(ref)
        assert expected_fact_sha256 == "e" * 64
        if fault == "other_scope":
            raise DaemonClientError("RECEIPT_FACT_MISMATCH", "wrong")
        return {"receipt": receipt, "receipt_fact_sha256": expected_fact_sha256}

    def check(ref, body):
        calls.append((ref, body))
        answer = {
            **frame,
            "action_id": ref,
            "body_id": body,
            "verified": True,
            "capability_id": "camera.capture_rgbd",
            "daemon_peer": {"uid": 1},
            "evidence_level": "PHYSICALLY_OBSERVED",
            "receipt_sha256": fact_digest(receipt),
        }
        if fault == "other_body":
            answer["body_id"] = "different"
        if fault == "other_action":
            answer["action_id"] = "other"
        if fault == "other_capability":
            answer["capability_id"] = "camera.other"
        if fault == "wrong_measurement_type":
            answer["metrics"] = {**answer["metrics"],"aligned":1}
        if fault == "wrong_frame":
            answer["artifact_hashes"] = {**hashes, "depth": "sha256:" + "c" * 64}
        if fault == "same_id_other_receipt":
            answer["receipt_sha256"] = fact_digest({**receipt, "trace_id": "other"})
        if fault == "incomplete":
            del answer["verified"]
        return answer

    monkeypatch.setattr(daemon, "get_execution_receipt", original, raising=False)
    monkeypatch.setattr(daemon, "verify_rgbd", check, raising=False)

    async def read():
        return await facade.read_execution_receipt(
            "original", expected_fact_sha256="e" * 64, verify_rgbd=True
        )

    if fault in ("none", "repeat"):
        first = await read()
        assert first["rgbd_verification"]["artifact_hashes"] == hashes
        assert "daemon_peer" not in first["rgbd_verification"]
        assert "rgbd_verification" not in first["receipt"]
        if fault == "repeat":
            assert await read() == first
        assert calls == ["original", ("original", "cam")] * (2 if fault == "repeat" else 1)
    else:
        with pytest.raises(MCPError) as fail:
            await read()
        if fault == "other_scope":
            assert fail.value.code == "RECEIPT_FACT_MISMATCH" and calls == ["original"]
        elif fault in ("failed", "wrong_domain", "not_camera", "missing_capture_fields"):
            assert fail.value.code == "RGBD_NOT_BOUND" and calls == ["original"]
        else:
            assert fail.value.code == "RGBD_EVIDENCE_MISMATCH"


@pytest.mark.parametrize("defer", [False, True])
@pytest.mark.parametrize("change", [
    "id", "session", "deadline", "card_deadline", "card", "both_hashes", "malformed",
])
async def test_mutated_review_is_rejected_before_raising_a_proposal(client, change, defer):
    from rosclaw.kernel.contracts import action_intent_hash

    facade, daemon = client
    prepared = facade.prepare_operator_action(
        capability_id="lab.slide", arguments={"target_m": 1}, body_snapshot_hash="a" * 64,
        action_id="shown", display={"parameters": {"target_m": 1}},
    )
    card = prepared.approval_request
    if change == "id":
        prepared.action.action_id = "changed"
    elif change == "session":
        prepared.action.session_id = "changed"
    elif change == "deadline":
        prepared.action.deadline_at = None
    elif change == "card_deadline":
        from dataclasses import replace

        # Even a freshly bound pair must agree on the deadline shown for review.
        card = {**card, "deadline_at": None}
        prepared = replace(prepared, approval_request=card)
    elif change == "card":
        card["display"]["parameters"]["target_m"] = True
    elif change == "both_hashes":
        prepared.action.arguments["target_m"] = 2
        card["action_intent_hash"] = action_intent_hash(prepared.action)
    else:
        prepared.action.arguments["target_m"] = float("nan")

    with pytest.raises(MCPError) as error:
        if defer:
            await facade.defer_operator_action(prepared)
        else:
            await facade.confirm_operator_action(
                prepared, principal_id="op", confirmation={"accepted": True, **card}
            )
    expected = "OPERATOR_PROPOSAL_INTENT_MISMATCH" if defer else "OPERATOR_CONFIRMATION_INVALID"
    assert error.value.code == expected
    assert not daemon.proposals and not daemon.sessions and not daemon.actions


@pytest.mark.parametrize("form", [False, True])
@pytest.mark.parametrize("change", ["id", "card", "copy"])
async def test_coordinator_checks_the_review_card_before_display_or_deferral(client, form, change):
    from copy import deepcopy

    from rosclaw.interaction import InteractionClient, InteractionCoordinator
    from tests.interaction.test_coordinator import FakeContext

    facade, daemon = client

    def prepare(key):
        return facade.prepare_operator_action(
            capability_id="lab.slide", arguments={"target_m": 1}, body_snapshot_hash="a" * 64,
            action_id=key, deadline_at="2030-01-02T03:04:05Z",
            display={"title": "Slide", "parameters": {"target_m": 1}},
        )

    original = prepare("shown")
    to_submit = prepare("different") if change == "id" else original
    card = deepcopy(original.approval_request)
    if change == "card":
        card["display"]["parameters"]["target_m"] = True
    assert card["action_intent_hash"] == to_submit.approval_request["action_intent_hash"]
    ctx = FakeContext(form=form)
    result = await InteractionCoordinator(InteractionClient(facade)).complete_prepared(
        ctx, prepared_action=to_submit, approval_request=card,
    )
    if change == "copy":
        assert list(daemon.proposals) == ["proposal-shown"]
        assert len(ctx.messages) == len(daemon.actions) == int(form)
        if form:
            assert "shown" in ctx.messages[0]
    else:
        assert not ctx.messages and not daemon.proposals and not daemon.actions
        assert result["command_dispatched"] is False
        assert result["error_code"] == "OPERATOR_PROPOSAL_INTENT_MISMATCH"


@pytest.mark.parametrize("deadline", [None, "2031-01-02T03:04:05Z"])
async def test_confirmation_cannot_contradict_the_bound_deadline(client, deadline):
    facade, daemon = client
    prepared = facade.prepare_operator_action(
        capability_id="lab.slide", arguments={"target_m": 1}, body_snapshot_hash="a" * 64,
        deadline_at="2030-01-02T03:04:05Z",
    )
    with pytest.raises(MCPError) as error:
        await facade.confirm_operator_action(
            prepared, principal_id="op",
            confirmation={"accepted": True, **prepared.approval_request, "deadline_at": deadline},
        )
    assert error.value.code == "OPERATOR_CONFIRMATION_INVALID"
    assert not daemon.proposals and not daemon.sessions and not daemon.actions


async def test_direct_confirmation_cannot_name_another_action_with_the_same_intent(client):
    facade, daemon = client
    prepared = facade.prepare_operator_action(
        capability_id="lab.slide", arguments={"target_m": 1}, body_snapshot_hash="a" * 64,
        action_id="shown",
    )
    with pytest.raises(MCPError) as error:
        await facade.confirm_operator_action(
            prepared, principal_id="op",
            confirmation={"accepted": True, **prepared.approval_request, "action_id": "other"},
        )
    assert error.value.code == "OPERATOR_CONFIRMATION_INVALID"
    assert not daemon.proposals and not daemon.actions


async def test_deferred_display_cannot_replace_the_prepared_parameters(client):
    facade, daemon = client
    prepared = facade.prepare_operator_action(
        capability_id="lab.slide", arguments={"target_m": 1}, body_snapshot_hash="a" * 64,
        display={"parameters": {"target_m": 1}},
    )
    with pytest.raises(MCPError) as error:
        await facade.defer_operator_action(prepared, display={"parameters": {"target_m": True}})
    assert error.value.code == "OPERATOR_PROPOSAL_INTENT_MISMATCH"
    assert not daemon.proposals and not daemon.actions
