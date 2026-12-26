"""Protocol tests for the ROSClaw interaction coordinator."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from rosclaw.interaction import InteractionClient, InteractionCoordinator
from rosclaw.interaction.capability_detection import detect_interaction_capabilities


class FakeBackend:
    def __init__(self) -> None:
        self.confirmed = 0
        self.cancelled: list[str] = []

    async def confirm_operator_action(self, prepared: Any, **kwargs: Any) -> dict[str, Any]:
        self.confirmed += 1
        assert kwargs["principal_id"].startswith("mcp:")
        return {
            "state": "QUEUED",
            "action_id": "action-1",
            "permit_id": "must-not-leak",
            "nested": {"review_digest": "must-not-leak"},
            "operator_confirmation": {"permit_injected": True},
        }

    async def cancel_action(self, action_id: str) -> None:
        self.cancelled.append(action_id)


class PendingBackend(FakeBackend):
    async def defer_operator_action(self, prepared: Any, **kwargs: Any) -> dict[str, Any]:
        assert prepared is not None
        assert kwargs["ttl_sec"] == 60.0
        return {
            "proposal": {
                "request_id": "proposal-1",
                "state": "CREATED",
                "action_intent_hash": "sha256:must-not-leak",
            },
            "permit_exposed": False,
        }


class FakeContext:
    request_id = "request-1"

    def __init__(self, *, action: str = "accept", form: bool = True, url: bool = False) -> None:
        self.action = action
        self.messages: list[str] = []
        self.progress: list[float] = []
        capabilities = SimpleNamespace(
            elicitation=SimpleNamespace(
                form=SimpleNamespace() if form else None,
                url=SimpleNamespace() if url else None,
            ),
            tasks=None,
        )
        self.client_params = SimpleNamespace(capabilities=capabilities)
        self.request_context = SimpleNamespace(session=self)

    async def elicit_form(self, **kwargs: Any) -> Any:
        self.messages.append(kwargs["message"])
        return SimpleNamespace(action=self.action)

    async def report_progress(self, *, progress: float, **kwargs: Any) -> None:
        self.progress.append(progress)


def _approval() -> dict[str, Any]:
    return {
        "action_id": "action-1",
        "action_intent_hash": "sha256:private",
        "risk_class": "HIGH",
        "display": {
            "title": "Move robot",
            "summary": "Move to one waypoint.",
            "target_pose": {"x": 1.0, "y": 0.0},
            "physical_effect": "The base moves.",
        },
    }


def test_capability_detection_uses_negotiated_capabilities() -> None:
    caps = detect_interaction_capabilities(FakeContext(form=True, url=True))
    assert caps.form_elicitation is True
    assert caps.url_elicitation is True
    assert caps.progress is True


@pytest.mark.asyncio
async def test_request_capabilities_without_a_back_channel_require_independent_review():
    context = FakeContext(form=True)
    context.client_capabilities = context.client_params.capabilities
    context.client_params = None
    context.can_send_request = True
    assert detect_interaction_capabilities(context).form_elicitation
    context.can_send_request = False
    backend = PendingBackend()
    result = await InteractionCoordinator(InteractionClient(backend)).complete_prepared(
        context, prepared_action=object(), approval_request=_approval()
    )
    assert result["decision"] == "APPROVAL_PENDING"
    assert backend.confirmed == 0 and context.messages == []


@pytest.mark.asyncio
async def test_accept_dispatches_and_redacts_internal_control_plane_fields() -> None:
    backend = FakeBackend()
    context = FakeContext()
    result = await InteractionCoordinator(InteractionClient(backend)).complete_prepared(
        context,
        prepared_action=object(),
        approval_request=_approval(),
    )
    assert result["state"] == "QUEUED"
    assert result["interaction"]["decision"] == "CONFIRMED"
    assert "permit" not in str(result).lower()
    assert "must-not-leak" not in str(result)
    assert "sha256:private" not in str(result)
    assert backend.confirmed == 1
    assert context.progress == [0.1, 0.5, 1.0]
    assert "Move robot" in context.messages[0]


@pytest.mark.asyncio
async def test_decline_and_missing_channel_never_dispatch() -> None:
    backend = FakeBackend()
    coordinator = InteractionCoordinator(InteractionClient(backend))
    declined = await coordinator.complete_prepared(
        FakeContext(action="decline"),
        prepared_action=object(),
        approval_request=_approval(),
    )
    unavailable = await coordinator.complete_prepared(
        FakeContext(form=False),
        prepared_action=object(),
        approval_request=_approval(),
    )
    assert declined["decision"] == "CANCELLED"
    assert unavailable["decision"] == "APPROVAL_CHANNEL_UNAVAILABLE"
    assert backend.confirmed == 0


@pytest.mark.asyncio
async def test_url_capability_returns_pending_without_exposing_approval_request() -> None:
    result = await InteractionCoordinator(InteractionClient(PendingBackend())).complete_prepared(
        FakeContext(form=False, url=True),
        prepared_action=object(),
        approval_request=_approval(),
    )
    assert result["decision"] == "APPROVAL_PENDING"
    assert "action_intent_hash" not in str(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "decision", "dispatched"),
    [
        ("PRESENTED", "APPROVAL_PENDING", False),
        ("SUBMITTED", "SUBMITTED", True),
        ("TERMINAL", "TERMINAL", True),
        ("CANCELLED", "CANCELLED", False),
        ("DECLINED", "DECLINED", False),
        ("EXPIRED", "EXPIRED", False),
        ("ACCEPTED", "OUTCOME_UNKNOWN", None),
        ("PERMIT_ISSUED", "OUTCOME_UNKNOWN", None),
        ("INVALIDATED", "OUTCOME_UNKNOWN", None),
        ("unexpected", "OUTCOME_UNKNOWN", None),
    ],
)
async def test_deferred_reconciliation_reports_recorded_state_only(state, decision, dispatched):
    class Replay(PendingBackend):
        async def defer_operator_action(self, prepared, **kwargs):
            record = await super().defer_operator_action(prepared, **kwargs)
            record["proposal"].update(
                state=state,
                decision_receipt={"signed": "secret"},
                operator_principal="secret",
                origin={"uid": "secret"},
                challenge_nonce="secret",
                action_id="action-1",
            )
            if dispatched:
                record["action"] = {"action_id": "action-1", "session_id": "secret"}
            return record

    backend = Replay()
    result = await InteractionCoordinator(InteractionClient(backend)).complete_prepared(
        FakeContext(form=False), prepared_action=object(), approval_request=_approval()
    )
    assert result["decision"] == result["interaction"]["decision"] == decision
    assert result["command_dispatched"] is dispatched
    assert result["action_id"] == "action-1"
    assert result["request_id"] == "proposal-1"
    assert result["usable_for_real_execution"] is False
    assert "secret" not in str(result)
    assert backend.confirmed == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("form", [True, False])
async def test_confirmation_reply_lost_provides_safe_recovery_ids_only(form):
    from rosclaw.mcp.schemas.common import MCPError

    class Lost(FakeBackend):
        async def confirm_operator_action(self, prepared, **kwargs):
            raise MCPError(
                "OPERATOR_DECISION_UNKNOWN",
                "internal secret",
                details={"action_id": "action-1", "request_id": "proposal-1", "other": "secret"},
            )

        defer_operator_action = confirm_operator_action

    result = await InteractionCoordinator(InteractionClient(Lost())).complete_prepared(
        FakeContext(form=form), prepared_action=object(), approval_request=_approval()
    )
    assert result["decision"] == "OUTCOME_UNKNOWN"
    assert result["error_code"] == "OPERATOR_DECISION_UNKNOWN"
    assert result["command_dispatched"] is None
    assert result["action_id"] == "action-1"
    assert result["request_id"] == "proposal-1"
    assert "get_action_status" in result["message"]
    assert "secret" not in str(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("wrong", ["proposal", "action"])
async def test_deferred_mismatched_ids_never_adopt_a_different_action(wrong):
    class Confused(PendingBackend):
        async def defer_operator_action(self, prepared, **kwargs):
            record = await super().defer_operator_action(prepared, **kwargs)
            record["proposal"].update(state="TERMINAL", action_id="action-1")
            record["action"] = {"action_id": "action-1"}
            record[wrong]["action_id"] = "wrong-id"
            return record

    result = await InteractionCoordinator(InteractionClient(Confused())).complete_prepared(
        FakeContext(form=False), prepared_action=object(), approval_request=_approval()
    )
    assert result["command_dispatched"] is None
    assert result["action_id"] == "action-1"
    assert "wrong-id" not in str(result)
    assert "proposal-1" not in str(result)


@pytest.mark.asyncio
async def test_cancelled_form_does_not_cancel_a_preexisting_action_with_the_same_id():
    import asyncio

    class Interrupted(FakeContext):
        async def elicit_form(self, **kwargs):
            raise asyncio.CancelledError

    backend = FakeBackend()
    with pytest.raises(asyncio.CancelledError):
        await InteractionCoordinator(InteractionClient(backend)).complete_prepared(
            Interrupted(), prepared_action=object(), approval_request=_approval()
        )
    assert backend.cancelled == []
    assert backend.confirmed == 0


@pytest.mark.asyncio
async def test_cross_uid_uses_independent_review_even_on_host_with_elicitation(
    tmp_path, monkeypatch
):
    import os

    from rosclaw.daemon.client import DaemonClient
    from rosclaw.mcp.adapters.runtime_client import RuntimeClient

    daemon = DaemonClient(expected_daemon_uid=os.geteuid() + 1)
    backend = RuntimeClient(
        project_root=tmp_path, robot_id=None, runtime_profile={}, daemon_client=daemon
    )
    recorder = PendingBackend()
    monkeypatch.setattr(backend, "defer_operator_action", recorder.defer_operator_action)
    monkeypatch.setattr(backend, "confirm_operator_action", recorder.confirm_operator_action)
    ctx = FakeContext(form=True, url=True)
    result = await InteractionCoordinator(InteractionClient(backend)).complete_prepared(
        ctx, prepared_action=object(), approval_request=_approval()
    )
    assert ctx.messages == []
    assert recorder.confirmed == 0
    assert result["decision"] == "APPROVAL_PENDING"
    assert result["request_id"] == "proposal-1"
    assert result["interaction"]["channel"] == "async_pending"
    assert result["command_dispatched"] is False


@pytest.mark.asyncio
async def test_elicitation_uses_the_digest_from_before_the_form_was_shown():
    approval = _approval()
    received = []

    class ChangedDuringForm(FakeContext):
        async def elicit_form(self, **kwargs):
            approval["action_intent_hash"] = "sha256:replacement"
            return await super().elicit_form(**kwargs)

    class Recorder(FakeBackend):
        async def confirm_operator_action(self, prepared, **kwargs):
            received.append(kwargs["confirmation"]["action_intent_hash"])
            return await super().confirm_operator_action(prepared, **kwargs)

    await InteractionCoordinator(InteractionClient(Recorder())).complete_prepared(
        ChangedDuringForm(), prepared_action=object(), approval_request=approval
    )
    assert received == ["sha256:private"]


@pytest.mark.parametrize("change", ["none", "other", "malformed"])
def test_unknown_confirmation_keeps_only_valid_pins_from_the_same_action(change):
    from rosclaw.interaction.results import unknown_outcome

    details = {
        "request_id": "proposal-1",
        "action_id": "action-2" if change == "other" else "action-1",
        "action_ref": "ref_" + "a" * 32,
        "daemon_instance_id": "daemon_" + "b" * 32,
        "review_digest": "private",
    }
    if change == "malformed":
        details.update(action_ref="private", daemon_instance_id="private")
    result = unknown_outcome("action-1", details=details)
    assert "private" not in str(result)
    for key in ("action_ref", "daemon_instance_id"):
        if change == "none":
            assert result[key] == details[key]
        else:
            assert key not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["TERMINAL", "SUBMITTED"])
@pytest.mark.parametrize(
    "fault", ["unlinked", "wrong_ref", "bad_ref", "not_dispatched", "numeric", "no_id", "ref_only"]
)
async def test_deferred_sparse_history_preserves_only_reliable_lookup_facts(state, fault):
    generation = "daemon_" + "d" * 32
    ref = "ref_" + "b" * 32

    class Replay(PendingBackend):
        async def defer_operator_action(self, prepared, **kwargs):
            result = await super().defer_operator_action(prepared, **kwargs)
            proposal = result["proposal"]
            proposal.update(state=state, daemon_instance_id=generation)
            if fault != "no_id":
                proposal["action_id"] = "action-1"
            if fault != "unlinked":
                proposal["action_ref"] = "bad" if fault == "bad_ref" else ref
            if fault == "wrong_ref":
                result["action"] = {"action_id": "action-1", "action_ref": "ref_" + "a" * 32}
            result["command_dispatched"] = {"not_dispatched": False, "numeric": 1}.get(fault, True)
            return result

    result = await InteractionCoordinator(InteractionClient(Replay())).complete_prepared(
        FakeContext(form=False), prepared_action=object(), approval_request=_approval()
    )
    assert result["action_id"] == "action-1"
    assert not result["usable_for_real_execution"]
    if fault == "ref_only":
        assert result["command_dispatched"] is True
        assert result["proposal"]["action_ref"] == ref
    else:
        assert result["decision"] == "OUTCOME_UNKNOWN"
        assert result["command_dispatched"] is None
        assert "action" not in result and "action_ref" not in result and "proposal" not in result
        if fault != "no_id":
            assert result["request_id"] == "proposal-1"
            assert result["daemon_instance_id"] == generation
