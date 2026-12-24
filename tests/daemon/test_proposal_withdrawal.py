"""A proposal ID can recur on a different daemon using a different ledger."""

from __future__ import annotations

import pytest

from rosclaw.daemon.client import DaemonClient, DaemonRequestError, DaemonResponseLostError
from rosclaw.mcp.adapters.runtime_client import RuntimeClient
from rosclaw.mcp.schemas.common import MCPError
from rosclaw.operator.store import proposal_id
from tests.daemon.test_bound_review import _create
from tests.daemon.test_bound_review import review_fixture as review_fixture

GEN = "daemon_" + "a" * 32
OTHER = "daemon_" + "b" * 32
RID = proposal_id("one")
METHOD = "operator.proposal.cancel_bound"


@pytest.mark.parametrize("generation", [None, "", GEN + " ", 42])
def test_invalid_generation_sends_nothing(monkeypatch, generation):
    client = DaemonClient()
    monkeypatch.setattr(client, "call", lambda *_: pytest.fail("sent an unbound request"))
    with pytest.raises(DaemonRequestError) as err:
        client.cancel_operator_proposal(RID, expected_daemon_instance_id=generation)
    assert err.value.code == "PROPOSAL_GENERATION_REQUIRED"


@pytest.mark.parametrize(
    "fault",
    [
        "old",
        "wrong_id",
        "wrong_generation",
        "different_action",
        "accepted",
        "permit",
        "still_pending",
        "decision",
        "missing",
        "bad_bool",
        "secret",
        "missing_receipt",
        "raw_permit",
        "dispatched",
        "injected",
    ],
)
def test_withdrawal_never_retries_or_downgrades(monkeypatch, fault):
    client = DaemonClient()
    calls = []

    def call(method, params):
        calls.append((method, params))
        if fault == "old":
            raise DaemonRequestError("METHOD_NOT_ALLOWED", "old daemon")
        proposal = {
            "request_id": RID,
            "action_id": "one",
            "daemon_instance_id": GEN,
            "state": "CANCELLED",
            "decision_receipt": None,
        }
        reply = {
            "proposal": proposal,
            "command_dispatched": False,
            "permit_exposed": False,
            "permit_injected": False,
            "decision": "CANCELLED",
        }
        proposal.update(
            {
                "wrong_id": {"request_id": "different"},
                "wrong_generation": {"daemon_instance_id": OTHER},
                "different_action": {"action_id": "different"},
                "secret": {"challenge_nonce": "private"},
                "still_pending": {"state": "CREATED"},
                "decision": {"decision_receipt": {"private": "do not leak"}},
            }.get(fault, {})
        )
        if fault == "missing_receipt":
            del proposal["decision_receipt"]
        reply.update(
            {
                "raw_permit": {"permit": "private"},
                "accepted": {"decision": "ACCEPT"},
                "dispatched": {"command_dispatched": True},
                "permit": {"permit_exposed": True},
                "injected": {"permit_injected": True},
                "bad_bool": {"command_dispatched": 0},
                "missing": {"proposal": None},
            }.get(fault, {})
        )
        return reply

    monkeypatch.setattr(client, "call", call)
    with pytest.raises(DaemonRequestError) as err:
        client.cancel_operator_proposal(RID, expected_daemon_instance_id=GEN)
    assert calls == [(METHOD, {"request_id": RID, "expected_daemon_instance_id": GEN})]
    if fault == "old":
        assert err.value.code == "DAEMON_UPGRADE_REQUIRED"
    else:
        assert err.value.code == "OPERATOR_DECISION_UNKNOWN"
        assert err.value.details == {
            "request_id": RID,
            "daemon_instance_id": GEN,
            "dispatch_state": "UNKNOWN",
        }


def test_wrong_generation_or_old_protocol_cannot_end_another_session(review_fixture):
    client, control, _, action, generation = review_fixture
    ticket = _create(client, action, generation)["proposal"]
    rid = ticket["request_id"]
    params = {"request_id": rid, "expected_daemon_instance_id": OTHER}
    for method, payload, code in [
        ("operator.proposal.cancel", {"request_id": rid}, "PROPOSAL_GENERATION_REQUIRED"),
        ("operator.proposal.cancel", params, "PROPOSAL_GENERATION_REQUIRED"),
        (METHOD, {"request_id": rid}, "INVALID_ARGUMENT"),
        (METHOD, {**params, "extra": 1}, "INVALID_ARGUMENT"),
        (METHOD, params, "PROPOSAL_DAEMON_GENERATION_MISMATCH"),
    ]:
        with pytest.raises(DaemonRequestError) as err:
            client.call(method, payload)
        assert err.value.code == code
    assert client.get_operator_proposal(rid)["proposal"] == ticket
    assert client.get_session(action.session_id)["session"]["state"] == "ACTIVE"
    assert not control.ledger.events(event_type="OPERATOR_PROPOSAL_CANCELLED")
    for _ in range(2):
        result = client.cancel_operator_proposal(rid, expected_daemon_instance_id=generation)
        assert result["proposal"]["state"] == "CANCELLED"
    assert len(control.ledger.events(event_type="OPERATOR_PROPOSAL_CANCELLED")) == 1
    assert len(control.ledger.events(event_type="SESSION_CLOSED")) == 1
    assert not control.ledger.events(event_type="ACTION_SUBMITTED")


@pytest.mark.parametrize("fault", ["lost", "journal"])
async def test_uncertain_withdrawal_is_not_success_or_a_retry(
    review_fixture, monkeypatch, tmp_path, fault
):
    client, control, _, action, generation = review_fixture
    rid = _create(client, action, generation)["proposal"]["request_id"]
    host = RuntimeClient(
        project_root=tmp_path,
        robot_id="fixture",
        runtime_profile={},
        daemon_client=client,
        tool_profile="harness",
    )
    params = {"request_id": rid, "expected_daemon_instance_id": generation}
    send = client.call
    append = control.ledger.append
    attempts = []

    def intercept(method, payload=None):
        if method == METHOD:
            attempts.append(method)
        reply = send(method, payload)
        if method == METHOD and fault == "lost":
            raise DaemonResponseLostError("TRUNCATED_FRAME", "private-path")
        return reply

    def fail(event, **kw):
        if event == "OPERATOR_PROPOSAL_CANCELLED" and fault == "journal":
            raise OSError("private-path")
        return append(event, **kw)

    monkeypatch.setattr(client, "call", intercept)
    monkeypatch.setattr(control.ledger, "append", fail)
    with pytest.raises(MCPError) as error:
        await host.cancel_approval(**params)
    assert error.value.code == "OPERATOR_DECISION_UNKNOWN"
    assert error.value.details["request_id"] == rid
    assert error.value.details["daemon_instance_id"] == generation
    assert error.value.details["retryable"] is False
    assert "private-path" not in str(error.value.to_envelope())
    assert attempts == [METHOD]
    assert not control.ledger.events(event_type="ACTION_SUBMITTED")
    assert client.get_session(action.session_id)["session"]["state"] == "CLOSED"
    if fault == "journal":
        assert client.list_pending_operator_proposals()["count"] == 0
        for fn in (client.get_operator_proposal, client.cancel_operator_proposal):
            with pytest.raises(DaemonRequestError) as failed:
                fn(**params)
            assert failed.value.code in {"LEDGER_UNAVAILABLE", "OPERATOR_DECISION_UNKNOWN"}
        assert not control.ledger.events(event_type="OPERATOR_PROPOSAL_CANCELLED")
    else:
        assert (await host.get_approval_status(**params))["proposal"]["state"] == "CANCELLED"
        assert len(control.ledger.events(event_type="OPERATOR_PROPOSAL_CANCELLED")) == 1
    await host.aclose()
