"""In-process, signed SHADOW approvals over a real isolated Unix socket."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import pytest

from rosclaw.daemon.client import DaemonClient, DaemonRequestError, DaemonResponseLostError
from rosclaw.kernel import AuthorizationContext, ExecutionMode, OrphanPolicy
from rosclaw.operator.store import proposal_id
from tests.daemon.test_bound_review import METHOD
from tests.daemon.test_bound_review import review_fixture as review_fixture
from tests.operator_proof import decide_via_proof


def request(case, notify=None, **kw):
    client, _, _, action, generation = case
    return client.request_guarded_action(
        action, expected_daemon_instance_id=generation, on_pending=notify, **kw
    )


def decision(case, choice="ACCEPT"):
    client, _, identity, action, _ = case
    operator = DaemonClient(socket_path=client.socket_path)

    def callback(action_id, rid):
        assert action_id == action.action_id
        assert rid == proposal_id(action_id)
        assert not client.get_runtime_status()["permits"]["registered"]
        decide_via_proof(operator, rid, identity, choice)
        return "do not trust a callback return value"

    return callback


def check_closed(case):
    client, _, _, action, _ = case
    assert client.get_session(action.session_id)["session"]["state"] == "CLOSED"
    assert not client._action_leases
    assert client.get_runtime_status()["supervision_state"] == "DISARMED"


@pytest.mark.parametrize("drop", ["none", METHOD, "operator.proposal.status", "action.status"])
def test_guarded_wait_recovers_loss_without_issuing_or_resubmitting(
    review_fixture, monkeypatch, drop
):
    client, control, _, action, _ = review_fixture
    send = client.call
    methods = []

    def record(method, *a, **kw):
        methods.append(method)
        response = send(method, *a, **kw)
        if method == drop and methods.count(method) == 1:
            raise DaemonResponseLostError("TRUNCATED_FRAME", "test")
        return response

    monkeypatch.setattr(client, "call", record)
    result = request(review_fixture, decision(review_fixture))
    assert result["receipt"]["action_id"] == action.action_id
    assert result["state"] == "FINISHED"
    assert result["receipt"]["evidence_domain"] == "SHADOW"
    assert methods.count(METHOD) == 1
    assert "operator.proposal.decide" not in methods
    assert "action.request" not in methods and "session.create" not in methods
    assert len(control.ledger.events(event_type="ACTION_SUBMITTED")) == 1
    check_closed(review_fixture)


@pytest.mark.parametrize(
    "fault",
    [
        "lost",
        "wrong_action",
        "signature",
        "bound",
        "body",
        "display",
        "generation",
        "expired",
        "intent",
        "lease",
        "ref",
        "terminal",
        "wrong_key",
    ],
)
def test_unverifiable_outcome_preserves_ids_without_replay(review_fixture, monkeypatch, fault):
    client, control, _, action, _ = review_fixture
    send = client.call

    def tamper(method, *a, **kw):
        result = send(method, *a, **kw)
        if method == "operator.proposal.status":
            proposal = result["proposal"]
            if fault == "lost":
                raise DaemonResponseLostError("TRUNCATED_FRAME", "test")
            if fault == "wrong_action":
                proposal["action_id"] = "different"
            if fault == "signature":
                proposal["decision_receipt"]["signature_b64"] = "x"
            if fault == "bound":
                proposal["bound_review"] = False
            if fault == "body":
                proposal["body_id"] = "different"
            if fault == "display":
                proposal["display"]["title"] = "swap"
            if fault == "generation":
                proposal["daemon_instance_id"] = "different"
            if fault == "expired":
                proposal["expires_at"] = "2099-01-01T00:00:00+00:00"
        if method == "daemon.identity" and fault == "wrong_key":
            result["daemon_key_id"] = "different"
        if method == "action.status":
            if fault == "intent":
                result["action_intent_hash"] = "other"
            if fault == "ref":
                result["action_ref"] = "ref_" + "0" * 32
            if fault == "lease":
                result["action_lease"]["ttl_ms"] += 1
            if fault == "terminal" and result.get("receipt"):
                result["receipt"]["body_snapshot_hash"] = "swapped"
        return result

    # Pin the completed branch before exposing a damaged reply. The review
    # polling interval is not a guarantee that the executor has finished.
    observer = DaemonClient(socket_path=client.socket_path)
    approve = decision(review_fixture)

    terminal = []

    def completed(action_id, rid):
        approve(action_id, rid)
        result = observer.wait_for_action(action_id, timeout_sec=5)
        terminal.append(result["receipt"]["final_state"])

    monkeypatch.setattr(client, "call", tamper)
    with pytest.raises(DaemonRequestError) as err:
        request(review_fixture, completed)
    assert terminal == ["COMPLETED"]
    assert err.value.code == "OPERATOR_DECISION_UNKNOWN"
    assert err.value.details["action_id"] == action.action_id
    assert err.value.details["request_id"] == proposal_id(action.action_id)
    assert len(control.ledger.events(event_type="ACTION_SUBMITTED")) == 1
    check_closed(review_fixture)


@pytest.mark.parametrize("fault", ["bound", "intent", "ref"])
def test_unverifiable_running_review_stops_without_replay(review_fixture, monkeypatch, fault):
    from threading import Event

    from tests.daemon.test_operator_proposals import _executor

    client, control, _, action, _ = review_fixture
    started, release = Event(), Event()
    dispatches = []
    corrupted = Event()
    send = client.call
    action.verification_policy.timeout_sec = 15

    def blocked(ticket):
        dispatches.append(ticket.action_id)
        started.set()
        assert release.wait(10)
        return _executor(ticket)

    def tamper(method, *args, **kwargs):
        result = send(method, *args, **kwargs)
        if method == "operator.proposal.status" and fault == "bound":
            corrupted.set()
            result["proposal"]["bound_review"] = False
        if method == "action.status" and fault == "ref":
            corrupted.set()
            result["action_ref"] = "ref_" + "0" * 32
        if method == "action.status" and fault == "intent":
            corrupted.set()
            result["action_intent_hash"] = "other"
        return result

    approve = decision(review_fixture)

    def running(action_id, rid):
        approve(action_id, rid)
        assert started.wait(5)

    control.runtime.action_gateway.register_executor(action.capability_id, action.execution_mode, blocked)
    monkeypatch.setattr(client, "call", tamper)
    try:
        with pytest.raises(DaemonRequestError) as error:
            request(review_fixture, running)
        assert corrupted.is_set()
        assert error.value.code == "OPERATOR_DECISION_UNKNOWN"
        assert error.value.details["action_id"] == action.action_id
        assert error.value.details["request_id"] == proposal_id(action.action_id)
        assert client.get_runtime_status()["supervision_state"] == "ESTOPPED"
        assert client.get_session(action.session_id)["session"]["state"] == "CLOSED"
        assert not client._action_leases
    finally:
        release.set()

    observer = DaemonClient(socket_path=client.socket_path)
    receipt = observer.wait_for_action(action.action_id, timeout_sec=5)["receipt"]
    assert receipt["final_state"] == "ORPHANED"
    assert receipt["errors"][0]["code"] == "AGENT_SESSION_LOST"
    assert observer.get_runtime_status()["supervision_state"] == "ESTOPPED"
    assert dispatches == [action.action_id]
    assert len(control.ledger.events(event_type="ACTION_SUBMITTED")) == 1


@pytest.mark.parametrize("choice", ["DECLINE", "CANCEL", "INTERRUPT", "TIMEOUT", "RACE"])
def test_negative_and_late_responses_never_trigger_local_grant(review_fixture, choice, monkeypatch):
    client, control, _, action, _ = review_fixture
    rid = proposal_id(action.action_id)
    seen = []

    def notify(a, p):
        seen.append((a, p))
        if choice == "DECLINE":
            decision(review_fixture, "DECLINE")(a, p)
        elif choice == "CANCEL":
            client.cancel_operator_proposal(p, expected_daemon_instance_id=review_fixture[4])
        elif choice == "INTERRUPT":
            raise KeyboardInterrupt
        else:
            from rosclaw.interaction import guarded

            original = guarded.monotonic
            monkeypatch.setattr(guarded, "monotonic", lambda: original() + 120)
        return "ACCEPT"

    if choice == "RACE":
        cancel = client.cancel_operator_proposal

        def race(p, *, expected_daemon_instance_id):
            decision(review_fixture)(action.action_id, p)
            return cancel(p, expected_daemon_instance_id=expected_daemon_instance_id)

        monkeypatch.setattr(client, "cancel_operator_proposal", race)
    if choice == "RACE":
        assert request(review_fixture, notify)["state"] == "FINISHED"
    elif choice == "INTERRUPT":
        with pytest.raises(KeyboardInterrupt):
            request(review_fixture, notify)
    else:
        with pytest.raises(DaemonRequestError) as err:
            request(review_fixture, notify)
        assert (
            err.value.code
            == {
                "DECLINE": "PROPOSAL_DECLINED",
                "TIMEOUT": "PROPOSAL_CANCELLED",
                "CANCEL": "PROPOSAL_CANCELLED",
            }[choice]
        )
    assert seen == [(action.action_id, rid)]
    if choice != "RACE":
        assert not control.ledger.events(event_type="PERMIT_REGISTERED")
        assert not control.ledger.events(event_type="ACTION_SUBMITTED")
        assert client.get_operator_proposal(rid)["proposal"]["state"] in {"CANCELLED", "DECLINED"}
    check_closed(review_fixture)


def test_cross_run_collision_cannot_cancel_or_close_the_original(review_fixture):
    client, control, _, action, generation = review_fixture

    def nested(a, rid):
        with pytest.raises(DaemonRequestError) as err:
            request(review_fixture)
        assert err.value.code == "OPERATOR_DECISION_UNKNOWN"
        assert client.get_session(action.session_id)["session"]["state"] == "ACTIVE"
        assert client.get_operator_proposal(rid)["proposal"]["state"] in {"CREATED", "PRESENTED"}
        decision(review_fixture)(a, rid)

    assert request(review_fixture, nested)["state"] == "FINISHED"
    assert len(control.ledger.events(event_type="ACTION_SUBMITTED")) == 1
    check_closed(review_fixture)


@pytest.mark.parametrize(
    "fault",
    [
        "mode",
        "body",
        "claims",
        "authorization",
        "redacted",
        "nested",
        "late",
        "orphan",
        "expired",
        "generation",
        "slow_renewal",
    ],
)
def test_invalid_foreground_contract_is_blocked_before_consent(review_fixture, fault):
    client, control, _, action, generation = review_fixture
    if fault == "mode":
        action.execution_mode = ExecutionMode.FIXTURE
    if fault == "body":
        action.body_snapshot_hash = ""
    if fault == "claims":
        action.authorization = AuthorizationContext(principal_id="user:local:4")
    if fault == "authorization":
        action.authorization = AuthorizationContext(approved=True)
    if fault == "redacted":
        action.arguments = {"secret": "<REDACTED>"}
    if fault == "nested":
        action.arguments = {"data": [{"step_permit_id": "private"}]}
    if fault == "late":
        action.verification_policy.fail_closed = False
    if fault == "orphan":
        action.orphan_policy = OrphanPolicy.CONTINUE_UNTIL_DEADLINE
    if fault == "expired":
        action.deadline_at = datetime.now(UTC) - timedelta(seconds=1)
    if fault == "generation":
        generation = "other"
    if fault == "slow_renewal":
        action.renew_interval_ms = action.lease_ttl_ms - 1
    with pytest.raises(DaemonRequestError) as err:
        client.request_guarded_action(action, expected_daemon_instance_id=generation)
    assert err.value.code in {"INVALID_ARGUMENT", "PROPOSAL_DAEMON_GENERATION_MISMATCH"}
    assert not control.operator_proposals.all()
    assert control.sessions.status()["total"] == 0


@pytest.mark.parametrize(
    "fault",
    [
        "uid",
        "pin",
        "group",
        "stop",
        "latch",
        "watchdog",
        "recovery",
        "observer",
        "owner",
        "state",
        "running",
        "weak",
        "missing_pack",
    ],
)
def test_real_requires_authenticated_boundary_supervision_and_body_before_review(
    review_fixture, fault, monkeypatch
):
    client, control, _, action, generation = review_fixture
    action.execution_mode = ExecutionMode.REAL
    from rosclaw.kernel import EvidenceLevel

    if fault != "weak":
        action.verification_policy.required_evidence = EvidenceLevel.PHYSICALLY_OBSERVED
    if fault != "uid":
        monkeypatch.setattr(
            client, "expected_daemon_uid", os.geteuid() if fault == "pin" else os.geteuid() + 1
        )
    status = client.__class__(socket_path=client.socket_path).get_runtime_status()
    status.update(
        running=True,
        supervision_state="ARMED",
        privilege_separated=True,
        daemon_uid=client.expected_daemon_uid,
        watchdog={"running": True, "healthy": True, "failures": 0},
    )
    if fault == "stop":
        status["emergency_stop_in_flight"] = 1
    if fault == "latch":
        status["emergency_stop_latched"] = True
    if fault == "watchdog":
        status["watchdog"]["healthy"] = False
    if fault == "recovery":
        status["recovery"]["required"] = True
    if fault == "observer":
        status["observe_only"] = "limo-scan"
    if fault == "owner":
        status["southbound_owner"] = "other"
    if fault == "state":
        status["supervision_state"] = "DISARMED"
    if fault == "running":
        status["running"] = False
    monkeypatch.setattr(client, "get_runtime_status", lambda: status)
    monkeypatch.setattr(
        client, "security_check", lambda status: {"boundary_ready": fault != "group"}
    )
    monkeypatch.setattr(
        client,
        "get_capability_inventory",
        lambda: pytest.fail("premature inventory") if fault != "missing_pack" else {},
    )
    with pytest.raises(DaemonRequestError) as err:
        request(review_fixture)
    assert err.value.code in {
        "GUARDED_BOUNDARY_UNAVAILABLE",
        "INVALID_ARGUMENT",
        "BODY_SNAPSHOT_REQUIRED",
    }
    assert control.sessions.status()["total"] == 0
    assert not control.operator_proposals.all()


def inventory(
    action,
    generation,
    *,
    kind="actuation",
    status="ready",
    source="live",
    enabled="enabled",
    reason="SENSE_NOT_CONFIGURED",
):
    return {
        "schema_version": "rosclaw.capability_inventory.v1",
        "inventory_owner": "rosclawd",
        "daemon_instance_id": generation,
        "observation": {"state": source},
        "body": {
            "configured": True,
            "instance_id": action.body_id,
            "body_snapshot_hash": action.body_snapshot_hash,
        },
        "capabilities": {
            action.capability_id: {
                "supported_modes": ["REAL"],
                "registered_modes": ["REAL"],
                "input_schema": {"type": "object"},
                "required_evidence": action.verification_policy.required_evidence.value,
                "safety_class": kind,
                "status": enabled,
                "readiness": {"status": status, "reason": reason},
            }
        },
    }


@pytest.mark.parametrize(
    ("patch", "ok"),
    [
        ({}, True),
        ({"kind": "guarded_motion", "status": "unknown"}, False),
        ({"status": "not_ready"}, False),
        ({"status": "degraded"}, False),
        ({"kind": "unsupported"}, False),
        ({"source": "stale"}, False),
        ({"source": "diagnostic"}, False),
        ({"enabled": "disabled"}, False),
        ({"kind": "read_only", "source": "unavailable", "status": "unknown"}, True),
        (
            {
                "kind": "read_only",
                "source": "unavailable",
                "status": "unknown",
                "reason": "SYNTHETIC_SOURCE_NOT_ALLOWED",
            },
            False,
        ),
        (
            {
                "kind": "read_only",
                "source": "unavailable",
                "status": "unknown",
                "reason": "STATE_PROVENANCE_UNAVAILABLE",
            },
            False,
        ),
        (
            {
                "kind": "read_only",
                "source": "unavailable",
                "status": "unknown",
                "reason": "OBSERVATION_ENDPOINT_UNCONFIGURED_OR_MISMATCHED",
            },
            False,
        ),
        ({"kind": "read_only", "status": "not_ready"}, False),
        ({"kind": "read_only", "status": "degraded"}, False),
        ({"kind": "read_only", "source": "stale"}, False),
    ],
)
def test_observation_readiness_vetoes_before_display(patch, ok):
    from rosclaw.interaction.inventory import ActionInventory
    from rosclaw.kernel.contracts import PackContractError
    from tests.daemon.test_operator_history import _shadow

    action = _shadow()
    action.body_snapshot_hash = "1" * 64
    current = inventory(action, "gen", **patch)
    binding = ActionInventory.select(current, action.body_id, "")
    if ok:
        binding.require_ready(action.capability_id)
    else:
        with pytest.raises(PackContractError) as err:
            binding.require_ready(action.capability_id)
        assert err.value.code == "CAPABILITY_NOT_READY"


def test_foreground_keeps_lease_until_terminal_without_another_prompt(review_fixture):
    import time
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from tests.daemon.test_operator_proposals import _executor

    client, control, _, action, _ = review_fixture
    release = Event()
    action.verification_policy.timeout_sec = 12
    action.lease_ttl_ms = 3500
    action.renew_interval_ms = 180

    def slow(ticket):
        assert release.wait(8)
        return _executor(ticket)

    control.runtime.action_gateway.register_executor(
        action.capability_id, action.execution_mode, slow
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(request, review_fixture, decision(review_fixture))
        try:
            until = time.monotonic() + 5
            while not control.ledger.events(event_type="ACTION_LEASE_RENEWED"):
                if future.done():
                    future.result()
                if time.monotonic() > until:
                    pytest.fail("no renewal")
                time.sleep(0.03)
        finally:
            release.set()
        status = future.result(timeout=3)
        assert status["state"] == "FINISHED"
        assert status["action_id"] == action.action_id
    check_closed(review_fixture)


@pytest.mark.parametrize("lose_status", [False, True])
def test_lost_timeout_cancellation_is_queried_once(review_fixture, monkeypatch, lose_status):
    from rosclaw.interaction import guarded

    client, control, _, action, _ = review_fixture
    methods = []
    send = client.call

    def lost(method, *args, **kw):
        methods.append(method)
        result = send(method, *args, **kw)
        if method == "operator.proposal.cancel_bound" or (lose_status and method == "operator.proposal.status"):
            raise DaemonResponseLostError("TRUNCATED_FRAME", "fixture")
        return result

    monkeypatch.setattr(client, "call", lost)

    def late(*args):
        original = guarded.monotonic
        monkeypatch.setattr(guarded, "monotonic", lambda: original() + 120)

    with pytest.raises(DaemonRequestError) as error:
        request(review_fixture, late)
    assert error.value.code == ("OPERATOR_DECISION_UNKNOWN" if lose_status else "PROPOSAL_CANCELLED")
    assert methods.count("operator.proposal.cancel_bound") == 1
    assert methods.count("operator.proposal.status") == (2 if lose_status else 1)
    if lose_status:
        assert error.value.details["action_id"] == action.action_id
    assert len(control.ledger.events(event_type="OPERATOR_PROPOSAL_CANCELLED")) == 1
    assert not control.ledger.events(event_type="ACTION_SUBMITTED")
    check_closed(review_fixture)
