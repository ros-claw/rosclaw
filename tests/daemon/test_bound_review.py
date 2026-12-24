"""A foreground approval may reserve neither a borrowed Session nor a different generation."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

import pytest

from rosclaw.daemon.client import DaemonClient, DaemonRequestError, DaemonResponseLostError
from rosclaw.daemon.ledger import DaemonLedger
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.kernel import AuthorizationContext, ExecutionMode
from tests.daemon.test_operator_history import _shadow
from tests.daemon.test_operator_proposals import _executor, _runtime
from tests.operator_proof import decide_via_proof, make_identity, register_identity

METHOD = "operator.proposal.create_bound"


@pytest.fixture
def review_fixture(tmp_path):
    action = _shadow("reviewed-action")
    action.authorization = AuthorizationContext()
    runtime = _runtime()
    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.SHADOW, _executor)
    with DaemonLedger(tmp_path / "state" / "ledger") as ledger:
        control = DaemonControlPlane(runtime=runtime, ledger=ledger)
        daemon = RosclawDaemon(service=control, socket_path=tmp_path / "run" / "test.sock")
        daemon.start()
        try:
            client = DaemonClient(socket_path=daemon.socket_path)
            identity = make_identity(tmp_path / "operator")
            register_identity(client, identity)
            generation = client.get_runtime_status()["daemon_instance_id"]
            yield client, control, identity, action, generation
            assert client.get_runtime_status()["hardware_actions_executed"] == 0
        finally:
            daemon.stop()


def _create(client, action, generation, *, attempt="attempt"):
    return client.create_operator_proposal(
        action,
        display={"title": "Test"},
        ttl_sec=60,
        expected_daemon_instance_id=generation,
        session_creation_id=attempt,
    )


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("generation", "PROPOSAL_DAEMON_GENERATION_MISMATCH"),
        ("borrowed", "SESSION_ID_CONFLICT"),
        ("repeat_attempt", "SESSION_ID_CONFLICT"),
        ("disarmed", "RUNTIME_DISARMED"),
    ],
)
def test_bound_admission_rejects_before_creating_proposal(review_fixture, fault, code):
    client, control, _, action, generation = review_fixture
    if fault == "generation":
        generation = "stale"
    if fault == "disarmed":
        action.execution_mode = ExecutionMode.REAL
    existing = fault in {"borrowed", "repeat_attempt"}
    if existing:
        client.create_session(
            session_id=action.session_id,
            actor_id=action.actor_id,
            agent_framework=action.agent_framework,
            body_scope=[action.body_id],
            capability_scope=[action.capability_id],
            ttl_ms=70000,
            creation_id="attempt" if fault == "repeat_attempt" else "another",
        )
    with pytest.raises(DaemonRequestError) as exc:
        _create(client, action, generation)
    assert exc.value.code == code
    assert not control.operator_proposals.all()
    assert not control.ledger.events(event_type="OPERATOR_PROPOSAL_CREATED")
    assert control.sessions.status()["total"] == int(existing)
    if existing:
        assert client.get_session(action.session_id)["session"]["state"] == "ACTIVE"


@pytest.mark.parametrize("value", [None, "", True, 3])
def test_wire_requires_explicit_matching_generation(review_fixture, value):
    client, control, _, action, _ = review_fixture
    params = {
        "action": action.to_dict(),
        "display": {},
        "ttl_sec": 60,
        "session_creation_id": "new",
    }
    if value is not None:
        params["expected_daemon_instance_id"] = value
    with pytest.raises(DaemonRequestError) as exc:
        client.call(METHOD, params)
    assert exc.value.code == "INVALID_ARGUMENT"
    assert control.sessions.status()["total"] == 0


def test_lost_bound_reply_is_queried_by_attempt_without_downgrade(review_fixture, monkeypatch):
    client, control, _, action, generation = review_fixture
    send = client.call
    methods = []

    def lost(method, params=None, **kw):
        methods.append(method)
        response = send(method, params, **kw)
        if method == METHOD:
            raise DaemonResponseLostError("TRUNCATED_FRAME", "fixture")
        return response

    monkeypatch.setattr(client, "call", lost)
    result = _create(client, action, generation)
    assert methods == [METHOD, "operator.proposal.reconcile"]
    assert result["session_created_by_request"] is True
    assert result["proposal"]["daemon_instance_id"] == generation
    assert (
        _create(client, action, generation, attempt="other")["session_created_by_request"] is False
    )
    assert len(control.ledger.events(event_type="OPERATOR_PROPOSAL_CREATED")) == 1


def test_unowned_or_empty_bound_attempt_never_downgrades(review_fixture):
    client, control, _, action, generation = review_fixture
    for attempt, expected in [
        (None, generation),
        ("", generation),
        ("valid", ""),
        ("valid", False),
    ]:
        with pytest.raises(DaemonRequestError) as err:
            _create(client, action, expected, attempt=attempt)
        assert err.value.code == "INVALID_ARGUMENT"
    assert control.sessions.status()["total"] == 0


def test_review_time_is_not_an_execution_extension(review_fixture, monkeypatch):
    client, control, identity, action, generation = review_fixture
    action.verification_policy.timeout_sec = 0.75
    rid = _create(client, action, generation)["proposal"]["request_id"]
    admit = control._admit_executor_dispatch
    checks = []

    def at_preflight(job):
        stamp = time.monotonic()
        deadline = job.execution_expires_monotonic
        assert stamp < deadline <= stamp + action.verification_policy.timeout_sec
        assert (
            control._interruption(job, datetime.now(UTC), deadline)[1] == "ACTION_DEADLINE_EXPIRED"
        )
        job.execution_expires_monotonic = stamp
        checks.append(job.action.action_id)
        with pytest.raises(DaemonRequestError) as err:
            client.renew_action_lease(action.action_id, action.session_id, expected_action_ref=job.action_ref)
        assert err.value.code in {"ACTION_DEADLINE_EXPIRED", "ACTION_NOT_ACTIVE"}
        return admit(job)

    monkeypatch.setattr(control, "_admit_executor_dispatch", at_preflight)
    # Human delay exceeds the entire execution budget before admission.
    time.sleep(0.8)
    decide_via_proof(client, rid, identity)
    status = client.wait_for_action(action.action_id, timeout_sec=3)
    assert checks == [action.action_id]
    assert status["final_state"] == "TIMED_OUT"
    assert status["error_code"] == "ACTION_DEADLINE_EXPIRED"
    assert status["deadline_at"] == action.to_dict()["deadline_at"]
    assert not control._jobs[action.action_id].executor_dispatch_started


def test_signed_absolute_deadline_also_caps_monotonic_budget(review_fixture, monkeypatch):
    client, control, identity, action, generation = review_fixture
    action.verification_policy.timeout_sec = 240
    action.deadline_at = datetime.now(UTC) + timedelta(seconds=30)
    rid = _create(client, action, generation)["proposal"]["request_id"]
    admit = control._admit_executor_dispatch
    seen = []

    def check(job):
        seen.append(job.execution_expires_monotonic - time.monotonic())
        return admit(job)

    monkeypatch.setattr(control, "_admit_executor_dispatch", check)
    decide_via_proof(client, rid, identity)
    client.wait_for_action(action.action_id, timeout_sec=2)
    assert len(seen) == 1 and 0 < seen[0] <= 30


def test_bound_review_cannot_reconcile_legacy_authority(review_fixture, monkeypatch):
    client, control, _, action, generation = review_fixture
    legacy = client.create_operator_proposal(
        action, display={"title": "Test"}, session_creation_id="attempt"
    )
    request_id = legacy["proposal"]["request_id"]
    call = client.call

    def lost(method, params=None, **kw):
        if method == METHOD:
            raise DaemonResponseLostError("TRUNCATED_FRAME", "test")
        return call(method, params, **kw)

    monkeypatch.setattr(client, "call", lost)
    with pytest.raises(DaemonRequestError) as err:
        _create(client, action, generation)
    assert err.value.code == "OPERATOR_DECISION_UNKNOWN"
    assert client.get_operator_proposal(request_id)["proposal"]["state"] == "CREATED"
    assert control.sessions.status()["total"] == 1


def test_bound_review_rejects_daemon_without_new_method(review_fixture, monkeypatch):
    client, control, _, action, generation = review_fixture
    calls = []

    def legacy(method, *a, **kw):
        calls.append(method)
        raise DaemonRequestError("METHOD_NOT_ALLOWED", "test")

    monkeypatch.setattr(client, "call", legacy)
    with pytest.raises(DaemonRequestError) as error:
        _create(client, action, generation)
    assert error.value.code == "DAEMON_UPGRADE_REQUIRED"
    assert calls == [METHOD]
    assert control.sessions.status()["total"] == 0


def test_restart_retains_bound_budget_no_new_ownership(tmp_path):
    from tests.daemon.test_operator_history import OWNER, _daemon

    action = _shadow("first")
    with _daemon(tmp_path) as control:
        response = control.create_operator_proposal(
            action,
            display={},
            ttl_sec=60,
            expected_daemon_instance_id=control.get_runtime_status(OWNER)["daemon_instance_id"],
            session_creation_id="one",
            peer=OWNER,
        )
        rid = response["proposal"]["request_id"]
        assert response["proposal"]["bound_review"] is True
    with _daemon(tmp_path) as fresh:
        history = fresh.get_operator_proposal(rid, OWNER)["proposal"]
        assert history["bound_review"] is True
        assert history["state"] == "INVALIDATED"
        assert not fresh.list_pending_operator_proposals(OWNER)["proposals"]


def test_budget_applies_after_worker_starts_even_with_renewal(review_fixture):
    from threading import Event

    client, control, identity, action, generation = review_fixture
    action.verification_policy.timeout_sec = 0.7
    started = Event()
    release = Event()

    def run(copy):
        started.set()
        assert release.wait(4)
        return _executor(copy)

    control.runtime.action_gateway.register_executor(
        action.capability_id, ExecutionMode.SHADOW, run
    )
    rid = _create(client, action, generation)["proposal"]["request_id"]
    try:
        decision = decide_via_proof(client, rid, identity)
        assert started.wait(2)
        client.renew_action_lease(
            action.action_id, action.session_id, expected_action_ref=decision["action"]["action_ref"]
        )
        until = time.monotonic() + 2
        while time.monotonic() < until and not control.runtime.emergency_stop_latched:
            time.sleep(0.02)
        assert control.runtime.emergency_stop_latched
    finally:
        release.set()
    ticket = client.wait_for_action(action.action_id, timeout_sec=3)
    assert ticket["final_state"] == "TIMED_OUT"
    assert ticket["error_code"] == "ACTION_DEADLINE_EXPIRED"
    assert ticket["receipt"]["usable_for_real_execution"] is False
