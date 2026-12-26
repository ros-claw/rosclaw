"""Approval history survives cache pressure, lost replies and a daemon generation change."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import pytest

from rosclaw.daemon.client import DaemonClient
from rosclaw.daemon.ledger import DaemonLedger
from rosclaw.daemon.protocol import PeerCredentials
from rosclaw.daemon.service import ControlPlaneError, DaemonControlPlane
from rosclaw.kernel import ExecutionMode
from rosclaw.operator import OperatorProposalStore
from tests.daemon.test_operator_proposals import _action, _executor, _runtime
from tests.operator_proof import build_proof, make_identity

OWNER = PeerCredentials(pid=100, uid=os.geteuid(), gid=os.getegid())
OTHER = PeerCredentials(pid=101, uid=OWNER.uid + 1, gid=OWNER.gid)
CARD = {"title": "Simulate", "parameters": {"limit": 1}}


@contextmanager
def _daemon(directory):
    with DaemonLedger(directory / "state" / "history") as ledger:
        service = DaemonControlPlane(
            runtime=_runtime(), ledger=ledger, operator_proposals=OperatorProposalStore(capacity=1)
        )
        service.runtime.action_gateway.register_executor(
            "rh56.finger.move", ExecutionMode.SHADOW, _executor
        )
        service.start()
        try:
            yield service
        finally:
            service.close()


def _shadow(name="one"):
    action = _action(name)
    action.execution_mode = ExecutionMode.SHADOW
    return action


def _create(service, action, *, display=CARD, peer=OWNER, reference=None):
    return service.create_operator_proposal(
        action,
        display=display,
        ttl_sec=60,
        peer=peer,
        client_reference=reference,
        session_creation_id="test-" + action.action_id,
    )


def _decide(service, request_id, directory, decision="ACCEPT"):
    identity = make_identity(directory / "operator")
    service.register_operator_enrollment(
        identity.enrollment_id,
        public_key_pem=identity.public_key_pem,
        operator_uid=identity.uid,
        peer=OWNER,
    )
    proof = build_proof(
        identity, service.get_operator_challenge(request_id, OWNER)["challenge"], decision
    )
    return service.decide_operator_proposal(
        request_id,
        decision=decision,
        principal_id="op",
        channel="test",
        reason="test",
        peer=OWNER,
        proof=proof,
    )


def _wait(service, action):
    end = time.monotonic() + 3
    while time.monotonic() < end:
        status = service.get_action_status(action.action_id, OWNER)
        if status["state"] == "FINISHED":
            return status
        time.sleep(0.01)
    pytest.fail("action did not finish")


@pytest.mark.parametrize("decision", ["ACCEPT", "DECLINE", "cancel", "pending"])
def test_restart_reads_exact_decision_without_resurrecting_authority(tmp_path, decision):
    action = _shadow()
    with _daemon(tmp_path) as first:
        proposal = _create(first, action)["proposal"]
        rid = proposal["request_id"]
        assert "action_ref" not in proposal
        receipt = None
        if decision == "cancel":
            first.cancel_operator_proposal(
                rid, OWNER, expected_daemon_instance_id=proposal["daemon_instance_id"]
            )
        elif decision != "pending":
            receipt = _decide(first, rid, tmp_path, decision)["decision_receipt"]
            if decision == "ACCEPT":
                _wait(first, action)
    with _daemon(tmp_path) as second:
        before = len(second.ledger.events())
        result = second.get_operator_proposal(rid, OWNER)
        restored = result["proposal"]
        assert result["permit_exposed"] is False
        assert restored["decision_receipt"] == receipt
        if decision == "ACCEPT":
            assert restored["action_ref"] == second.get_action_status(action.action_id, OWNER)["action_ref"]
        else:
            assert "action_ref" not in restored
        assert restored["daemon_instance_id"] == proposal["daemon_instance_id"]
        assert "challenge_nonce" not in restored and "permit_id" not in str(restored)
        assert (
            restored["state"]
            == {
                "ACCEPT": "TERMINAL",
                "DECLINE": "DECLINED",
                "cancel": "CANCELLED",
                "pending": "INVALIDATED",
            }[decision]
        )
        if decision == "pending":
            assert restored["failure"]["code"] == "PROPOSAL_DAEMON_RESTARTED"
        again = _create(second, action)
        assert again["proposal"] == restored
        assert not again["session_created_by_request"]
        assert again["command_dispatched"] is (decision == "ACCEPT")
        assert second.sessions.status()["total"] == 0
        assert second.list_pending_operator_proposals(OWNER)["count"] == 0
        with pytest.raises(ControlPlaneError):
            second.get_operator_challenge(rid, OWNER)
        with pytest.raises(ControlPlaneError):
            second.cancel_operator_proposal(
                rid, OWNER, expected_daemon_instance_id=proposal["daemon_instance_id"]
            )
        with pytest.raises(ControlPlaneError) as exc:
            second.get_operator_proposal(rid, OTHER)
        assert exc.value.code == "PROPOSAL_OWNERSHIP_MISMATCH"
        assert len(second.ledger.events()) == before


@pytest.mark.parametrize("change", ["action", "display", "uid", "reference", "session"])
def test_restarting_does_not_free_a_previously_reserved_action_id(tmp_path, change):
    action = _shadow()
    with _daemon(tmp_path) as first:
        _create(first, action)
    with _daemon(tmp_path) as second:
        if change == "action":
            action.arguments["finger"] = "thumb"
        if change == "session":
            action.session_id = "changed"
        with pytest.raises(ControlPlaneError) as exc:
            _create(
                second,
                action,
                display={"title": "Other"} if change == "display" else CARD,
                peer=OTHER if change == "uid" else OWNER,
                reference={"mission_id": "new"} if change == "reference" else None,
            )
        assert exc.value.code == "PROPOSAL_ACTION_ID_CONFLICT"
        assert second.sessions.status()["total"] == 0


def test_cache_pressure_does_not_depend_on_the_agent_polling_proposals(tmp_path):
    with _daemon(tmp_path) as service:
        action = _shadow()
        rid = _create(service, action)["proposal"]["request_id"]
        receipt = _decide(service, rid, tmp_path)["decision_receipt"]
        _wait(service, action)
        _create(service, _shadow("two"))
        assert service.operator_proposals.status()["total"] == 1
        assert service.get_operator_proposal(rid, OWNER)["proposal"]["state"] == "TERMINAL"
        assert _create(service, action)["proposal"]["decision_receipt"] == receipt
        assert len(service.ledger.events(event_type="ACTION_SUBMITTED")) == 1
        assert service.list_pending_operator_proposals(OWNER)["count"] == 1


def test_cache_pressure_audits_lazy_expiration_before_eviction(tmp_path):
    with _daemon(tmp_path) as service:
        action = _shadow()
        rid = _create(service, action)["proposal"]["request_id"]
        service.operator_proposals.status(now=datetime.now(UTC) + timedelta(seconds=65))
        _create(service, _shadow("two"))
        assert service.get_operator_proposal(rid, OWNER)["proposal"]["state"] == "EXPIRED"
        assert len(service.ledger.events(event_type="OPERATOR_PROPOSAL_EXPIRED")) == 1
        assert service.get_session(action.session_id, OWNER)["session"]["state"] == "CLOSED"


@pytest.mark.parametrize("first", ["proposal", "direct", "previous"])
def test_direct_and_operator_paths_cannot_repurpose_each_others_ids(tmp_path, first):
    action = _shadow()
    with _daemon(tmp_path) as service:
        if first == "direct":
            service.request_action(action, OWNER)
            with pytest.raises(ControlPlaneError) as exc:
                _create(service, action)
            assert exc.value.code == "PROPOSAL_ACTION_ID_CONFLICT"
            return
        _create(service, action)
        if first == "proposal":
            with pytest.raises(ControlPlaneError) as exc:
                service.request_action(action, OWNER)
            assert exc.value.code == "PROPOSAL_ACTION_ID_CONFLICT"
            return
    with _daemon(tmp_path) as service:
        with pytest.raises(ControlPlaneError) as exc:
            service.request_action(action, OWNER)
        assert exc.value.code == "PROPOSAL_ACTION_ID_CONFLICT"
        assert service.sessions.status()["total"] == 0


def test_exact_admission_retry_is_read_only_even_if_original_session_is_gone(tmp_path):
    action = _shadow()
    with _daemon(tmp_path) as first:
        first.request_action(action, OWNER)
        _wait(first, action)
        first.close_session(action.session_id, OWNER, reason="done")
        assert first.request_action(action, OWNER)["state"] == "FINISHED"
    with _daemon(tmp_path) as second:
        assert second.request_action(action, OWNER)["state"] == "FINISHED"
        conflict = action.detached()
        conflict.session_id = "must-not-adopt"
        with pytest.raises(ControlPlaneError) as exc:
            second.request_action(conflict, OWNER)
        assert exc.value.code == "ACTION_ID_CONFLICT"
        assert second.sessions.status()["total"] == 0


@pytest.mark.parametrize(
    "interrupted", ["OPERATOR_PROPOSAL_SUBMITTED", "OPERATOR_DECISION_RECEIPT_ISSUED"]
)
def test_crash_after_queue_commit_never_recreates_a_permission(tmp_path, monkeypatch, interrupted):
    action = _shadow()
    with _daemon(tmp_path) as first:
        rid = _create(first, action)["proposal"]["request_id"]
        append = first.ledger.append

        def interrupt(event_type, **params):
            if event_type == interrupted:
                raise SystemExit("simulated interruption")
            return append(event_type, **params)

        monkeypatch.setattr(first.ledger, "append", interrupt)
        with pytest.raises(SystemExit):
            _decide(first, rid, tmp_path)
        _wait(first, action)
    with _daemon(tmp_path) as second:
        record = second.get_operator_proposal(rid, OWNER)["proposal"]
        assert record["state"] == "TERMINAL"
        assert record["decision_receipt"] is None
        reader = DaemonClient()
        monkeypatch.setattr(
            reader, "call", lambda method, params: second.get_operator_proposal(**params, peer=OWNER)
        )
        assert reader.get_operator_proposal(
            rid, expected_daemon_instance_id=record["daemon_instance_id"]
        )["proposal"] == record
        assert _create(second, action)["command_dispatched"] is True
        assert second.list_pending_operator_proposals(OWNER)["count"] == 0
        assert len(second.ledger.events(event_type="PERMIT_REGISTERED")) == 1
        assert len(second.ledger.events(event_type="ACTION_SUBMITTED")) == 1


@pytest.mark.parametrize(
    "field",
    [
        "action_id",
        "origin",
        "request_id",
        "intent",
        "permit",
        "signature",
        "nonce",
        "enrollment",
        "duplicate",
    ],
)
def test_integrity_fault_cannot_reassign_a_historical_decision(tmp_path, monkeypatch, field):
    action = _shadow()
    with _daemon(tmp_path) as first:
        rid = _create(first, action)["proposal"]["request_id"]
        _decide(first, rid, tmp_path)
        _wait(first, action)
    with _daemon(tmp_path) as second:
        read = second.ledger.events

        def inject(**params):
            events = read(**params)
            if params.get("entity_kind") == "OPERATOR_PROPOSAL":
                if field == "action_id":
                    events[0].payload["action"]["action_id"] = "another"
                elif field == "origin":
                    events[0].payload["proposal"]["origin"]["uid"] = OTHER.uid
                elif field == "request_id":
                    events[-1].payload["request_id"] = "other"
                elif field == "intent":
                    events[0].payload["action"]["arguments"]["delta_raw"] += 1
                elif field == "permit":
                    next(
                        event for event in events if event.event_type.endswith("PERMIT_ISSUED")
                    ).payload["permit_id"] = "mismatch"
                elif field == "duplicate":
                    events.append(events[-1])
                else:
                    key = {
                        "signature": "signature_b64",
                        "nonce": "challenge_nonce",
                        "enrollment": "operator_enrollment_id",
                    }[field]
                    events[-1].payload["decision_receipt"][key] = "other"
            return events

        monkeypatch.setattr(second.ledger, "events", inject)
        with pytest.raises(ControlPlaneError) as exc:
            second.get_operator_proposal(rid, OWNER)
        assert exc.value.code == "LEDGER_UNAVAILABLE"


def test_declined_decision_closes_owned_session_only_once(tmp_path):
    with _daemon(tmp_path) as service:
        action = _shadow()
        rid = _create(service, action)["proposal"]["request_id"]
        _decide(service, rid, tmp_path, "DECLINE")
        assert service.get_session(action.session_id, OWNER)["session"]["state"] == "CLOSED"
        assert _create(service, action)["decision"] == "DECLINED"
        assert len(service.ledger.events(event_type="SESSION_CLOSED")) == 1


@pytest.mark.parametrize("value", [None, True, 42, [], "  ", {"x": "nested"}])
def test_reference_fields_cannot_change_type_before_review(tmp_path, value):
    with _daemon(tmp_path) as service:
        with pytest.raises(ControlPlaneError) as exc:
            _create(service, _shadow(), reference={"mission_id": value})
        assert exc.value.code == "INVALID_CLIENT_REFERENCE"
        assert service.sessions.status()["total"] == 0


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("parameters", []),
        ("parameters", "bad"),
        ("parameters", None),
        ("title", 5),
        ("risk_tier", {}),
        ("summary", False),
    ],
)
def test_malformed_cards_do_not_create_unreviewable_pending_actions(tmp_path, key, value):
    with _daemon(tmp_path) as service:
        with pytest.raises(ControlPlaneError) as exc:
            _create(service, _shadow(), display={key: value})
        assert exc.value.code == "INVALID_PROPOSAL_DISPLAY"
        assert service.sessions.status()["total"] == 0


def test_retries_cannot_move_a_session_to_another_host(tmp_path):
    with _daemon(tmp_path) as service:
        action = _shadow()
        service.sessions.adopt_action(action, OWNER)
        action.agent_framework = "another"
        with pytest.raises(ControlPlaneError) as exc:
            service.request_action(action, OWNER)
        assert exc.value.code == "SESSION_FRAMEWORK_MISMATCH"


@pytest.mark.parametrize("profile", ["harness", "compat"])
async def test_model_approval_read_respects_original_mode_and_strips_signature(tmp_path, profile):
    from unittest.mock import Mock

    from rosclaw.mcp.adapters.runtime_client import RuntimeClient

    with _daemon(tmp_path) as first:
        rid = _create(first, _shadow())["proposal"]["request_id"]
        _decide(first, rid, tmp_path, "DECLINE")
    with _daemon(tmp_path) as second:
        daemon = Mock()
        daemon.get_operator_proposal.return_value = second.get_operator_proposal(rid, OWNER)
        client = RuntimeClient(
            project_root=tmp_path,
            robot_id="rh56-test",
            runtime_profile={},
            daemon_client=daemon,
            tool_profile=profile,
        )
        data = await client.get_approval_status(rid)
        assert data["execution_mode"] == "SHADOW"
        assert data["proposal"]["state"] == "DECLINED"
        assert "signature_b64" not in str(data)
        assert "challenge_nonce" not in str(data)
        assert data["usable_for_real_execution"] is False


@pytest.mark.parametrize("first", ["proposal", "direct"])
def test_inflight_direct_and_operator_admission_are_mutually_exclusive(
    tmp_path, monkeypatch, first
):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    with _daemon(tmp_path) as service, ThreadPoolExecutor(max_workers=2) as pool:
        action = _shadow()
        entered, release = threading.Event(), threading.Event()
        write = service.ledger.append
        pause = "OPERATOR_PROPOSAL_CREATED" if first == "proposal" else "ACTION_SUBMITTED"

        def append(event_type, **params):
            if event_type == pause:
                entered.set()
                assert release.wait(4)
            return write(event_type, **params)

        monkeypatch.setattr(service.ledger, "append", append)

        def create():
            return _create(service, action)

        def request():
            return service.request_action(action, OWNER)

        initial, later = (create, request) if first == "proposal" else (request, create)
        winner = pool.submit(initial)
        try:
            assert entered.wait(2)
            contender = pool.submit(later)
            if first == "proposal":
                with pytest.raises(ControlPlaneError) as exc:
                    contender.result(timeout=1)
                assert exc.value.code == "PROPOSAL_ACTION_ID_CONFLICT"
        finally:
            release.set()
        winner.result(timeout=2)
        with pytest.raises(ControlPlaneError) as exc:
            contender.result(timeout=2)
        assert exc.value.code == "PROPOSAL_ACTION_ID_CONFLICT"
        assert len(service.ledger.events(event_type="OPERATOR_PROPOSAL_CREATED")) == (
            first == "proposal"
        )
        assert len(service.ledger.events(event_type="ACTION_SUBMITTED")) == (first == "direct")


def test_daemon_and_host_racing_to_release_one_session_record_one_loss(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    with _daemon(tmp_path) as service, ThreadPoolExecutor(max_workers=4) as pool:
        action = _shadow()
        _create(service, action)
        results = list(
            pool.map(
                lambda i: service.close_session(action.session_id, OWNER, reason=f"client-{i}"),
                range(8),
            )
        )
        assert all(item == results[0] for item in results)
        assert len(service.ledger.events(event_type="SESSION_CLOSED")) == 1


def test_legacy_uuid_is_queryable_without_issuing_another_challenge(tmp_path, monkeypatch):
    action = _shadow()
    legacy = "proposal_" + "6" * 32
    with _daemon(tmp_path) as first, monkeypatch.context() as stub:
        stub.setattr("rosclaw.operator.store.proposal_id", lambda _: legacy)
        assert _create(first, action)["proposal"]["request_id"] == legacy
    with _daemon(tmp_path) as second:
        reader = DaemonClient()
        monkeypatch.setattr(
            reader, "call", lambda method, params: second.get_operator_proposal(**params, peer=OWNER)
        )
        assert reader.get_operator_proposal(legacy)["proposal"]["state"] == "INVALIDATED"
        replay = _create(second, action)
        assert replay["proposal"]["request_id"] == legacy
        assert not replay["command_dispatched"]
        assert len(second.ledger.events(event_type="OPERATOR_PROPOSAL_CREATED")) == 1


@pytest.mark.parametrize("cache", ["live", "evicted", "restart"])
def test_late_retry_reconciles_existing_record_even_after_action_deadline(
    tmp_path, cache, monkeypatch
):
    action = _shadow()

    def retry(service):
        class AfterDeadline(datetime):
            @classmethod
            def now(cls, tz=None):
                return (action.deadline_at + timedelta(seconds=1)).astimezone(tz)

        # Move only the admission clock. A slow daemon boot must not consume
        # the deadline of the initial request on a loaded CI runner.
        monkeypatch.setattr("rosclaw.operator.store.datetime", AfterDeadline)
        assert _create(service, action)["decision"] == "CANCELLED"
        stale = _shadow("never-admitted")
        stale.deadline_at = action.deadline_at
        with pytest.raises(ControlPlaneError) as exc:
            _create(service, stale)
        assert exc.value.code == "ACTION_DEADLINE_EXPIRED"

    with _daemon(tmp_path) as first:
        action.deadline_at = datetime.now(UTC) + timedelta(seconds=60)
        proposal = _create(first, action)["proposal"]
        rid = proposal["request_id"]
        first.cancel_operator_proposal(
            rid, OWNER, expected_daemon_instance_id=proposal["daemon_instance_id"]
        )
        if cache == "evicted":
            _create(first, _shadow("two"))
        if cache != "restart":
            retry(first)
            return
    with _daemon(tmp_path) as second:
        retry(second)


def test_stale_record_cannot_be_invalidated_by_a_later_misbound_retry(tmp_path):
    with _daemon(tmp_path) as first:
        action = _shadow()
        action.deadline_at = datetime.now(UTC) - timedelta(seconds=1)
        with pytest.raises(ControlPlaneError) as exc:
            _create(first, action)
        assert exc.value.code == "ACTION_DEADLINE_EXPIRED"
        assert first.sessions.status()["total"] == 0
        assert not first.ledger.events(entity_kind="OPERATOR_PROPOSAL")


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "display",
        "identity",
        "action_id",
        "proposal_id",
        "time",
        "generation",
        "unbound",
        "extra",
        "active",
        "arguments",
        "lease",
        "verification",
        "risk",
    ],
)
async def test_mcp_late_reply_validates_the_original_record_before_read_only_reconciliation(
    tmp_path, change
):
    from unittest.mock import Mock

    from rosclaw.mcp.adapters.runtime_client import RuntimeClient
    from rosclaw.mcp.schemas.common import MCPError

    action = _action("local-stub")
    with _daemon(tmp_path) as first:
        first.runtime.action_gateway.register_executor(
            "rh56.finger.move", ExecutionMode.REAL, _executor
        )
        initial = _create(first, action)["proposal"]
        rid = initial["request_id"]
        _decide(first, rid, tmp_path)
        _wait(first, action)
    with _daemon(tmp_path) as second:
        daemon = Mock()
        response = second.get_operator_proposal(rid, OWNER)
        record = response["proposal"]
        identity = second.daemon_identity_dict()
        if change != "none" and change != "active":
            # Also exercise mismatched facts within the original generation.
            identity["daemon_instance_id"] = record["daemon_instance_id"]
        if change == "active":
            record["state"] = "SUBMITTED"
        elif change == "display":
            record["display"]["title"] = "Substitution"
        elif change == "identity":
            identity["daemon_key_id"] = "new"
        elif change == "action_id":
            record["action_id"] = "other"
        elif change == "proposal_id":
            record["request_id"] = "other"
        elif change == "generation":
            record["daemon_instance_id"] = "other"
        elif change == "time":
            record["expires_at"] = "2099-01-01T01:01:01Z"
        elif change == "unbound":
            record["client_reference"]["mission_id"] = "other"
        elif change == "extra":
            record["decision_receipt"]["extra"] = "forged"
        elif change == "arguments":
            action.arguments["delta_raw"] += 1
        elif change == "lease":
            action.lease_ttl_ms += 1
        elif change == "verification":
            action.verification_policy.timeout_sec += 1
        elif change == "risk":
            record["risk_class"] = "unrelated"
        daemon.get_operator_proposal.return_value = response
        daemon.daemon_identity.return_value = identity
        client = RuntimeClient(
            project_root=tmp_path, robot_id="rh56-test", runtime_profile={}, daemon_client=daemon
        )
        check = client._verify_committed_operator_acceptance(
            rid, action, initial["action_intent_hash"], initial["daemon_instance_id"], "op"
        )
        if change == "none":
            await check
        else:
            with pytest.raises(MCPError) as exc:
                await check
            assert exc.value.code == "OPERATOR_DECISION_UNKNOWN"
        assert [x[0] for x in daemon.mock_calls] == ["get_operator_proposal", "daemon_identity"]


def test_freshly_committed_proposal_cannot_poison_daemon_history(tmp_path, monkeypatch):
    from rosclaw.operator.store import proposal_id

    with _daemon(tmp_path) as service:
        action = _shadow()
        rid = proposal_id(action.action_id)
        original = service.operator_proposals.get

        def cross_boundary(key):
            try:
                return original(key)
            except ValueError:
                _create(service, action)
                raise

        monkeypatch.setattr(service.operator_proposals, "get", cross_boundary)
        try:
            assert service.get_operator_proposal(rid, OWNER)["proposal"]["state"] == "CREATED"
        except ControlPlaneError as exc:
            assert exc.code in {"PROPOSAL_CREATION_PENDING", "PROPOSAL_NOT_FOUND"}
        assert not service._ledger_write_failed
        assert service.get_operator_proposal(rid, OWNER)["proposal"]["state"] == "CREATED"


def test_session_loss_during_admission_cannot_leave_live_consent(tmp_path, monkeypatch):
    with _daemon(tmp_path) as service:
        action = _shadow()
        append = service.ledger.append

        def close_before_commit(event_type, **payload):
            if event_type == "OPERATOR_PROPOSAL_CREATED":
                service.close_session(action.session_id, OWNER, reason="lost-ack")
            return append(event_type, **payload)

        monkeypatch.setattr(service.ledger, "append", close_before_commit)
        try:
            result = _create(service, action)
        except ControlPlaneError as exc:
            assert exc.code == "SESSION_NOT_ACTIVE"
        else:
            assert result["proposal"]["state"] == "INVALIDATED"
        assert service.list_pending_operator_proposals(OWNER)["count"] == 0
        assert len(service.ledger.events(event_type="OPERATOR_PROPOSAL_INVALIDATED")) == 1


@pytest.mark.parametrize("armed", [False, True])
def test_shadow_review_consumes_its_bound_permit_without_arming_the_daemon(tmp_path, armed):
    with _daemon(tmp_path) as service:
        if armed:
            service.arm_runtime("fixture", OWNER)
        action = _shadow()
        rid = _create(service, action)["proposal"]["request_id"]
        decision = _decide(service, rid, tmp_path)
        assert decision["permit_exposed"] is False
        _wait(service, action)
        status = service.get_runtime_status(OWNER)
        assert status["hardware_actions_executed"] == 0
        assert status["supervision_state"] == ("ARMED" if armed else "DISARMED")
        assert len(service.ledger.events(event_type="RUNTIME_ARMED")) == int(armed)
        assert status["permits"]["active"] == 0
        assert status["permits"]["consumed_actions"] == 1
        events = service.ledger.events(event_type="PERMIT_CONSUMED")
        assert len(events) == 1 and events[0].payload["action_id"] == action.action_id


def test_shadow_review_does_not_clear_estop_or_create_permit(tmp_path):
    with _daemon(tmp_path) as service:
        action = _shadow()
        rid = _create(service, action)["proposal"]["request_id"]
        service.disarm_runtime("stop fixture", OWNER)
        assert service.get_runtime_status(OWNER)["supervision_state"] == "ESTOPPED"
        with pytest.raises(ControlPlaneError) as err:
            _decide(service, rid, tmp_path)
        assert err.value.code == "EMERGENCY_STOP_LATCHED"
        assert service.get_runtime_status(OWNER)["supervision_state"] == "ESTOPPED"
        assert not service.ledger.events(event_type="PERMIT_REGISTERED")
        assert not service.ledger.events(event_type="ACTION_SUBMITTED")


def test_shadow_review_audit_rollback_never_disarms_other_work(tmp_path, monkeypatch):
    with _daemon(tmp_path) as service:
        action = _shadow()
        rid = _create(service, action)["proposal"]["request_id"]
        service.arm_runtime("fixture", OWNER)
        append = service._append_operator_event

        def fail(event, *args, **kw):
            if event == "OPERATOR_PROPOSAL_SUBMITTED":
                raise RuntimeError("failed submission audit")
            return append(event, *args, **kw)

        monkeypatch.setattr(service, "_append_operator_event", fail)
        with pytest.raises(ControlPlaneError):
            _decide(service, rid, tmp_path)
        _wait(service, action)
        status = service.get_runtime_status(OWNER)
        assert status["supervision_state"] == "ARMED"
        assert not status["emergency_stop_requests"]
        assert status["hardware_actions_executed"] == 0


def test_shadow_permit_cannot_authorize_real_action_even_before_consumption(tmp_path, monkeypatch):
    from copy import deepcopy

    with _daemon(tmp_path) as service:
        action = _shadow()
        rid = _create(service, action)["proposal"]["request_id"]
        original = service.request_action

        def inspect(envelope, *args, **kw):
            real = deepcopy(envelope)
            real.execution_mode = ExecutionMode.REAL
            denied = service.permits.authorize(real, OWNER)
            assert not denied.allowed
            assert service.permits.status()["consumed_actions"] == 0
            return original(envelope, *args, **kw)

        monkeypatch.setattr(service, "request_action", inspect)
        _decide(service, rid, tmp_path)
        _wait(service, action)
        assert service.permits.status()["consumed_actions"] == 1
        assert service.get_runtime_status(OWNER)["supervision_state"] == "DISARMED"


def test_shadow_review_checks_revocation_at_dispatch(tmp_path, monkeypatch):
    with _daemon(tmp_path) as service:
        action = _shadow()
        rid = _create(service, action)["proposal"]["request_id"]
        admit = service._admit_executor_dispatch

        def revoke(job):
            service.permits.revoke_all(reason="fixture generation retired")
            return admit(job)

        monkeypatch.setattr(service, "_admit_executor_dispatch", revoke)
        _decide(service, rid, tmp_path)
        result = _wait(service, action)
        assert result["error_code"] == "PERMIT_REVOKED"
        assert result["receipt"]["verification_result"]["executor_dispatch_started"] is False
        assert service.get_runtime_status(OWNER)["supervision_state"] == "DISARMED"


def test_elapsed_approval_window_only_reconciles_one_committed_shadow_action(tmp_path):
    """Let a real clock cross expiry with one accepted and one pending proposal."""
    from rosclaw.operator.protocol import checked_acceptance

    action = _shadow("committed")
    dispatched = []

    def execute(envelope):
        dispatched.append(envelope.action_id)
        return _executor(envelope)

    with _daemon(tmp_path) as service:
        service.runtime.action_gateway.register_executor(
            action.capability_id, ExecutionMode.SHADOW, execute
        )
        identity = make_identity(tmp_path / "operator")
        service.register_operator_enrollment(
            identity.enrollment_id,
            public_key_pem=identity.public_key_pem,
            operator_uid=identity.uid,
            peer=OWNER,
        )

        def prepare(envelope):
            proposal = service.create_operator_proposal(
                envelope,
                display=CARD,
                peer=OWNER,
                ttl_sec=5,
                session_creation_id="test-" + envelope.action_id,
            )["proposal"]
            request_id = proposal["request_id"]
            challenge = service.get_operator_challenge(request_id, OWNER)["challenge"]
            return proposal, {
                "decision": "ACCEPT",
                "principal_id": "op",
                "channel": "test",
                "reason": "test",
                "peer": OWNER,
                "proof": build_proof(identity, challenge, "ACCEPT"),
            }

        initial, accepted = prepare(action)
        rid = initial["request_id"]
        first = service.decide_operator_proposal(rid, **accepted)
        terminal = _wait(service, action)
        assert terminal["receipt"]["final_state"] == "COMPLETED"
        assert terminal["receipt"]["evidence_domain"] == "SHADOW"
        never = _shadow("uncommitted")
        pending, delayed = prepare(never)
        expires = datetime.fromisoformat(pending["expires_at"])
        time.sleep(max(0, (expires - datetime.now(UTC)).total_seconds()) + 0.01)
        assert datetime.now(UTC) >= expires >= datetime.fromisoformat(initial["expires_at"])
        with pytest.raises(ControlPlaneError):
            service.decide_operator_proposal(pending["request_id"], **delayed)
        assert (
            service.get_operator_proposal(pending["request_id"], OWNER)["proposal"]["state"]
            == "EXPIRED"
        )
        with pytest.raises(ControlPlaneError) as missing:
            service.get_action_status(never.action_id, OWNER)
        assert missing.value.code == "ACTION_NOT_FOUND"
        before = len(service.ledger.events())
        history = service.get_operator_proposal(rid, OWNER)
        assert history["permit_exposed"] is False
        stored = history["proposal"]
        assert stored["state"] == "TERMINAL"
        receipt = checked_acceptance(
            stored,
            service.daemon_identity_dict(),
            action,
            request_id=rid,
            intent_hash=initial["action_intent_hash"],
            generation=initial["daemon_instance_id"],
            principal="op",
        )
        assert receipt.to_dict() == first["decision_receipt"]
        assert stored["action_ref"] == terminal["action_ref"]
        assert len(service.ledger.events()) == before
        assert len(service.ledger.events(event_type="ACTION_SUBMITTED")) == 1
        assert dispatched == [action.action_id]
