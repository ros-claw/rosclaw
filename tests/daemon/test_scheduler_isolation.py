"""An unrelated ledger operation must not own the live supervision clock."""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from rosclaw.daemon.ledger import DaemonLedger
from rosclaw.daemon.protocol import PeerCredentials
from rosclaw.daemon.service import ControlPlaneError, DaemonControlPlane
from rosclaw.kernel import ActionExecutionResult, ActionState, EvidenceLevel
from tests.daemon.test_sessions import _action, _runtime, _wait_state

OWNER = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())


@pytest.mark.parametrize(
    "phase",
    [
        "RECOVERY_REQUIRED",
        "RECOVERY_ACKNOWLEDGED",
        "LOOKUP",
        "ACTION_SUBMITTED",
        "ACTION_STARTED",
        "ACTION_TERMINAL",
        "QUEUED_CANCEL",
        "QUEUED_EXPIRY",
        "SESSION_LOST",
        "PERMIT_REGISTERED",
    ],
)
@pytest.mark.parametrize("renew", [True, False])
def test_other_action_cannot_stall_supervision(tmp_path, monkeypatch, phase, renew):
    runtime = _runtime()
    started, release, blocked, resume = (threading.Event() for _ in range(4))
    active = _action("active", ttl_ms=500, deadline_sec=10)
    active.renew_interval_ms = 100
    other = _action("other", session_id="other-owner", ttl_ms=5000, deadline_sec=10)
    other.body_id = "other-body"
    dispatched = []

    def execute(action):
        dispatched.append(action.action_id)
        if action.action_id == active.action_id:
            started.set()
            assert release.wait(5)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED, evidence_level=EvidenceLevel.TASK_VERIFIED
        )

    runtime.action_gateway.register_executor(active.capability_id, active.execution_mode, execute)
    with DaemonLedger(tmp_path / "state/ledger") as ledger:
        queued = phase.startswith("QUEUED")
        service = DaemonControlPlane(runtime=runtime, ledger=ledger, max_workers=1 if queued else 2)
        append, events = ledger._append_locked, ledger.events

        def wait():
            blocked.set()
            assert resume.wait(4)

        def write(kind, **kw):
            if kind == phase and (phase == "PERMIT_REGISTERED" or phase.startswith("RECOVERY_")):
                wait()
            if (
                kw["entity_id"] == other.action_id
                and kind == ("ACTION_TERMINAL" if queued else phase)
            ) or (kind == phase == "SESSION_LOST" and kw["entity_id"] == other.session_id):
                wait()
            return append(kind, **kw)

        def read(**kw):
            if phase == "LOOKUP" and kw.get("entity_id") == other.action_id:
                wait()
            return events(**kw)

        service.start()
        try:
            ticket = service.request_action(active, OWNER)
            assert started.wait(1)
            monkeypatch.setattr(ledger, "_append_locked", write)
            monkeypatch.setattr(ledger, "events", read)
            with ThreadPoolExecutor(3) as pool:
                if queued:
                    service.request_action(other, OWNER)
                    if phase == "QUEUED_CANCEL":
                        request = pool.submit(service.cancel_action, other.action_id, OWNER)
                    else:
                        with service._lock:
                            service._jobs[other.action_id].lease_expires_monotonic = 0
                elif phase == "RECOVERY_REQUIRED":
                    request = pool.submit(service._record_recovery, ["incident"])
                elif phase == "RECOVERY_ACKNOWLEDGED":
                    service._record_recovery(["incident"])
                    review = service.get_runtime_status(OWNER)["recovery_review_id"]
                    request = pool.submit(
                        service.acknowledge_recovery, "inspected", OWNER, review_id=review
                    )
                elif phase == "PERMIT_REGISTERED":
                    service.arm_runtime("fixture", OWNER)
                    service.sessions.adopt_action(other, OWNER)
                    request = pool.submit(
                        service.issue_execution_permit,
                        other,
                        principal_id="fixture",
                        target_peer_uid=OWNER.uid,
                        expires_in_sec=5,
                        reason="test",
                        peer=OWNER,
                    )
                elif phase == "SESSION_LOST":
                    service.sessions.adopt_action(other, OWNER).expires_monotonic = 0
                else:
                    request = pool.submit(service.request_action, other, OWNER)
                try:
                    assert blocked.wait(1)
                    if renew:
                        for _ in range(8):
                            time.sleep(0.1)
                            result = pool.submit(
                                service.renew_action_lease,
                                active.action_id,
                                active.session_id,
                                OWNER,
                                expected_action_ref=ticket["action_ref"],
                            ).result(timeout=0.3)
                            assert result["action_lease"]["active"]
                        assert not runtime.emergency_stop_latched
                    else:
                        deadline = time.monotonic() + 1.2
                        while not runtime.emergency_stop_latched and time.monotonic() < deadline:
                            time.sleep(0.01)
                        assert runtime.emergency_stop_latched
                    if phase == "ACTION_TERMINAL" or queued:
                        assert runtime.action_gateway.get_receipt(other.action_id) is None
                        pending = pool.submit(service.get_action_status, other.action_id, OWNER)
                        assert pending.result(timeout=0.3)["receipt"] is None
                    else:
                        assert other.action_id not in dispatched
                finally:
                    resume.set()
                    release.set()
                if phase == "PERMIT_REGISTERED" and not renew:
                    with pytest.raises(ControlPlaneError) as error:
                        request.result(timeout=2)
                    assert error.value.code == "EMERGENCY_STOP_LATCHED"
                elif phase not in {"QUEUED_EXPIRY", "SESSION_LOST"}:
                    request.result(timeout=2)
            result = _wait_state(service, active.action_id, OWNER, "FINISHED")
            assert result["final_state"] == ("COMPLETED" if renew else "TIMED_OUT")
            assert result["action_lease"]["renewal_count"] == (8 if renew else 0)
            if phase.startswith("RECOVERY_"):
                status = service.get_runtime_status(OWNER)
                assert status["recovery"]["required"] == (phase == "RECOVERY_REQUIRED")
                assert len(events(event_type=phase)) == 1
                return
            if phase == "PERMIT_REGISTERED":
                assert service.permits.status()["active"] == int(renew)
                assert len(events(event_type="PERMIT_REVOKED")) == int(not renew)
                return
            if phase == "SESSION_LOST":
                assert len(events(event_type="SESSION_LOST")) == 1
                return
            state = "CANCELLED" if phase == "QUEUED_CANCEL" else "FINISHED"
            outcome = _wait_state(service, other.action_id, OWNER, state)
            if queued:
                assert other.action_id not in dispatched
                assert outcome["final_state"] == (
                    "CANCELLED" if phase == "QUEUED_CANCEL" else "TIMED_OUT"
                )
            assert dispatched.count(active.action_id) == 1
            assert dispatched.count(other.action_id) <= 1
            assert len(events(event_type="ACTION_TERMINAL")) == 2
        finally:
            resume.set()
            release.set()
            service.close()


@pytest.mark.parametrize("fault", [None, "ACTION_STARTED", "ACTION_TERMINAL"])
def test_concurrent_cancel_during_start_has_one_writer(tmp_path, monkeypatch, fault):
    db = tmp_path / "state/ledger"
    action = _action("cancel-start", ttl_ms=5000)
    runtime = _runtime()
    dispatch = []
    runtime.action_gateway.register_executor(
        action.capability_id, action.execution_mode, dispatch.append
    )
    blocked, resume, waiting = (threading.Event() for _ in range(3))
    with DaemonLedger(db) as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        append = ledger.append
        wait_for = service._transition.wait_for
        waiters = set()

        def write(kind, **kw):
            if kind == "ACTION_STARTED":
                blocked.set()
                assert resume.wait(4)
            if kind == fault:
                raise OSError("injected ledger failure")
            return append(kind, **kw)

        def wait(predicate, timeout=None):
            if not predicate():
                waiters.add(threading.get_ident())
                if len(waiters) == 2:
                    waiting.set()
            return wait_for(predicate, timeout)

        service.start()
        monkeypatch.setattr(ledger, "append", write)
        monkeypatch.setattr(service._transition, "wait_for", wait)
        try:
            service.request_action(action, OWNER)
            assert blocked.wait(1)
            with ThreadPoolExecutor(2) as pool:
                cancels = [
                    pool.submit(service.cancel_action, action.action_id, OWNER) for _ in range(2)
                ]
                try:
                    assert waiting.wait(1)
                    assert not any(c.done() for c in cancels)
                    assert service.get_action_status(action.action_id, OWNER)["receipt"] is None
                finally:
                    resume.set()
                for cancel in cancels:
                    if fault:
                        with pytest.raises(ControlPlaneError) as error:
                            cancel.result(timeout=2)
                        assert error.value.code == "LEDGER_UNAVAILABLE"
                    else:
                        result = cancel.result(timeout=2)
                        assert result["cancelled"]
                        assert result["receipt"]["final_state"] == "CANCELLED"
            assert not dispatch
            events = ledger.events(entity_kind="ACTION", entity_id=action.action_id)
            assert [event.event_type for event in events] == [
                kind
                for kind in ("ACTION_SUBMITTED", "ACTION_STARTED", "ACTION_TERMINAL")
                if kind != fault
            ]
        finally:
            resume.set()
            service.close()
    if fault is None:
        with DaemonLedger(db) as ledger:
            restored = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
            restored.start()
            try:
                assert (
                    restored.get_action_status(action.action_id, OWNER)["receipt"]
                    == result["receipt"]
                )
            finally:
                restored.close()


def test_session_closed_during_admission_cannot_start(tmp_path, monkeypatch):
    action = _action("in-flight", ttl_ms=5000)
    blocked, resume = threading.Event(), threading.Event()
    runtime = _runtime()
    dispatch = []
    runtime.action_gateway.register_executor(
        action.capability_id, action.execution_mode, dispatch.append
    )
    with DaemonLedger(tmp_path / "state/ledger") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        append = ledger.append

        def write(kind, **kw):
            if kind == "ACTION_SUBMITTED":
                blocked.set()
                assert resume.wait(4)
            return append(kind, **kw)

        service.start()
        monkeypatch.setattr(ledger, "append", write)
        try:
            with ThreadPoolExecutor(2) as pool:
                first = pool.submit(service.request_action, action, OWNER)
                try:
                    assert blocked.wait(1)
                    duplicate = pool.submit(service.request_action, action, OWNER)
                    with pytest.raises(ControlPlaneError) as error:
                        service.get_action_status(action.action_id, OWNER)
                    assert error.value.code == "OUTCOME_UNKNOWN"
                    service.close_session(action.session_id, OWNER)
                finally:
                    resume.set()
                assert (
                    first.result(timeout=2)["action_ref"]
                    == duplicate.result(timeout=2)["action_ref"]
                )
            assert (
                _wait_state(service, action.action_id, OWNER, "FINISHED")["final_state"]
                == "ORPHANED"
            )
            assert not dispatch
            assert [
                event.event_type
                for event in ledger.events(entity_kind="ACTION", entity_id=action.action_id)
            ] == ["ACTION_SUBMITTED", "ACTION_TERMINAL"]
        finally:
            resume.set()
            service.close()


@pytest.mark.parametrize("write_fails", [False, True])
@pytest.mark.parametrize("already_authorized", [False, True])
def test_same_body_cannot_dispatch_while_previous_result_is_uncertain(
    tmp_path, monkeypatch, already_authorized, write_fails
):
    """Exercise the REAL policy with a local fixture executor and no driver."""
    from datetime import UTC, datetime, timedelta

    from rosclaw.daemon.permits import ExecutionPermit, PermitAuthority, action_intent_hash
    from tests.daemon.test_server import _real_action
    from tests.daemon.test_server import _runtime as fake_runtime

    first, second = (_real_action(action_id=key, approval_id="fixture") for key in ("one", "two"))
    runtime = fake_runtime()
    first_dispatch, second_ready = threading.Event(), threading.Event()
    submit = runtime.submit_action

    def submit_action(action, **kwargs):
        if action.action_id == second.action_id:
            second_ready.set()
            assert blocked.wait(3)
        return submit(action, **kwargs)

    monkeypatch.setattr(runtime, "submit_action", submit_action)
    blocked, resume = threading.Event(), threading.Event()
    dispatch = []

    def execute(action):
        dispatch.append(action.action_id)
        if action.action_id == first.action_id:
            first_dispatch.set()
            if already_authorized:
                assert second_ready.wait(3)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.DRIVER_CONFIRMED,
            authorization_decision={"authorized": True},
            dispatch_result={"accepted": True},
            driver_ack={"acknowledged": True},
        )

    runtime.action_gateway.register_executor(first.capability_id, first.execution_mode, execute)
    with DaemonLedger(tmp_path / "state/ledger") as ledger:
        permits = PermitAuthority(ledger=ledger)
        permits.register(
            ExecutionPermit(
                permit_id="fixture",
                principal_id="operator-1",
                peer_uid=OWNER.uid,
                body_id=first.body_id,
                body_snapshot_hash=first.body_snapshot_hash,
                capabilities=(first.capability_id,),
                action_intent_hash=action_intent_hash(first),
                expires_at=datetime.now(UTC) + timedelta(minutes=1),
                max_uses=2,
            )
        )
        service = DaemonControlPlane(runtime=runtime, ledger=ledger, permits=permits)
        append = ledger.append

        def write(kind, **kw):
            if kind == "ACTION_TERMINAL" and kw["entity_id"] == first.action_id:
                blocked.set()
                assert resume.wait(4)
                if write_fails:
                    raise OSError("first result could not be persisted")
            return append(kind, **kw)

        service.start()
        try:
            service.arm_runtime("local fixture", OWNER)
            monkeypatch.setattr(ledger, "append", write)
            service.request_action(first, OWNER)
            assert first_dispatch.wait(1)
            if not already_authorized:
                assert blocked.wait(1)
            service.request_action(second, OWNER)
            status = _wait_state(service, second.action_id, OWNER, "FINISHED")
            assert dispatch == [first.action_id]
            assert status["final_state"] == "BLOCKED"
            assert status["error_code"] == "BODY_OUTCOME_PENDING"
            assert len(ledger.events(event_type="PERMIT_CONSUMED")) == 1 + int(already_authorized)
            resume.set()
            outcome = _wait_state(service, first.action_id, OWNER, "FINISHED")
            if not write_fails:
                assert outcome["final_state"] == "COMPLETED"
                assert not runtime.emergency_stop_latched
                assert not service._physical_owners
                if not already_authorized:
                    third = _real_action(action_id="three", approval_id="fixture")
                    service.request_action(third, OWNER)
                    assert (
                        _wait_state(service, third.action_id, OWNER, "FINISHED")["final_state"]
                        == "COMPLETED"
                    )
                    assert dispatch == [first.action_id, third.action_id]
                return
            assert outcome["error_code"] == "DAEMON_LEDGER_TERMINAL_WRITE_FAILED"
            assert runtime.emergency_stop_latched
            assert service.get_runtime_status(OWNER)["recovery"]["real_action_ids"] == [
                first.action_id
            ]
        finally:
            resume.set()
            service.close()


@pytest.mark.parametrize("mode", ["shadow", "real", "deadline", "closed"])
def test_slow_submission_never_spends_unreviewed_shadow_lease_before_commit(
    tmp_path, monkeypatch, mode
):
    from tests.daemon.test_server import _real_action

    runtime = _runtime()
    db = tmp_path / "state/ledger"
    action = _action("slow", ttl_ms=500, deadline_sec=0.5 if mode == "deadline" else 5)
    if mode == "real":
        action = _real_action(action_id="slow")
        action.lease_ttl_ms = 500
    action.renew_interval_ms = 100
    dispatch = []

    def execute(a):
        dispatch.append(a.action_id)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED, evidence_level=EvidenceLevel.TASK_VERIFIED
        )

    runtime.action_gateway.register_executor(action.capability_id, action.execution_mode, execute)
    with DaemonLedger(db) as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        append = ledger.append

        def write(kind, **kw):
            if kind == "ACTION_SUBMITTED":
                time.sleep(0.65)
                if mode == "closed":
                    service.close_session(action.session_id, OWNER)
            return append(kind, **kw)

        service.start()
        monkeypatch.setattr(ledger, "append", write)
        try:
            ticket = service.request_action(action, OWNER)
            status = _wait_state(service, action.action_id, OWNER, "FINISHED")
            assert (
                status["error_code"]
                == {
                    "shadow": None,
                    "real": "ACTION_LEASE_EXPIRED",
                    "deadline": "ACTION_DEADLINE_EXPIRED",
                    "closed": "AGENT_SESSION_LOST",
                }[mode]
            )
            assert status["action_lease"]["renewal_count"] == 0
            assert status["action_lease"]["expires_at"] == ticket["action_lease"]["expires_at"]
            assert dispatch == (["slow"] if mode == "shadow" else [])
            if mode == "shadow":
                assert status["final_state"] == "COMPLETED"
                assert ticket["submitted_at"] < ticket["action_lease"]["activated_at"]
        finally:
            service.close()
    with DaemonLedger(db) as ledger:
        restored = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        restored.start()
        try:
            assert restored.get_action_status(action.action_id, OWNER) == status
        finally:
            restored.close()


@pytest.mark.parametrize("cause", ["close", "expired", "revocation_failure"])
def test_permit_cannot_escape_a_late_issuance(tmp_path, monkeypatch, cause):
    runtime = _runtime()
    action = _action("slow-permit", ttl_ms=5000)
    runtime.action_gateway.register_executor(
        action.capability_id, action.execution_mode, lambda _: pytest.fail("no dispatch")
    )
    with DaemonLedger(tmp_path / "state/ledger") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        append = ledger.append
        service.start()
        try:
            service.arm_runtime("fixture", OWNER)
            session = service.sessions.adopt_action(action, OWNER)

            def write(kind, **kw):
                if kind == "PERMIT_REVOKED" and cause == "revocation_failure":
                    raise OSError("lost revocation write")
                result = append(kind, **kw)
                if kind == "PERMIT_REGISTERED":
                    if cause == "expired":
                        session.expires_monotonic = 0
                    else:
                        service.sessions.close_once(
                            action.session_id, OWNER, reason="fixture", creation_id=None
                        )
                return result

            monkeypatch.setattr(ledger, "append", write)
            with pytest.raises(ControlPlaneError) as error:
                service.issue_execution_permit(
                    action,
                    principal_id="fixture",
                    target_peer_uid=OWNER.uid,
                    expires_in_sec=5,
                    reason="test",
                    peer=OWNER,
                )
            assert error.value.code in (
                {"LEDGER_UNAVAILABLE"}
                if cause == "revocation_failure"
                else {"SESSION_NOT_ACTIVE", "SESSION_EXPIRED"}
            )
            assert service.permits.status()["active"] == 0
            assert service.permits.status()["revoked"] == 1
            assert not ledger.events(event_type="PERMIT_CONSUMED")
            assert service.get_runtime_status(OWNER)["ledger"]["write_failed"] == (
                cause == "revocation_failure"
            )
        finally:
            service.close()


@pytest.mark.parametrize("outcome", ["committed", "ack_failed", "terminal_failed"])
def test_recovery_ack_cannot_erase_concurrent_incident(tmp_path, monkeypatch, outcome):
    blocked, release, second_started = (threading.Event() for _ in range(3))
    with DaemonLedger(tmp_path / "state/ledger") as ledger, ThreadPoolExecutor(3) as pool:
        service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        service.start()
        service._record_recovery(["first"])
        token = service.get_runtime_status(OWNER)["recovery_review_id"]
        append = ledger.append

        def delay(kind, **kwargs):
            if kind == "RECOVERY_ACKNOWLEDGED":
                blocked.set()
                assert release.wait(4)
                if outcome == "ack_failed":
                    raise OSError("ack failed")
            return append(kind, **kwargs)

        def record_second():
            second_started.set()
            if outcome == "terminal_failed":
                # A failed terminal append sets the fence immediately, even
                # while the review writer is committing the earlier incident.
                with service._lock:
                    service._mark_ledger_failure_locked(OSError("terminal failed"))
                    service._merge_recovery_requirement_locked(["second"], ["second"])
            else:
                service._record_recovery(["second"])

        monkeypatch.setattr(ledger, "append", delay)
        try:
            ack = pool.submit(service.acknowledge_recovery, "reviewed", OWNER, review_id=token)
            assert blocked.wait(1)
            second = pool.submit(record_second)
            assert second_started.wait(1)
            if outcome == "terminal_failed":
                second.result(timeout=1)
            else:
                assert not second.done()
            with pytest.raises(ControlPlaneError) as denied:
                pool.submit(service.arm_runtime, "too early", OWNER).result(timeout=1)
            assert denied.value.code == "RECOVERY_REVIEW_REQUIRED"
            release.set()
            if outcome == "committed":
                assert ack.result(timeout=2)["action_ids"] == ["first"]
            else:
                with pytest.raises(ControlPlaneError) as failed:
                    ack.result(timeout=2)
                assert failed.value.code == "LEDGER_UNAVAILABLE"
            second.result(timeout=2)
            expected = ["second"] if outcome == "committed" else ["first", "second"]
            status = service.get_runtime_status(OWNER)
            assert status["recovery"]["real_action_ids"] == expected
            assert status["recovery_review_id"] != token
            assert not status["real_armed"]
            with pytest.raises(ControlPlaneError) as retry:
                service.acknowledge_recovery("retry", OWNER, review_id=token)
            assert retry.value.code == (
                "RECOVERY_REVIEW_CHANGED" if outcome == "committed" else "LEDGER_UNAVAILABLE"
            )
            assert len(ledger.events(event_type="RECOVERY_ACKNOWLEDGED")) == int(
                outcome != "ack_failed"
            )
        finally:
            release.set()
            service.close()


def test_failed_recovery_record_cannot_be_acknowledged(tmp_path, monkeypatch):
    with DaemonLedger(tmp_path / "state/ledger") as ledger:
        service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        service.start()
        append = ledger.append

        def fail(kind, **kw):
            if kind == "RECOVERY_REQUIRED":
                raise OSError("unavailable")
            return append(kind, **kw)

        monkeypatch.setattr(ledger, "append", fail)
        try:
            with pytest.raises(OSError, match="unavailable"):
                service._record_recovery(["unfinished"])
            status = service.get_runtime_status(OWNER)
            assert status["recovery"]["real_action_ids"] == ["unfinished"]
            with pytest.raises(ControlPlaneError) as failed:
                service.acknowledge_recovery(
                    "reviewed", OWNER, review_id=status["recovery_review_id"]
                )
            assert failed.value.code == "LEDGER_UNAVAILABLE"
            assert not ledger.events(entity_kind="RECOVERY")
        finally:
            service.close()
