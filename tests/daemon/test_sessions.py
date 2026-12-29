"""Agent Session, Action Lease, and watchdog fault behavior."""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest

from rosclaw.core.runtime import Runtime, RuntimeConfig
from rosclaw.daemon import service as daemon_service
from rosclaw.daemon.ledger import DaemonLedger
from rosclaw.daemon.protocol import PeerCredentials
from rosclaw.daemon.service import ControlPlaneError, DaemonControlPlane
from rosclaw.daemon.session_manager import SessionError, SessionManager
from rosclaw.kernel import (
    ActionEnvelope,
    ActionExecutionResult,
    ActionState,
    EvidenceLevel,
    ExecutionMode,
    OrphanPolicy,
    VerificationPolicy,
)


def _runtime() -> Runtime:
    return Runtime(
        RuntimeConfig(
            robot_id="lease-test",
            enable_firewall=False,
            enable_memory=False,
            enable_practice=False,
            enable_skill_manager=False,
            enable_knowledge=False,
            enable_how=False,
            enable_auto=False,
            enable_provider=False,
            enable_sense=False,
            enable_event_persistence=False,
            enable_tracing=False,
        )
    )


def _action(
    action_id: str,
    *,
    session_id: str = "session-lease",
    ttl_ms: int = 120,
    orphan_policy: OrphanPolicy = OrphanPolicy.STOP_ON_CLIENT_LOSS,
    deadline_sec: float = 5.0,
) -> ActionEnvelope:
    return ActionEnvelope(
        action_id=action_id,
        actor_id="codex-agent",
        agent_framework="codex",
        session_id=session_id,
        body_id="lease-test",
        body_snapshot_hash="sha256:lease-test",
        capability_id="fixture.long-action",
        arguments={},
        execution_mode=ExecutionMode.SHADOW,
        deadline_at=datetime.now(UTC) + timedelta(seconds=deadline_sec),
        lease_ttl_ms=ttl_ms,
        renew_interval_ms=max(100, ttl_ms - 20),
        orphan_policy=orphan_policy,
        verification_policy=VerificationPolicy(
            required_evidence=EvidenceLevel.TASK_VERIFIED,
            timeout_sec=max(0.1, deadline_sec),
        ),
    )


def _wait_state(
    service: DaemonControlPlane,
    action_id: str,
    peer: PeerCredentials,
    state: str,
    *,
    timeout_sec: float = 2.0,
) -> dict[str, object]:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        status = service.get_action_status(action_id, peer)
        if status["state"] == state:
            return status
        time.sleep(0.01)
    pytest.fail(f"action {action_id} did not reach {state}")


def _blocking_executor(
    started: threading.Event,
    release: threading.Event,
):
    def execute(_action: ActionEnvelope) -> ActionExecutionResult:
        started.set()
        assert release.wait(timeout=3.0)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            dispatch_result={"accepted": True},
            driver_ack={"acknowledged": True},
            verification_result={"verified": True},
        )

    return execute


def test_session_creation_replay_records_only_the_original_admission(tmp_path):
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("replayed-session")
    with DaemonLedger(tmp_path / "state" / "ledger") as ledger:
        service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        service.start()
        try:

            def create(attempt):
                return service.create_session(
                    session_id=action.session_id,
                    actor_id=action.actor_id,
                    agent_framework=action.agent_framework,
                    body_scope=[action.body_id],
                    capability_scope=[action.capability_id],
                    ttl_ms=10_000,
                    peer=peer,
                    creation_id=attempt,
                )

            original = create("first")
            assert original["session_created_by_request"]
            assert create("first") == original
            borrowed = create("borrow")
            assert not borrowed["session_created_by_request"]
            assert borrowed["session"] == original["session"]
            assert len(ledger.events(event_type="SESSION_CREATED")) == 1
        finally:
            service.close()


@pytest.mark.parametrize("outcome", ["committed", "closed", "expired", "failed"])
def test_session_creation_is_not_authority_before_commit(tmp_path, monkeypatch, outcome):
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("pending-session", ttl_ms=10_000)
    entered, release = threading.Event(), threading.Event()
    with DaemonLedger(tmp_path / "state" / "ledger") as ledger:
        service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        service.start()

        def create(session_id):
            return service.create_session(
                session_id=session_id,
                actor_id=action.actor_id,
                agent_framework=action.agent_framework,
                body_scope=[action.body_id],
                capability_scope=[action.capability_id],
                ttl_ms=300 if outcome == "expired" and session_id == action.session_id else 10_000,
                peer=peer,
                creation_id="first",
            )

        append = ledger.append

        def delayed(event_type, **kwargs):
            if event_type == "SESSION_CREATED":
                entered.set()
                assert release.wait(5)
                if outcome == "failed":
                    raise OSError("write failed")
            return append(event_type, **kwargs)

        try:
            create("unrelated")
            monkeypatch.setattr(ledger, "append", delayed)
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(create, action.session_id)
                try:
                    assert entered.wait(2)
                    other = pool.submit(service.heartbeat_session, "unrelated", peer)
                    assert other.result(timeout=1)["session"]["state"] == "ACTIVE"
                    for operation, args in (
                        (create, (action.session_id,)),
                        (service.request_action, (action, peer)),
                        (service.get_session, (action.session_id, peer)),
                        (service.heartbeat_session, (action.session_id, peer)),
                    ):
                        with pytest.raises(ControlPlaneError) as pending:
                            pool.submit(operation, *args).result(timeout=1)
                        assert pending.value.code == "SESSION_CREATION_PENDING"
                    if outcome == "closed":
                        with pytest.raises(ControlPlaneError) as closed:
                            pool.submit(
                                service.close_session, action.session_id, peer, creation_id="first"
                            ).result(timeout=1)
                        assert closed.value.code == "SESSION_NOT_FOUND"
                    elif outcome == "expired":
                        time.sleep(0.35)
                finally:
                    release.set()

                if outcome == "committed":
                    assert first.result(timeout=2)["session"]["state"] == "ACTIVE"
                else:
                    with pytest.raises(ControlPlaneError) as error:
                        first.result(timeout=2)
                    assert (
                        error.value.code
                        == {
                            "closed": "SESSION_CREATION_REVOKED",
                            "expired": "SESSION_EXPIRED",
                            "failed": "LEDGER_UNAVAILABLE",
                        }[outcome]
                    )
                    expected = "LOST" if outcome == "expired" else "CLOSED"
                    assert (
                        service.get_session(action.session_id, peer)["session"]["state"] == expected
                    )
                    with pytest.raises(ControlPlaneError):
                        service.request_action(action, peer)
            assert not ledger.events(event_type="ACTION_SUBMITTED")
            assert len(ledger.events(event_type="SESSION_CREATED")) == 1 + (outcome != "failed")
            assert len(ledger.events(event_type="SESSION_CLOSED")) == (outcome == "closed")
            assert len(ledger.events(event_type="SESSION_LOST")) == (outcome == "expired")
        finally:
            service.close()


def test_session_manager_enforces_uid_scope_and_monotonic_expiry() -> None:
    manager = SessionManager()
    owner = PeerCredentials(pid=11, uid=1001, gid=1001)
    other = PeerCredentials(pid=12, uid=1002, gid=1002)
    session = manager.create_session(
        session_id="session-one",
        actor_id="agent-one",
        agent_framework="codex",
        body_scope=["body-one"],
        capability_scope=["capability.one"],
        ttl_ms=300,
        peer=owner,
    )

    with pytest.raises(SessionError, match="does not own"):
        manager.heartbeat(session.session_id, other)
    expired = manager.expire_sessions(now_monotonic=session.expires_monotonic + 0.001)

    assert [item.session_id for item in expired] == [session.session_id]
    assert manager.status() == {"total": 1, "active": 0, "lost": 1, "closed": 0}


def test_cancel_fences_worker_claimed_before_dispatch(monkeypatch) -> None:
    runtime = _runtime()
    service = DaemonControlPlane(runtime=runtime)
    peer = PeerCredentials(pid=1, uid=os.geteuid(), gid=os.getegid())
    action = _action("cancel-before-dispatch", ttl_ms=2000)
    worker_claimed = threading.Event()
    allow_dispatch = threading.Event()
    dispatched = []
    run = service._run_action

    def wait_before_dispatch(job):
        worker_claimed.set()
        assert allow_dispatch.wait(3)
        return run(job)

    def execute(envelope):
        dispatched.append(envelope.action_id)
        return ActionExecutionResult(final_state=ActionState.COMPLETED)

    monkeypatch.setattr(service, "_run_action", wait_before_dispatch)
    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.SHADOW, execute)
    service.start()
    try:
        service.request_action(action, peer)
        assert worker_claimed.wait(2)
        cancelled = service.cancel_action(action.action_id, peer)
        assert cancelled["cancelled"] is True
        allow_dispatch.set()
        assert service._jobs[action.action_id].future.result(timeout=2)["final_state"] == "CANCELLED"
        assert dispatched == []
    finally:
        allow_dispatch.set()
        service.close()


def test_action_lease_expiry_requests_stop_and_overrides_late_success() -> None:
    runtime = _runtime()
    started = threading.Event()
    release = threading.Event()
    runtime.action_gateway.register_executor(
        "fixture.long-action",
        ExecutionMode.SHADOW,
        _blocking_executor(started, release),
    )
    service = DaemonControlPlane(runtime=runtime)
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("action-lease-expires")
    service.start()
    try:
        service.request_action(action, peer)
        assert started.wait(timeout=1.0)
        deadline = time.monotonic() + 2.0
        while not runtime.emergency_stop_latched and time.monotonic() < deadline:
            time.sleep(0.01)
        assert runtime.emergency_stop_latched is True
        release.set()
        status = _wait_state(service, action.action_id, peer, "FINISHED")
    finally:
        release.set()
        service.close()

    receipt = status["receipt"]
    assert isinstance(receipt, dict)
    assert receipt["final_state"] == "TIMED_OUT"
    assert receipt["usable_for_real_execution"] is False
    assert receipt["errors"][-1]["code"] == "ACTION_LEASE_EXPIRED"
    assert isinstance(receipt["safety_stop"], dict)


def test_expired_action_is_rejected_before_executor_dispatch() -> None:
    runtime = _runtime()
    dispatched = threading.Event()
    runtime.action_gateway.register_executor(
        "fixture.long-action",
        ExecutionMode.SHADOW,
        lambda _action: dispatched.set(),
    )
    service = DaemonControlPlane(runtime=runtime)
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("action-already-expired", deadline_sec=-0.01)
    service.start()
    try:
        with pytest.raises(ControlPlaneError) as rejected:
            service.request_action(action, peer)
    finally:
        service.close()

    assert rejected.value.code == "ACTION_DEADLINE_EXPIRED"
    assert dispatched.is_set() is False


def test_action_expired_in_queue_never_reaches_executor() -> None:
    runtime = _runtime()
    first_started = threading.Event()
    release_first = threading.Event()
    dispatched: list[str] = []

    def execute(action: ActionEnvelope) -> ActionExecutionResult:
        dispatched.append(action.action_id)
        if action.action_id == "action-holds-worker":
            first_started.set()
            assert release_first.wait(timeout=3.0)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            dispatch_result={"accepted": True},
            driver_ack={"acknowledged": True},
            verification_result={"verified": True},
        )

    runtime.action_gateway.register_executor(
        "fixture.long-action",
        ExecutionMode.SHADOW,
        execute,
    )
    service = DaemonControlPlane(runtime=runtime, max_workers=1)
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    first = _action("action-holds-worker", ttl_ms=1_000)
    queued = _action("action-expires-queued", ttl_ms=1_000, deadline_sec=0.08)
    service.start()
    try:
        service.request_action(first, peer)
        assert first_started.wait(timeout=1.0)
        service.request_action(queued, peer)
        time.sleep(0.12)
        release_first.set()
        status = _wait_state(service, queued.action_id, peer, "FINISHED")
    finally:
        release_first.set()
        service.close()

    assert dispatched == [first.action_id]
    receipt = status["receipt"]
    assert isinstance(receipt, dict)
    assert receipt["final_state"] == "TIMED_OUT"
    assert receipt["errors"][-1]["code"] == "ACTION_DEADLINE_EXPIRED"


def test_session_close_orphans_active_action_and_revokes_ownership() -> None:
    runtime = _runtime()
    started = threading.Event()
    release = threading.Event()
    runtime.action_gateway.register_executor(
        "fixture.long-action",
        ExecutionMode.SHADOW,
        _blocking_executor(started, release),
    )
    service = DaemonControlPlane(runtime=runtime)
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("action-session-close", ttl_ms=1_000)
    service.start()
    try:
        service.create_session(
            session_id=action.session_id,
            actor_id=action.actor_id,
            agent_framework=action.agent_framework,
            body_scope=[action.body_id],
            capability_scope=[action.capability_id],
            ttl_ms=1_000,
            peer=peer,
        )
        service.request_action(action, peer)
        assert started.wait(timeout=1.0)
        service.close_session(action.session_id, peer, reason="agent_process_exit")
        release.set()
        status = _wait_state(service, action.action_id, peer, "FINISHED")
    finally:
        release.set()
        service.close()

    receipt = status["receipt"]
    assert isinstance(receipt, dict)
    assert receipt["final_state"] == "ORPHANED"
    assert receipt["errors"][-1]["code"] == "AGENT_SESSION_LOST"
    assert runtime.emergency_stop_latched is True


@pytest.mark.parametrize("trigger", ["session", "lease", "shutdown"])
def test_active_stop_precedes_blocked_queued_receipt(tmp_path, monkeypatch, trigger):
    runtime = _runtime()
    started, release = threading.Event(), threading.Event()
    writing, resume = threading.Event(), threading.Event()
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    first, second = (_action(key, ttl_ms=10_000) for key in ("active", "waiting"))
    runtime.action_gateway.register_executor(
        first.capability_id, first.execution_mode, _blocking_executor(started, release)
    )
    with DaemonLedger(tmp_path / "data" / "ledger") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger, max_workers=1)
        append = ledger.append

        def delayed_append(event_type, **kwargs):
            if event_type == "ACTION_TERMINAL" and kwargs["entity_id"] == second.action_id:
                writing.set()
                assert resume.wait(3)
            return append(event_type, **kwargs)

        service.start()
        try:
            service._watchdog.stop()
            service.request_action(first, peer)
            assert started.wait(1)
            service.request_action(second, peer)
            monkeypatch.setattr(ledger, "append", delayed_append)
            with ThreadPoolExecutor(max_workers=1) as pool:
                if trigger == "session":
                    result = pool.submit(service.close_session, first.session_id, peer)
                elif trigger == "shutdown":
                    result = pool.submit(service.close)
                else:
                    for job in service._jobs.values():
                        job.lease_expires_monotonic = time.monotonic() - 1
                    result = pool.submit(service._watchdog_tick)
                try:
                    assert writing.wait(1)
                    assert runtime.emergency_stop_latched
                finally:
                    resume.set()
                    if trigger == "shutdown":
                        release.set()
                result.result(timeout=2)
            release.set()
            if trigger == "shutdown":
                receipt = _wait_state(service, second.action_id, peer, "CANCELLED")["receipt"]
                assert receipt["final_state"] == "CANCELLED"
                return
            for action in (first, second):
                receipt = _wait_state(service, action.action_id, peer, "FINISHED")["receipt"]
                assert receipt["final_state"] == (
                    "ORPHANED" if trigger == "session" else "TIMED_OUT"
                )
        finally:
            resume.set()
            release.set()
            service.close()


def test_shutdown_during_preflight_cannot_dispatch_even_in_shadow(monkeypatch):
    runtime = _runtime()
    service = DaemonControlPlane(runtime=runtime)
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("preflight", ttl_ms=10_000)
    entered, resume, dispatched = (threading.Event() for _ in range(3))
    admit = service._admit_executor_dispatch

    def delayed_admission(job):
        entered.set()
        assert resume.wait(3)
        return admit(job)

    monkeypatch.setattr(service, "_admit_executor_dispatch", delayed_admission)
    runtime.action_gateway.register_executor(
        action.capability_id, action.execution_mode, _blocking_executor(dispatched, resume)
    )
    service.start()
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            service.request_action(action, peer)
            assert entered.wait(1)
            result = pool.submit(service.close)
            deadline = time.monotonic() + 1
            while not runtime.emergency_stop_latched and time.monotonic() < deadline:
                time.sleep(0.005)
            assert runtime.emergency_stop_latched
        finally:
            resume.set()
            service.close()
        result.result(timeout=2)
    assert not dispatched.is_set()
    receipt = service.get_action_status(action.action_id, peer)["receipt"]
    assert receipt["final_state"] == "CANCELLED"
    assert receipt["errors"][-1]["code"] == "DAEMON_STOPPING"


def test_observer_cannot_dispatch_through_late_gateway_registration() -> None:
    runtime = _runtime()
    runtime.robot_pack_status = {"observe_only": True}
    service = DaemonControlPlane(runtime=runtime)
    service.start()
    try:
        action = _action("direct", ttl_ms=10_000)
        dispatched, ready = threading.Event(), threading.Event()
        ready.set()
        runtime.action_gateway.register_executor(
            action.capability_id, action.execution_mode, _blocking_executor(dispatched, ready)
        )
        receipt = runtime.action_gateway.submit(action)
        assert not dispatched.is_set()
        assert receipt.errors[-1]["code"] == "DAEMON_REQUIRED"
    finally:
        service.close()


def test_continue_until_deadline_does_not_claim_or_request_stop_on_client_loss() -> None:
    runtime = _runtime()
    started = threading.Event()
    release = threading.Event()
    runtime.action_gateway.register_executor(
        "fixture.long-action",
        ExecutionMode.SHADOW,
        _blocking_executor(started, release),
    )
    service = DaemonControlPlane(runtime=runtime)
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action(
        "action-continue-bounded",
        ttl_ms=300,
        orphan_policy=OrphanPolicy.CONTINUE_UNTIL_DEADLINE,
    )
    service.start()
    try:
        service.request_action(action, peer)
        assert started.wait(timeout=1.0)
        service.close_session(action.session_id, peer, reason="agent_process_exit")
        time.sleep(0.35)
        assert service.get_action_status(action.action_id, peer)["state"] == "RUNNING"
        assert runtime.emergency_stop_latched is False
        release.set()
        status = _wait_state(service, action.action_id, peer, "FINISHED")
    finally:
        release.set()
        service.close()

    receipt = status["receipt"]
    assert isinstance(receipt, dict)
    assert receipt["final_state"] == "COMPLETED"


def test_action_lease_renewal_heartbeats_session_and_keeps_action_active() -> None:
    runtime = _runtime()
    started = threading.Event()
    release = threading.Event()
    runtime.action_gateway.register_executor(
        "fixture.long-action",
        ExecutionMode.SHADOW,
        _blocking_executor(started, release),
    )
    service = DaemonControlPlane(runtime=runtime)
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("action-renewed", ttl_ms=300)
    service.start()
    try:
        service.request_action(action, peer)
        assert started.wait(timeout=1.0)
        for _index in range(4):
            time.sleep(0.12)
            renewed = service.renew_action_lease(action.action_id, action.session_id, peer)
            assert renewed["action_lease"]["active"] is True
        assert runtime.emergency_stop_latched is False
        release.set()
        status = _wait_state(service, action.action_id, peer, "FINISHED")
    finally:
        release.set()
        service.close()

    receipt = status["receipt"]
    assert isinstance(receipt, dict)
    assert receipt["final_state"] == "COMPLETED"


@pytest.mark.parametrize("code", ["ACTION_LEASE_EXPIRED", "ACTION_DEADLINE_EXPIRED"])
def test_late_renewal_cannot_revive_action_between_watchdog_ticks(monkeypatch, code) -> None:
    runtime = _runtime()
    started = threading.Event()
    release = threading.Event()
    runtime.action_gateway.register_executor(
        "fixture.long-action", ExecutionMode.SHADOW, _blocking_executor(started, release)
    )
    service = DaemonControlPlane(runtime=runtime)
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("action-late-renewal", ttl_ms=10_000, deadline_sec=30.0)
    service.start()
    try:
        service._watchdog.stop()
        service.request_action(action, peer)
        assert started.wait(timeout=1.0)
        before = service.get_action_status(action.action_id, peer)["action_lease"]
        session_before = service.get_session(action.session_id, peer)
        if code == "ACTION_LEASE_EXPIRED":
            with service._lock:
                service._jobs[action.action_id].lease_expires_monotonic = time.monotonic() - 1
        else:
            expired_at = action.deadline_at

            class DeadlineClock(datetime):
                @classmethod
                def now(cls, tz=None):
                    return expired_at

            monkeypatch.setattr(daemon_service, "utc_now", lambda: expired_at)
            monkeypatch.setattr(daemon_service, "datetime", DeadlineClock)

        with pytest.raises(ControlPlaneError) as expired:
            service.renew_action_lease(action.action_id, action.session_id, peer)
        assert expired.value.code == code
        assert service.get_action_status(action.action_id, peer)["action_lease"] == before
        assert service.get_session(action.session_id, peer) == session_before

        service._watchdog_tick()
        assert runtime.emergency_stop_latched is True
        release.set()
        status = _wait_state(service, action.action_id, peer, "FINISHED")
        assert status["final_state"] == "TIMED_OUT"
        assert status["error_code"] == code
    finally:
        release.set()
        service.close()


@pytest.mark.parametrize("operation", ["renew", "request", "permit", "recreate"])
def test_renewal_that_discovers_session_expiry_applies_orphan_policy(
    monkeypatch, tmp_path, operation
) -> None:
    runtime = _runtime()
    started = threading.Event()
    release = threading.Event()
    runtime.action_gateway.register_executor(
        "fixture.long-action", ExecutionMode.SHADOW, _blocking_executor(started, release)
    )
    ledger = DaemonLedger(tmp_path / "ledger", key_path=tmp_path / "ledger-key")
    service = DaemonControlPlane(runtime=runtime, ledger=ledger)
    daemon_peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    owner = PeerCredentials(pid=12, uid=os.geteuid() + 1, gid=os.getegid() + 1)
    action = _action("action-expired-session-renewal", ttl_ms=10_000)
    handle_lost = service._handle_lost_session
    handled = []

    def handle_outside_locks(session):
        available = []

        def probe_from_another_thread():
            for lock in (service._lock, service.sessions._lock):
                acquired = lock.acquire(blocking=False)
                available.append(acquired)
                if acquired:
                    lock.release()

        probe = threading.Thread(target=probe_from_another_thread)
        probe.start()
        probe.join(timeout=1.0)
        assert available == [True, True]
        handled.append(session.session_id)
        handle_lost(session)

    monkeypatch.setattr(service, "_handle_lost_session", handle_outside_locks)
    service.start()
    try:
        service._watchdog.stop()
        service.request_action(action, owner)
        assert started.wait(timeout=1.0)
        session = service.sessions.get_session(action.session_id, owner)
        session.expires_monotonic = time.monotonic() - 1

        with pytest.raises(ControlPlaneError) as expired:
            if operation == "renew":
                service.renew_action_lease(action.action_id, action.session_id, daemon_peer)
            elif operation == "request":
                service.request_action(_action("second"), owner)
            elif operation == "recreate":
                service.create_session(
                    session_id=action.session_id,
                    actor_id=action.actor_id,
                    agent_framework=action.agent_framework,
                    body_scope=[action.body_id],
                    capability_scope=[action.capability_id],
                    ttl_ms=session.ttl_ms,
                    peer=owner,
                )
            else:
                service.issue_execution_permit(
                    action,
                    principal_id="fixture",
                    target_peer_uid=owner.uid,
                    expires_in_sec=60,
                    reason="test session loss",
                    peer=daemon_peer,
                )
        assert expired.value.code == "SESSION_EXPIRED"
        assert runtime.emergency_stop_latched is True
        assert service.get_session(action.session_id, owner)["session"]["state"] == "LOST"

        with pytest.raises(ControlPlaneError) as inactive:
            service.renew_action_lease(action.action_id, action.session_id, daemon_peer)
        assert inactive.value.code == "ACTION_NOT_ACTIVE"
        service._watchdog_tick()
        assert handled == [action.session_id]

        release.set()
        status = _wait_state(service, action.action_id, owner, "FINISHED")
        assert status["final_state"] == "ORPHANED"
        assert status["error_code"] == "AGENT_SESSION_LOST"
        assert len(ledger.events(entity_kind="SESSION", event_type="SESSION_LOST")) == 1
    finally:
        release.set()
        service.close()
        ledger.close()


def test_daemon_generation_starts_disarmed_and_requires_service_uid_to_arm() -> None:
    service = DaemonControlPlane(runtime=_runtime())
    daemon_peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    untrusted_peer = PeerCredentials(pid=12, uid=os.geteuid() + 1, gid=os.getegid())
    service.start()
    try:
        assert service.get_runtime_status(daemon_peer)["supervision_state"] == "DISARMED"
        with pytest.raises(ControlPlaneError) as rejected:
            service.arm_runtime("untrusted request", untrusted_peer)
        armed = service.arm_runtime("operator preflight complete", daemon_peer)
    finally:
        service.close()

    assert rejected.value.code == "PERMISSION_DENIED"
    assert armed["supervision_state"] == "ARMED"


def test_closed_session_receipt_survives_restart_without_replaying(tmp_path):
    from rosclaw.daemon.ledger import DaemonLedger

    database = tmp_path / "state" / "ledger"
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("durable-orphan", ttl_ms=5000)
    started = threading.Event()
    release = threading.Event()
    runtime = _runtime()
    runtime.action_gateway.register_executor(
        action.capability_id, action.execution_mode, _blocking_executor(started, release)
    )
    with DaemonLedger(database) as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        try:
            service.request_action(action, peer)
            assert started.wait(timeout=2)
            service.close_session(action.session_id, peer, reason="host_exit")
            release.set()
            receipt = _wait_state(service, action.action_id, peer, "FINISHED")["receipt"]
            assert receipt["final_state"] == "ORPHANED"
            assert receipt["usable_for_real_execution"] is False
        finally:
            release.set()
            service.close()

    with DaemonLedger(database) as ledger:
        restored = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        restored.start()
        try:
            assert restored.get_execution_receipt(action.action_id, peer)["receipt"] == receipt
            assert restored.request_action(action, peer)["receipt"] == receipt
            events = ledger.events(entity_kind="ACTION", entity_id=action.action_id)
            assert [event.event_type for event in events].count("ACTION_STARTED") == 1
        finally:
            restored.close()


def test_renewals_survive_blocked_ledger_and_checkpoint_on_terminal(tmp_path):
    runtime = _runtime()
    started, release = threading.Event(), threading.Event()
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("memory", ttl_ms=500)
    action.renew_interval_ms = 100
    database = tmp_path / "data" / "ledger"
    runtime.action_gateway.register_executor(
        action.capability_id, action.execution_mode, _blocking_executor(started, release)
    )
    with DaemonLedger(database) as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        try:
            ref = service.request_action(action, peer)["action_ref"]
            assert started.wait(1)
            before = len(ledger.events())
            with ThreadPoolExecutor(max_workers=1) as pool, ledger._lock:
                for _ in range(8):
                    time.sleep(0.1)
                    renewed = pool.submit(
                        service.renew_action_lease, action.action_id, action.session_id, peer,
                        expected_action_ref=ref,
                    ).result(timeout=0.3)
            assert len(ledger.events()) == before
            assert service.get_runtime_status(peer)["lease_renewals"] == 8
            assert renewed["action_lease"]["renewal_count"] == 8
            assert not runtime.emergency_stop_latched
            release.set()
            terminal = _wait_state(service, action.action_id, peer, "FINISHED")
            assert terminal["final_state"] == "COMPLETED"
            events = ledger.events(entity_kind="ACTION")
            assert [item.event_type for item in events] == [
                "ACTION_SUBMITTED", "ACTION_STARTED", "ACTION_TERMINAL"
            ]
            assert events[1].payload["lease_checkpoint"]["renewal_count"] == 0
            assert events[2].payload["lease_checkpoint"]["renewal_count"] == 8
        finally:
            release.set()
            service.close()

    with DaemonLedger(database) as ledger:
        restored = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        restored.start()
        try:
            status = restored.get_action_status(action.action_id, peer)
            assert status["action_ref"] == ref
            assert status["action_lease"] == terminal["action_lease"]
            assert status["action_lease"]["history_complete"] is True
            assert not status["action_lease"]["active"]
            assert restored.get_runtime_status(peer)["lease_renewals"] == 0
            with pytest.raises(ControlPlaneError, match="no longer active"):
                restored.renew_action_lease(action.action_id, action.session_id, peer)
        finally:
            restored.close()


def test_restart_does_not_restore_lease_or_invent_renewals(tmp_path):
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("interrupted", ttl_ms=10_000)
    database = tmp_path / "state" / "ledger"
    with DaemonLedger(database) as ledger:
        now = datetime.now(UTC)
        ledger.append(
            "ACTION_SUBMITTED", entity_kind="ACTION", entity_id=action.action_id,
            payload={"action": action.to_dict(), "peer": peer.to_dict(), "submitted_at": now.isoformat()},
        )
        ledger.append(
            "ACTION_STARTED", entity_kind="ACTION", entity_id=action.action_id,
            payload={
                "started_at": now.isoformat(),
                "lease_checkpoint": {"renewal_count": 2, "last_renewed_at": now.isoformat()},
            },
        )
        ledger.append(
            "ACTION_LEASE_RENEWED", entity_kind="ACTION_LEASE", entity_id=action.action_id,
            payload={"conditional_on_live_lease_at_commit": True},
        )
    for _ in range(2):
        with DaemonLedger(database) as ledger:
            service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
            service.start()
            try:
                status = service.request_action(action, peer)
                assert status["error_code"] == "DAEMON_RESTART_INTERRUPTED"
                assert status["action_lease"]["renewal_count"] == 2
                assert not status["action_lease"]["history_complete"]
                assert not status["action_lease"]["active"]
                assert len(ledger.events(event_type="ACTION_STARTED")) == 1
                assert len(ledger.events(event_type="ACTION_TERMINAL")) == 1
            finally:
                service.close()


@pytest.mark.parametrize("queued", [False, True])
def test_detected_ledger_fault_fences_renewal_and_dispatch(tmp_path, monkeypatch, queued):
    runtime = _runtime()
    started, release = threading.Event(), threading.Event()
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("fault", ttl_ms=10_000)
    runtime.action_gateway.register_executor(
        action.capability_id, action.execution_mode, _blocking_executor(started, release)
    )
    with DaemonLedger(tmp_path / "data" / "ledger") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger, max_workers=1)
        service.start()
        try:
            if queued:
                service.request_action(_action("other", ttl_ms=10_000), peer)
                assert started.wait(1)
            service.request_action(action, peer)
            assert started.wait(1)
            before = service.get_session(action.session_id, peer)["session"]["last_heartbeat"]

            def fault():
                raise OSError("fixture ledger fault")

            monkeypatch.setattr(ledger, "status", fault)
            assert service.get_runtime_status(peer)["ledger"]["write_failed"]
            with pytest.raises(ControlPlaneError) as error:
                service.renew_action_lease(action.action_id, action.session_id, peer)
            assert error.value.code in {"LEDGER_UNAVAILABLE", "ACTION_NOT_ACTIVE"}
            assert service.get_session(action.session_id, peer)["session"]["last_heartbeat"] == before
            service._watchdog_tick()
            assert runtime.emergency_stop_latched
            release.set()
            status = _wait_state(service, action.action_id, peer, "FINISHED")
            assert status["error_code"] == "DAEMON_LEDGER_WRITE_FAILED"
            if queued:
                assert not ledger.events(
                    entity_kind="ACTION", entity_id=action.action_id, event_type="ACTION_STARTED"
                )
        finally:
            release.set()
            service.close()


@pytest.mark.parametrize("query", ["runtime", "status", "cancel", "renew"])
def test_blocked_journal_and_queries_cannot_delay_expiry_stop(tmp_path, monkeypatch, query):
    runtime = _runtime()
    started, release = threading.Event(), threading.Event()
    writing, reading, resume = threading.Event(), threading.Event(), threading.Event()
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("slow-renew", ttl_ms=400)
    runtime.action_gateway.register_executor(
        action.capability_id, action.execution_mode, _blocking_executor(started, release)
    )
    with DaemonLedger(tmp_path / "data" / "ledger") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        append, status = ledger._append_locked, ledger.status

        def slow_append(event_type, **kwargs):
            if event_type == "TEST_BARRIER":
                writing.set()
                assert resume.wait(3)
            return append(event_type, **kwargs)

        events = ledger.events

        def read(**kwargs):
            reading.set()
            return status() if query == "runtime" else events(**kwargs)

        def lookup():
            if query == "runtime":
                return service.get_runtime_status(peer)["emergency_stop_latched"]
            with pytest.raises(ControlPlaneError) as missing:
                if query == "cancel":
                    service.cancel_action("missing", peer)
                elif query == "renew":
                    service.renew_action_lease("missing", action.session_id, peer)
                else:
                    service.get_action_status("missing", peer)
            return missing.value.code == "ACTION_NOT_FOUND"

        service.start()
        try:
            service.request_action(action, peer)
            assert started.wait(1)
            before = service.get_action_status(action.action_id, peer)["action_lease"]
            monkeypatch.setattr(ledger, "_append_locked", slow_append)
            monkeypatch.setattr(ledger, "status" if query == "runtime" else "events", read)
            with ThreadPoolExecutor(max_workers=2) as pool:
                writer = pool.submit(
                    ledger.append, "TEST_BARRIER", entity_kind="TEST", entity_id="io", payload={}
                )
                try:
                    assert writing.wait(1)
                    assert service.get_action_status(action.action_id, peer)["action_lease"] == before
                    snapshot = pool.submit(lookup)
                    assert reading.wait(1)
                    until = time.monotonic() + 1.2
                    while not runtime.emergency_stop_latched and time.monotonic() < until:
                        time.sleep(0.01)
                    assert runtime.emergency_stop_latched
                    assert not writer.done()
                finally:
                    resume.set()
                writer.result(timeout=1)
                assert snapshot.result(timeout=1)
            with pytest.raises(ControlPlaneError) as error:
                service.renew_action_lease(action.action_id, action.session_id, peer)
            assert error.value.code == "ACTION_NOT_ACTIVE"
            assert service.get_runtime_status(peer)["lease_renewals"] == 0
            release.set()
            final = _wait_state(service, action.action_id, peer, "FINISHED")
            assert final["error_code"] == "ACTION_LEASE_EXPIRED"
        finally:
            resume.set()
            release.set()
            service.close()


@pytest.mark.parametrize("race", ["reordered", "closed", "finished"])
def test_queued_renewal_rechecks_current_authority(tmp_path, monkeypatch, race):
    runtime = _runtime()
    started, release = threading.Event(), threading.Event()
    waiting, resume = threading.Event(), threading.Event()
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("race", ttl_ms=10_000)
    runtime.action_gateway.register_executor(
        action.capability_id, action.execution_mode, _blocking_executor(started, release)
    )
    with DaemonLedger(tmp_path / "data" / "ledger") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        original = service._locked_job

        def delayed_lookup(action_id):
            if not waiting.is_set():
                waiting.set()
                assert resume.wait(3)
            return original(action_id)

        def renew():
            return service.renew_action_lease(action.action_id, action.session_id, peer)

        service.start()
        try:
            service.request_action(action, peer)
            assert started.wait(1)
            monkeypatch.setattr(service, "_locked_job", delayed_lookup)
            with ThreadPoolExecutor(max_workers=1) as pool:
                first = pool.submit(renew)
                try:
                    assert waiting.wait(1)
                    if race == "reordered":
                        assert renew()["action_lease"]["renewal_count"] == 1
                    elif race == "closed":
                        service.close_session(action.session_id, peer)
                    else:
                        release.set()
                        _wait_state(service, action.action_id, peer, "FINISHED")
                    session = service.get_session(action.session_id, peer)
                finally:
                    resume.set()
                if race == "reordered":
                    latest = first.result(timeout=1)["action_lease"]
                    assert latest["renewal_count"] == 2
                    assert service.get_action_status(action.action_id, peer)["action_lease"] == latest
                else:
                    with pytest.raises(ControlPlaneError) as error:
                        first.result(timeout=1)
                    assert error.value.code == "ACTION_NOT_ACTIVE"
                    assert service.get_session(action.session_id, peer) == session
            release.set()
            final = _wait_state(service, action.action_id, peer, "FINISHED")
            assert final["final_state"] == ("ORPHANED" if race == "closed" else "COMPLETED")
        finally:
            resume.set()
            release.set()
            service.close()


@pytest.mark.parametrize("fault", ["ACTION_CANCEL_REQUESTED", "ACTION_TERMINAL"])
def test_cancel_persistence_failure_never_reports_durable_cancellation(tmp_path, monkeypatch, fault):
    from rosclaw.daemon.client import DaemonClient, DaemonRequestError
    from rosclaw.daemon.server import RosclawDaemon

    runtime = _runtime()
    started, release = threading.Event(), threading.Event()
    requests = []
    action = _action("cancel-fault", ttl_ms=10_000)

    class Executor:
        def __call__(self, envelope):
            started.set()
            assert release.wait(3)
            return ActionExecutionResult(
                final_state=ActionState.CANCELLED, evidence_level=EvidenceLevel.REQUESTED
            )

        def request_cancel(self, key):
            requests.append(key)
            return True

    runtime.action_gateway.register_executor(action.capability_id, action.execution_mode, Executor())
    with DaemonLedger(tmp_path / "data" / "ledger") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        daemon = RosclawDaemon(service=service, socket_path=tmp_path / "daemon.sock")
        append = ledger.append

        def fail_write(event_type, **kwargs):
            if event_type == fault:
                raise OSError("injected failure")
            return append(event_type, **kwargs)

        daemon.start()
        try:
            client = DaemonClient(socket_path=daemon.socket_path)
            ticket = client.request_action(action)
            ref = ticket["action_ref"]
            assert started.wait(1)
            monkeypatch.setattr(ledger, "append", fail_write)
            if fault == "ACTION_CANCEL_REQUESTED":
                with pytest.raises(DaemonRequestError) as error:
                    client.cancel_action(action.action_id, expected_action_ref=ref)
                assert error.value.code == "OUTCOME_UNKNOWN"
                assert runtime.emergency_stop_latched
            else:
                ack = client.cancel_action(action.action_id, expected_action_ref=ref)
                assert ack["cancel_requested"] and not ack["cancelled"]
            release.set()
            status = client.wait_for_action(action.action_id, expected_action_ref=ref, timeout_sec=2)
            assert status["state"] == "FINISHED"
            assert status["final_state"] == "FAILED"
            assert status["error_code"] == (
                "DAEMON_LEDGER_WRITE_FAILED"
                if fault == "ACTION_CANCEL_REQUESTED"
                else "DAEMON_LEDGER_TERMINAL_WRITE_FAILED"
            )
            assert not client.cancel_action(action.action_id, expected_action_ref=ref)["cancelled"]
            assert client.get_runtime_status()["ledger"]["write_failed"]
            assert requests == [action.action_id]
        finally:
            release.set()
            daemon.stop()


def test_history_miss_rechecks_live_submission_before_return(tmp_path, monkeypatch):
    runtime = _runtime()
    started, release = threading.Event(), threading.Event()
    read, resume = threading.Event(), threading.Event()
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("concurrent-admission", ttl_ms=10_000)
    runtime.action_gateway.register_executor(
        action.capability_id, action.execution_mode, _blocking_executor(started, release)
    )
    with DaemonLedger(tmp_path / "data" / "ledger") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        events = ledger.events

        def delayed_read(**kwargs):
            result = events(**kwargs)
            if kwargs.get("entity_id") == action.action_id and not read.is_set():
                read.set()
                assert resume.wait(3)
            return result

        service.start()
        try:
            monkeypatch.setattr(ledger, "events", delayed_read)
            with ThreadPoolExecutor(max_workers=2) as pool:
                lookup = pool.submit(service.get_action_status, action.action_id, peer)
                try:
                    assert read.wait(1)
                    ticket = pool.submit(service.request_action, action, peer).result(timeout=2)
                    assert started.wait(1)
                finally:
                    resume.set()
                observed = lookup.result(timeout=1)
                assert observed["action_ref"] == ticket["action_ref"]
                assert observed["state"] == "RUNNING"
        finally:
            resume.set()
            release.set()
            service.close()


@pytest.mark.parametrize("cause", ["revocation", "session_lock", "finishing"])
def test_lease_does_not_advance_after_authority_changes(monkeypatch, cause):
    started, release = threading.Event(), threading.Event()
    runtime = _runtime()
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("renew-authority", ttl_ms=10_000)
    runtime.action_gateway.register_executor(
        action.capability_id, action.execution_mode, _blocking_executor(started, release)
    )
    service = DaemonControlPlane(runtime=runtime)
    service.start()
    try:
        service._watchdog.stop()
        service.request_action(action, peer)
        assert started.wait(1)
        job = service._jobs[action.action_id]
        before = service.get_session(action.session_id, peer)
        if cause == "session_lock":
            require = service.sessions.require_action

            def after_lock(*args):
                job.lease_expires_monotonic = time.monotonic() - 1
                return require(*args)

            monkeypatch.setattr(service.sessions, "require_action", after_lock)
        elif cause == "revocation":
            job.permit_revoked = threading.Event()
            job.permit_revoked.set()
        else:
            job.finishing = True
        with pytest.raises(ControlPlaneError) as exc:
            service.renew_action_lease(action.action_id, action.session_id, peer)
        assert exc.value.code == (
            "ACTION_LEASE_EXPIRED" if cause == "session_lock" else "ACTION_NOT_ACTIVE"
        )
        assert service.get_session(action.session_id, peer) == before
        assert job.renewal_count == 0
    finally:
        release.set()
        service.close()


@pytest.mark.parametrize("response", ["accept", "reject", "error", "invalid", "wedged"])
def test_active_cancellation_never_holds_the_scheduler_or_reports_an_unconfirmed_stop(
    tmp_path, response, monkeypatch
):
    """One in-flight callback. Status, watchdog and terminal evidence remain independent."""
    runtime = _runtime()
    entered, release = threading.Event(), threading.Event()
    signalling, reply = threading.Event(), threading.Event()
    attempted = []
    stopped = threading.Event()
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("cancel-blocked", ttl_ms=10_000)

    def stop(*args, **kwargs):
        stopped.set()
        return {"final_status": "UNKNOWN", "physical_stop_observed": False}

    class Executor:
        def __call__(self, envelope):
            entered.set()
            assert release.wait(5)
            return ActionExecutionResult(
                final_state=ActionState.CANCELLED
                if response == "accept"
                else ActionState.COMPLETED,
                evidence_level=EvidenceLevel.TASK_VERIFIED,
                dispatch_result={"accepted": True},
            )

        def request_cancel(self, key):
            attempted.append(key)
            signalling.set()
            assert reply.wait(5)
            if response == "error":
                raise OSError("no signal receipt")
            if response == "invalid":
                return 1
            return response != "reject"

    monkeypatch.setattr(runtime, "request_emergency_stop", stop)
    runtime.action_gateway.register_executor(
        action.capability_id, action.execution_mode, Executor()
    )
    with DaemonLedger(tmp_path / "state" / "ledger") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        try:
            service.request_action(action, peer)
            assert entered.wait(2)
            with ThreadPoolExecutor(max_workers=4) as pool:
                try:
                    first = pool.submit(service.cancel_action, action.action_id, peer)
                    assert signalling.wait(1)
                    reader = pool.submit(service.get_action_status, action.action_id, peer)
                    assert reader.result(timeout=1)["state"] == "RUNNING"
                    second = pool.submit(service.cancel_action, action.action_id, peer)
                    if response == "wedged":
                        # A late callback must not prevent the watchdog from enforcing a lease.
                        with service._lock:
                            service._jobs[action.action_id].lease_expires_monotonic = (
                                time.monotonic() - 1
                            )
                        assert stopped.wait(1)
                    else:
                        reply.set()
                    result = first.result(timeout=2)
                    other = second.result(timeout=2)
                    assert result == other
                    assert result["cancelled"] is False
                    assert not result.get("physical_stop_observed")
                    if response == "accept":
                        assert result["cancel_requested"] is True
                    else:
                        assert result["code"] == "ACTIVE_ACTION_REQUIRES_EMERGENCY_STOP"
                    if response != "reject":
                        assert attempted == [action.action_id]
                    release.set()
                    final = _wait_state(
                        service,
                        action.action_id,
                        peer,
                        "CANCELLED" if response == "accept" else "FINISHED",
                    )
                    expected = {
                        "accept": "CANCELLED",
                        "reject": "COMPLETED",
                        "error": "FAILED",
                        "invalid": "FAILED",
                        "wedged": "TIMED_OUT",
                    }
                    assert final["final_state"] == expected[response]
                    assert stopped.is_set() == (response in {"error", "invalid", "wedged"})
                    if response in {"invalid", "error"}:
                        assert final["error_code"] == "ACTION_CANCEL_UNCONFIRMED"
                    if response == "wedged":
                        assert final["error_code"] == "ACTION_LEASE_EXPIRED"
                finally:
                    release.set()
                    reply.set()
        finally:
            release.set()
            reply.set()
            service.close()
        persisted = service._load_persisted_job(action.action_id)
        assert persisted.to_dict()["final_state"] == final["final_state"]
        events = [
            e.event_type for e in ledger.events(entity_kind="ACTION", entity_id=action.action_id)
        ]
        assert events.count("ACTION_CANCEL_REQUESTED") == int(response == "accept")
        assert events[-1] == "ACTION_TERMINAL"


def test_saturated_cancellation_cannot_queue_late_calls_or_manufacture_an_ack(monkeypatch):
    runtime = _runtime()
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    action = _action("cancel-saturated", ttl_ms=10_000)
    entered, release = threading.Event(), threading.Event()
    signals = []
    executor = _blocking_executor(entered, release)
    executor.request_cancel = lambda key: signals.append(key) is None
    runtime.action_gateway.register_executor(action.capability_id, action.execution_mode, executor)
    stops = []

    def stop(*args, **kwargs):
        stops.append(args)
        return {"final_status": "UNKNOWN", "physical_stop_observed": False}

    monkeypatch.setattr(runtime, "request_emergency_stop", stop)
    service = DaemonControlPlane(runtime=runtime, max_workers=1)
    service.start()
    try:
        service.request_action(action, peer)
        assert entered.wait(1)
        with service._cancel_slots:
            result = service.cancel_action(action.action_id, peer)
            assert result["code"] == "ACTIVE_ACTION_REQUIRES_EMERGENCY_STOP"
        assert result == service.cancel_action(action.action_id, peer)
        release.set()
        final = _wait_state(service, action.action_id, peer, "FINISHED")
        assert final["error_code"] == "ACTION_CANCEL_UNCONFIRMED"
        assert not final["cancel_requested"] and not signals and len(stops) == 1
    finally:
        release.set()
        service.close()
