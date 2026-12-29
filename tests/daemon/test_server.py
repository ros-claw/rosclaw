"""End-to-end Unix-socket tests for the rosclawd process boundary."""

from __future__ import annotations

import json
import os
import socket
import stat
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from rosclaw.core.runtime import Runtime, RuntimeConfig
from rosclaw.daemon.client import (
    DaemonClient,
    DaemonRequestError,
    DaemonSecurityError,
    DaemonUnavailableError,
)
from rosclaw.daemon.ledger import DaemonLedger, LedgerError, LedgerIntegrityError
from rosclaw.daemon.permits import (
    ExecutionPermit,
    PermitAuthority,
    action_intent_hash,
)
from rosclaw.daemon.protocol import PeerCredentials
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import ControlPlaneError, DaemonControlPlane
from rosclaw.kernel import (
    ActionEnvelope,
    ActionExecutionResult,
    ActionState,
    AuthorizationContext,
    EvidenceLevel,
    ExecutionMode,
    VerificationPolicy,
)

_ACTION_DEADLINE = datetime(2099, 1, 1, tzinfo=UTC)


def _runtime() -> Runtime:
    return Runtime(
        RuntimeConfig(
            robot_id="rh56-test",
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


def _real_action(
    *,
    action_id: str,
    approval_id: str = "forged-permit",
) -> ActionEnvelope:
    return ActionEnvelope(
        action_id=action_id,
        actor_id="codex-agent",
        agent_framework="codex",
        session_id="session-1",
        body_id="rh56-test",
        body_snapshot_hash="sha256:body",
        capability_id="rh56.finger.move",
        arguments={"finger": "index", "delta_raw": 20},
        execution_mode=ExecutionMode.REAL,
        deadline_at=_ACTION_DEADLINE,
        authorization=AuthorizationContext(
            principal_id="operator-1",
            approved=True,
            approval_id=approval_id,
            scopes=["*"],
        ),
        verification_policy=VerificationPolicy(
            required_evidence=EvidenceLevel.DRIVER_CONFIRMED,
            timeout_sec=2.0,
        ),
    )


def _shadow_action(*, action_id: str) -> ActionEnvelope:
    return ActionEnvelope(
        action_id=action_id,
        actor_id="codex-agent",
        agent_framework="codex",
        session_id="session-1",
        body_id="rh56-test",
        body_snapshot_hash="sha256:body",
        capability_id="rh56.finger.move",
        arguments={"finger": "index", "delta_raw": 20},
        execution_mode=ExecutionMode.SHADOW,
    )


@pytest.fixture
def daemon_client(tmp_path: Path) -> tuple[DaemonClient, Runtime, PermitAuthority, RosclawDaemon]:
    runtime = _runtime()
    permits = PermitAuthority()
    service = DaemonControlPlane(runtime=runtime, permits=permits)
    socket_path = tmp_path / "run" / "rosclawd.sock"
    daemon = RosclawDaemon(service=service, socket_path=socket_path)
    daemon.start()
    client = DaemonClient(socket_path=socket_path, timeout_sec=2.0)
    client.arm_runtime("daemon test fixture preflight complete")
    try:
        yield client, runtime, permits, daemon
    finally:
        daemon.stop()


def test_status_proves_a_separate_kernel_authenticated_socket_boundary(
    daemon_client: tuple[DaemonClient, Runtime, PermitAuthority, RosclawDaemon],
) -> None:
    client, _runtime_instance, _permits, daemon = daemon_client

    status = client.get_runtime_status()
    socket_mode = stat.S_IMODE(daemon.socket_path.stat().st_mode)

    assert status["protocol_version"] == "rosclaw.daemon.v1"
    assert status["daemon_pid"] == os.getpid()
    assert status["client_peer"]["pid"] == os.getpid()
    assert status["southbound_owner"] == "rosclawd"
    assert status["hardware_actions_executed"] == 0
    assert socket_mode == 0o600


def test_forged_real_authorization_is_blocked_before_executor_dispatch(
    daemon_client: tuple[DaemonClient, Runtime, PermitAuthority, RosclawDaemon],
) -> None:
    client, runtime, _permits, _daemon = daemon_client
    dispatched: list[ActionEnvelope] = []

    def execute(action: ActionEnvelope) -> ActionExecutionResult:
        dispatched.append(action)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.DRIVER_CONFIRMED,
        )

    runtime.action_gateway.register_executor(
        "rh56.finger.move",
        ExecutionMode.REAL,
        execute,
    )

    ticket = client.request_action(_real_action(action_id="action-forged"))
    status = client.wait_for_action(ticket["action_id"], timeout_sec=2.0)
    receipt = status["receipt"]

    assert status["state"] == "FINISHED"
    assert status["final_state"] == "BLOCKED"
    assert status["error_code"] == "AUTHORIZATION_REQUIRED"
    assert receipt["final_state"] == "BLOCKED"
    assert receipt["errors"][0]["code"] == "AUTHORIZATION_REQUIRED"
    assert dispatched == []
    assert client.get_runtime_status()["hardware_actions_executed"] == 0


def test_unknown_method_is_rejected_by_exact_allowlist(
    daemon_client: tuple[DaemonClient, Runtime, PermitAuthority, RosclawDaemon],
) -> None:
    client, _runtime_instance, _permits, _daemon = daemon_client

    with pytest.raises(DaemonRequestError) as error:
        client.call("driver.import", {"module": "serial"})

    assert error.value.code == "METHOD_NOT_ALLOWED"


def test_action_id_replay_is_idempotent_only_for_the_same_request(
    daemon_client: tuple[DaemonClient, Runtime, PermitAuthority, RosclawDaemon],
) -> None:
    client, _runtime_instance, _permits, _daemon = daemon_client
    original = _shadow_action(action_id="action-idempotency")

    first = client.request_action(original)
    repeated = client.request_action(original)
    conflicting = _shadow_action(action_id="action-idempotency")
    conflicting.arguments["delta_raw"] = 21

    assert repeated["action_id"] == first["action_id"]
    with pytest.raises(DaemonRequestError) as error:
        client.request_action(conflicting)
    assert error.value.code == "ACTION_ID_CONFLICT"


@pytest.mark.parametrize("invalid_action_id", ["x" * 257, "action-with-null\0byte"])
def test_invalid_action_id_does_not_poison_durable_ledger(
    tmp_path: Path,
    invalid_action_id: str,
) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    with DaemonLedger(database, key_path=key) as ledger:
        service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        service.start()
        with pytest.raises(ValueError, match="action_id"):
            _shadow_action(action_id=invalid_action_id)
        changed = _shadow_action(action_id="initial")
        changed.action_id = invalid_action_id
        with pytest.raises(ControlPlaneError) as rejected:
            service.request_action(changed, peer)

        valid = _shadow_action(action_id="action-after-invalid-id")
        service.request_action(valid, peer)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            valid_status = service.get_action_status(valid.action_id, peer)
            if valid_status["state"] == "FINISHED":
                break
            time.sleep(0.01)
        else:
            pytest.fail("valid action did not finish after invalid action id")
        runtime_status = service.get_runtime_status(peer)
        service.close()

    assert rejected.value.code == "INVALID_ACTION"
    assert valid_status["state"] == "FINISHED"
    assert runtime_status["ledger"]["write_failed"] is False


def _assert_one_final_receipt(service, action, receipt):
    runtime = service.runtime
    assert service._jobs[action.action_id].mirror_done.wait(2)

    events = runtime.event_bus.get_history("rosclaw.runtime.action.receipt")
    assert [e.payload for e in events if e.payload["action_id"] == action.action_id] == [receipt]
    assert runtime.action_gateway.get_receipt(action.action_id).to_dict() == receipt
    assert runtime.submit_action(action).to_dict() == receipt
    assert action.action_id not in runtime.action_gateway._inflight


def test_no_receipt_publication_until_terminal_append_returns(tmp_path, monkeypatch):
    owner = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    action = _shadow_action(action_id="pending-commit")
    runtime = _runtime()
    calls = []
    folder = tmp_path / "output"
    writing, resume = threading.Event(), threading.Event()

    def execute(value):
        calls.append(value.action_id)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            artifact_directory=str(folder),
        )

    runtime.action_gateway.register_executor(action.capability_id, action.execution_mode, execute)
    with DaemonLedger(tmp_path / "state" / "ledger") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        append = ledger.append

        def block(event_type, **kwargs):
            if event_type == "ACTION_TERMINAL":
                writing.set()
                assert resume.wait(4)
            return append(event_type, **kwargs)

        monkeypatch.setattr(ledger, "append", block)
        service.start()
        try:
            service.request_action(action, owner)
            assert writing.wait(2)
            assert runtime.action_gateway.get_receipt(action.action_id) is None
            assert not runtime.event_bus.get_history("rosclaw.runtime.action.receipt")
            assert not (folder / "receipt.json").exists()
            assert not runtime.action_gateway.discard_receipt(action.action_id)
            # An SDK caller cannot interleave a fabricated rejection or
            # accidentally dispatch a second time during the journal write.
            rejected = runtime.action_gateway.reject(action, code="LATE", message="too late")
            assert rejected.final_state is ActionState.BLOCKED
            assert not runtime.event_bus.get_history("rosclaw.runtime.action.receipt")
            waiting = threading.Event()
            waiter = runtime.action_gateway._inflight[action.action_id].ready
            wait = waiter.wait

            def wait_for_commit(timeout):
                waiting.set()
                return wait(timeout)

            monkeypatch.setattr(waiter, "wait", wait_for_commit)
            with ThreadPoolExecutor(max_workers=1) as pool:
                duplicate = pool.submit(runtime.submit_action, action)
                try:
                    assert waiting.wait(1)
                    assert not duplicate.done()
                finally:
                    resume.set()
                service._jobs[action.action_id].future.result(timeout=2)
            receipt = service.get_execution_receipt(action.action_id, owner)["receipt"]
            assert duplicate.result().to_dict() == receipt
            assert receipt["final_state"] == "COMPLETED"
            _assert_one_final_receipt(service, action, receipt)
            assert json.loads((folder / "receipt.json").read_text()) == receipt
            assert calls == [action.action_id]
        finally:
            resume.set()
            service.close()


def test_daemon_refuses_unrelated_cached_success_without_executor_admission(tmp_path):
    runtime = _runtime()
    owner = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    action = _shadow_action(action_id="same-id")
    calls = []

    def execute(value):
        calls.append(value.arguments["delta_raw"])
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED, evidence_level=EvidenceLevel.TASK_VERIFIED
        )

    runtime.action_gateway.register_executor(action.capability_id, action.execution_mode, execute)
    first = runtime.submit_action(action)
    assert first.final_state is ActionState.COMPLETED
    action.arguments["delta_raw"] = 80
    with DaemonLedger(tmp_path / "state" / "ledger") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        try:
            with pytest.raises(ControlPlaneError) as error:
                service.request_action(action, owner)
            assert error.value.code == "ACTION_ID_CONFLICT"
            assert not ledger.events(entity_kind="ACTION")
            assert runtime.action_gateway.get_receipt(action.action_id) == first
            assert calls == [20]
        finally:
            service.close()


def test_attached_gateway_cannot_dispatch_behind_daemon_or_replay_evicted_action(tmp_path):
    runtime = _runtime()
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    action = _shadow_action(action_id="exclusive-action")
    calls = []

    def execute(value):
        calls.append(value.action_id)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED, evidence_level=EvidenceLevel.TASK_VERIFIED
        )

    gateway = runtime.action_gateway
    gateway.register_executor(action.capability_id, action.execution_mode, execute)
    with DaemonLedger(tmp_path / "state" / "ledger") as ledger:
        service = DaemonControlPlane(
            runtime=runtime, ledger=ledger, max_queued_actions=1, max_retained_actions=1
        )
        service.start()
        try:
            for submit in (runtime.submit_action, gateway.submit):
                assert submit(action).final_state is ActionState.BLOCKED
            gateway.reject(action, code="UNOWNED", message="unowned")
            assert gateway.get_receipt(action.action_id) is None and calls == []
            service.request_action(action, peer)
            service._jobs[action.action_id].future.result(timeout=2)
            changed = ActionEnvelope.from_dict(action.to_dict())
            changed.arguments["delta_raw"] = 80
            assert runtime.submit_action(changed).final_state is ActionState.BLOCKED
            changed.arguments["delta_raw"] = 20.0
            conflict = runtime.submit_action(changed)
            assert conflict.final_state is ActionState.BLOCKED
            assert conflict.errors[0]["code"] == "ACTION_ID_CONFLICT"
            assert runtime.submit_action(action).final_state is ActionState.COMPLETED
            other = _shadow_action(action_id="another")
            service.request_action(other, peer)
            service._jobs[other.action_id].future.result(timeout=2)
            assert gateway.get_receipt(action.action_id) is None
            assert runtime.submit_action(action).final_state is ActionState.BLOCKED
            assert service.request_action(action, peer)["final_state"] == "COMPLETED"
            assert calls == [action.action_id, "another"]
        finally:
            service.close()


def test_terminal_action_and_receipt_survive_daemon_restart(tmp_path: Path) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    action = _shadow_action(action_id="action-durable-terminal")

    with DaemonLedger(database, key_path=key) as ledger:
        first_service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        first_service.start()
        ticket = first_service.request_action(action, peer)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            first_status = first_service.get_action_status(action.action_id, peer)
            if first_status["state"] == "FINISHED":
                break
            time.sleep(0.01)
        else:
            pytest.fail("durable action did not finish")
        first_service.close()

    with DaemonLedger(database, key_path=key) as ledger:
        restored_service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        restored_service.start()
        restored_status = restored_service.get_action_status(action.action_id, peer)
        assert restored_status["action_intent_hash"] == ticket["action_intent_hash"]
        assert restored_service.list_active_actions(action.body_id, peer)["active_actions"] == []
        repeated_status = restored_service.request_action(action, peer)
        restored_service.close()

        submissions = ledger.events(
            entity_kind="ACTION", entity_id=action.action_id, event_type="ACTION_SUBMITTED"
        )
        assert len(submissions) == 1
        submitted = submissions[0].payload
        assert submitted["action"]["session_id"] == action.session_id
        grant = submitted["action_lease"]
        assert grant["activation"] == "after_commit"
        assert grant["active"] is False
        live = ticket["action_lease"]
        assert live["active"]
        assert live["last_renewed_at"] == grant["last_renewed_at"] == submitted["submitted_at"]
        assert live["expires_at"] >= grant["expires_at"]
        assert live["activated_at"] >= submitted["submitted_at"]
        assert live["ttl_ms"] == grant["ttl_ms"] == action.lease_ttl_ms
        assert live["renewal_count"] == grant["renewal_count"] == 0
        assert not ledger.events(
            entity_kind="ACTION_LEASE",
            entity_id=action.action_id,
            event_type="ACTION_LEASE_CREATED",
        )

    assert restored_status == first_status
    assert repeated_status == first_status


@pytest.mark.parametrize(
    "change",
    [
        {"body_snapshot_hash": "different-calibration"},
        {"action_id": "other-action"},
        {"evidence_domain": "HARDWARE"},
        {"valid_for_promotion": True},
        {"usable_for_real_execution": True},
        {"final_state": "SCHEDULED"},
        {"dispatch_result": None},
        {"acknowledgement_stage": "UNKNOWN_STAGE"},
        {"transitions": None},
        {"trace_id": ""},
        {"verification_result": {"success": True, "unrecorded": True}},
        {"observations": {"invalid": "shape"}},
        {"dispatch_result": {"accepted": False}},
        {"verification_result": {"success": False}},
        {"verification_result": {"text": "\udc80"}},
        {"verification_result": {"x": float("nan")}},
        {"evidence_level": "REQUESTED", "verified": False, "trust_level": "UNVERIFIED"},
    ],
)
def test_invalid_live_receipt_cannot_publish_success_or_poison_restart(
    tmp_path, monkeypatch, change
):
    runtime = _runtime()
    action = _shadow_action(action_id="receipt-integrity")
    owner = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    submitted = []

    def execute(envelope):
        submitted.append(envelope.action_id)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED, evidence_level=EvidenceLevel.TASK_VERIFIED
        )

    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.SHADOW, execute)
    submit = runtime.submit_action

    def corrupt(*args, **kwargs):
        receipt = submit(*args, **kwargs).to_dict()
        assert receipt["final_state"] == "COMPLETED"
        receipt.update(change)
        return receipt

    monkeypatch.setattr(runtime, "submit_action", corrupt)
    database, key = tmp_path / "ledger", tmp_path / "key"
    with DaemonLedger(database, key_path=key) as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        try:
            service.request_action(action, owner)
            service._jobs[action.action_id].future.result(timeout=2)
            status = service.get_action_status(action.action_id, owner)
            assert status["final_state"] == "FAILED"
            assert status["error_code"] == "DAEMON_ACTION_FAILED"
            assert status["receipt"]["action_id"] == action.action_id
            assert status["receipt"]["usable_for_real_execution"] is False
            monkeypatch.setattr(runtime, "submit_action", submit)
            _assert_one_final_receipt(service, action, status["receipt"])
            assert (
                runtime.action_gateway.get_receipt(action.action_id).final_state
                is ActionState.FAILED
            )
        finally:
            service.close()
    with DaemonLedger(database, key_path=key) as ledger:
        restored = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        restored.start()
        try:
            assert restored.request_action(action, owner) == status
        finally:
            restored.close()
        terminal = ledger.events(
            entity_kind="ACTION", entity_id=action.action_id, event_type="ACTION_TERMINAL"
        )
        assert len(terminal) == 1 and terminal[0].payload["receipt"] == status["receipt"]
    assert submitted == [action.action_id]


@pytest.mark.parametrize(
    "damage",
    [
        "verification",
        "exception",
        "broken_ack",
        "nonterminal",
        "rewritten",
        "changed_evidence_type",
        "invalid_evidence_key",
        "lost_goal",
        "invalid_ack",
        "missing_ack",
        "stop_fault",
        "stop_changed",
    ],
)
def test_untrusted_outcome_after_dispatch_requires_stop_and_review(tmp_path, monkeypatch, damage):
    # Isolated control plane with an in-process executor and stop spy. No hardware.
    action = _real_action(action_id="invalid-physical-reply", approval_id="permit-fixture")
    owner = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    runtime = _runtime()
    executed = []
    stops = []
    stop_ack = {
        "final_status": "ACKNOWLEDGED",
        "physical_stop_observed": False,
        "observation": {"count": 0},
    }

    def execute(value):
        executed.append(value.action_id)
        if damage == "exception":
            raise RuntimeError("fixture lost the result")
        if damage == "rewritten":
            value.arguments["delta_raw"] = 19
        if damage == "lost_goal":
            return ActionExecutionResult(
                final_state=ActionState.FAILED,
                evidence_level=EvidenceLevel.REQUESTED,
                dispatch_result={"accepted": None},
            )
        return ActionExecutionResult(
            final_state=ActionState.SCHEDULED if damage == "nonterminal" else ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            dispatch_result={"accepted": True},
            verification_result={"measurement": {"1": 1}},
        )

    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.REAL, execute)
    submit = runtime.submit_action

    def corrupt(*args, **kwargs):
        result = submit(*args, **kwargs).to_dict()
        if damage == "verification":
            result["verified"] = False
        if damage == "changed_evidence_type":
            result["verification_result"]["measurement"] = {"1": True}
        if damage == "invalid_evidence_key":
            result["verification_result"]["measurement"] = {1: 1}
        if damage in ("broken_ack", "stop_fault", "stop_changed"):
            result["dispatch_result"] = None
        if damage == "invalid_ack":
            result["dispatch_result"] = {"accepted": 1}
        if damage == "missing_ack":
            result["dispatch_result"] = {}
        return result

    def stop(reason, **kwargs):
        stops.append(reason)
        if damage == "stop_fault":
            return {"final_status": "ACKNOWLEDGED", "measurement": float("nan")}
        return stop_ack

    monkeypatch.setattr(runtime, "submit_action", corrupt)
    monkeypatch.setattr(runtime, "request_emergency_stop", stop)
    database, key = tmp_path / "ledger", tmp_path / "key"
    with DaemonLedger(database, key_path=key) as ledger:
        permits = PermitAuthority(ledger=ledger)
        permits.register(
            ExecutionPermit(
                permit_id="permit-fixture",
                principal_id="operator-1",
                peer_uid=owner.uid,
                body_id=action.body_id,
                body_snapshot_hash=action.body_snapshot_hash,
                capabilities=(action.capability_id,),
                action_intent_hash=action_intent_hash(action),
                expires_at=datetime.now(UTC) + timedelta(minutes=1),
            )
        )
        service = DaemonControlPlane(runtime=runtime, permits=permits, ledger=ledger)
        service.start()
        try:
            service.arm_runtime("isolated executor test", owner)
            service.request_action(action, owner)
            service._jobs[action.action_id].future.result(timeout=2)
            status = service.get_action_status(action.action_id, owner)
            assert executed == [action.action_id]
            assert stops and len(stops) == 1
            stop_ack["observation"]["count"] = 999
            assert status["state"] == "FINISHED" and status["final_state"] == "FAILED"
            receipt = status["receipt"]
            assert receipt["usable_for_real_execution"] is False
            emergency = receipt["verification_result"]["emergency_stop"]
            assert emergency["physical_stop_observed"] is False
            if damage == "stop_fault":
                assert emergency["final_status"] == "FAILED"
            else:
                assert emergency["observation"]["count"] == 0
            assert service.get_runtime_status(owner)["supervision_state"] == "ESTOPPED"
            assert service.get_runtime_status(owner)["recovery"]["required"] is True
            assert service.request_action(action, owner) == status
            monkeypatch.setattr(runtime, "submit_action", submit)
            _assert_one_final_receipt(service, action, status["receipt"])
        finally:
            service.close()

    with DaemonLedger(database, key_path=key) as ledger:
        restored = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        restored.start()
        try:
            assert restored.get_runtime_status(owner)["recovery"]["required"] is True
            assert restored.get_action_status(action.action_id, owner) == status
        finally:
            restored.close()
        assert len(ledger.events(entity_kind="ACTION", event_type="ACTION_TERMINAL")) == 1
    assert executed == [action.action_id]


def test_local_admission_detaches_original_arguments_before_dispatch():
    runtime = _runtime()
    action = _shadow_action(action_id="immutable-in-process")
    action.arguments["profile"] = {"target": [1, 2]}
    original = _shadow_action(action_id=action.action_id)
    original.deadline_at = action.deadline_at
    original.arguments["profile"] = {"target": [1, 2]}
    owner = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    entered, resume = threading.Event(), threading.Event()
    dispatched = []

    def execute(envelope):
        entered.set()
        assert resume.wait(3)
        dispatched.append(envelope.arguments["profile"]["target"][0])
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED, evidence_level=EvidenceLevel.TASK_VERIFIED
        )

    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.SHADOW, execute)
    service = DaemonControlPlane(runtime=runtime)
    service.start()
    try:
        ticket = service.request_action(action, owner)
        assert entered.wait(3)
        action.arguments["profile"]["target"][0] = 77
        resume.set()
        service._jobs[original.action_id].future.result(timeout=2)
        assert dispatched == [1]
        assert (
            service.request_action(original, owner)["action_intent_hash"]
            == ticket["action_intent_hash"]
        )
        assert dispatched == [1]
    finally:
        resume.set()
        service.close()


def test_completed_receipt_does_not_alias_executor_or_reader(daemon_client):
    client, runtime, _, daemon = daemon_client
    action = _shadow_action(action_id="snapshot-return")
    evidence = {"telemetry": {"sample": 42}}
    runtime.action_gateway.register_executor(
        action.capability_id,
        ExecutionMode.SHADOW,
        lambda _: ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            verification_result=evidence,
        ),
    )
    client.request_action(action)
    final = client.wait_for_action(action.action_id, timeout_sec=2)
    assert final["receipt"]["verification_result"]["telemetry"]["sample"] == 42
    evidence["telemetry"]["sample"] = 7
    assert client.get_execution_receipt(action.action_id)["receipt"] == final["receipt"]
    peer = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
    for read in (daemon.service.get_action_status, daemon.service.get_execution_receipt):
        read(action.action_id, peer)["receipt"]["verification_result"]["telemetry"]["sample"] = -1
        assert client.get_execution_receipt(action.action_id)["receipt"] == final["receipt"]


def test_authenticated_receipt_must_match_its_immutable_action(tmp_path: Path) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    action = _shadow_action(action_id="action-invalid-durable-receipt")
    timestamp = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    runtime = _runtime()
    receipt = runtime.action_gateway.reject(
        action,
        code="TEST_REJECTION",
        message="test receipt",
    ).to_dict()
    receipt["mode"] = "REAL"
    receipt["execution_mode"] = "REAL"
    with DaemonLedger(database, key_path=key) as ledger:
        ledger.append(
            "ACTION_SUBMITTED",
            entity_kind="ACTION",
            entity_id=action.action_id,
            payload={
                "action": action.to_dict(),
                "peer": peer.to_dict(),
                "submitted_at": timestamp,
            },
        )
        ledger.append(
            "ACTION_TERMINAL",
            entity_kind="ACTION",
            entity_id=action.action_id,
            payload={
                "scheduler_state": "FINISHED",
                "finished_at": timestamp,
                "receipt": receipt,
            },
        )

    with (
        DaemonLedger(database, key_path=key) as ledger,
        pytest.raises(LedgerIntegrityError, match="immutable action"),
    ):
        DaemonControlPlane(runtime=_runtime(), ledger=ledger)


def test_incomplete_real_action_requires_operator_review_after_restart(
    tmp_path: Path,
) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    interrupted = _real_action(action_id="action-interrupted-real")
    submitted_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    with DaemonLedger(database, key_path=key) as ledger:
        ledger.append(
            "ACTION_SUBMITTED",
            entity_kind="ACTION",
            entity_id=interrupted.action_id,
            payload={
                "action": interrupted.to_dict(),
                "peer": peer.to_dict(),
                "submitted_at": submitted_at,
            },
        )
        ledger.append(
            "ACTION_STARTED",
            entity_kind="ACTION",
            entity_id=interrupted.action_id,
            payload={"started_at": submitted_at},
        )

    with DaemonLedger(database, key_path=key) as ledger:
        runtime = _runtime()
        restored = DaemonControlPlane(runtime=runtime, ledger=ledger)
        restored.start()
        status = restored.get_action_status(interrupted.action_id, peer)
        runtime_status = restored.get_runtime_status(peer)

        with pytest.raises(ControlPlaneError) as error:
            restored.request_action(_real_action(action_id="action-new-real"), peer)
        restored.close()

    assert status["state"] == "FINISHED"
    assert status["final_state"] == "FAILED"
    assert status["error_code"] == "DAEMON_RESTART_OUTCOME_UNKNOWN"
    assert runtime_status["emergency_stop_latched"] is True
    assert runtime_status["recovery"] == {
        "required": True,
        "action_ids": [interrupted.action_id],
        "real_action_ids": [interrupted.action_id],
    }
    assert error.value.code == "RECOVERY_REVIEW_REQUIRED"


def test_queued_real_action_is_cancelled_without_claiming_restart_dispatch(
    tmp_path: Path,
) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    queued = _real_action(action_id="action-queued-before-restart")
    submitted_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    with DaemonLedger(database, key_path=key) as ledger:
        ledger.append(
            "ACTION_SUBMITTED",
            entity_kind="ACTION",
            entity_id=queued.action_id,
            payload={
                "action": queued.to_dict(),
                "peer": peer.to_dict(),
                "submitted_at": submitted_at,
            },
        )

    with DaemonLedger(database, key_path=key) as ledger:
        runtime = _runtime()
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        status = service.get_action_status(queued.action_id, peer)
        runtime_status = service.get_runtime_status(peer)
        service.close()

    assert status["state"] == "CANCELLED"
    assert status["final_state"] == "CANCELLED"
    assert status["error_code"] == "DAEMON_RESTART_CANCELLED_BEFORE_DISPATCH"
    assert runtime_status["recovery"]["required"] is False
    assert runtime_status["emergency_stop_requests"] == 0


def test_only_daemon_uid_can_persistently_acknowledge_restart_recovery(
    tmp_path: Path,
) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    daemon_peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    interrupted = _real_action(action_id="action-review-required")
    started_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    with DaemonLedger(database, key_path=key) as ledger:
        ledger.append(
            "ACTION_SUBMITTED",
            entity_kind="ACTION",
            entity_id=interrupted.action_id,
            payload={
                "action": interrupted.to_dict(),
                "peer": daemon_peer.to_dict(),
                "submitted_at": started_at,
            },
        )
        ledger.append(
            "ACTION_STARTED",
            entity_kind="ACTION",
            entity_id=interrupted.action_id,
            payload={"started_at": started_at},
        )

    with DaemonLedger(database, key_path=key) as ledger:
        service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        service.start()
        other_peer = PeerCredentials(
            pid=202,
            uid=os.geteuid() + 1,
            gid=os.getegid(),
        )
        with pytest.raises(ControlPlaneError) as denied:
            service.acknowledge_recovery("reviewed evidence", other_peer)
        with pytest.raises(ControlPlaneError) as invalid_reason:
            service.acknowledge_recovery("x" * 1025, daemon_peer)

        initial = service.get_runtime_status(daemon_peer)
        assert initial["supervision_state"] == "ESTOPPED"
        assert initial["real_armed"] is False
        assert "recovery_review_id" not in service.get_runtime_status(other_peer)
        assert initial["recovery_review_id"]
        acknowledgement = service.acknowledge_recovery(
            "operator reviewed unknown physical outcome",
            daemon_peer,
            review_id=initial["recovery_review_id"],
        )
        assert "recovery_review_id" not in service.get_runtime_status(daemon_peer)
        assert service.get_runtime_status(daemon_peer)["real_armed"] is False
        new_action = _real_action(action_id="action-after-review")
        service.request_action(new_action, daemon_peer)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            new_status = service.get_action_status(new_action.action_id, daemon_peer)
            if new_status["state"] == "FINISHED":
                break
            time.sleep(0.01)
        else:
            pytest.fail("post-review action did not finish")
        service.close()

    with DaemonLedger(database, key_path=key) as ledger:
        restarted = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        restarted.start()
        recovery = restarted.get_runtime_status(daemon_peer)["recovery"]
        restarted.close()

    assert denied.value.code == "PERMISSION_DENIED"
    assert invalid_reason.value.code == "INVALID_ARGUMENT"
    assert acknowledgement["acknowledged"] is True
    assert acknowledgement["recovery_required"] is False
    assert new_status["error_code"] == "AUTHORIZATION_REQUIRED"
    assert recovery == {"required": False, "action_ids": [], "real_action_ids": []}


def test_daemon_client_acknowledges_recovery_through_authenticated_rpc(
    tmp_path: Path,
) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    peer = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
    interrupted = _real_action(action_id="action-rpc-recovery")
    started_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    with DaemonLedger(database, key_path=key) as ledger:
        ledger.append(
            "ACTION_SUBMITTED",
            entity_kind="ACTION",
            entity_id=interrupted.action_id,
            payload={
                "action": interrupted.to_dict(),
                "peer": peer.to_dict(),
                "submitted_at": started_at,
            },
        )
        ledger.append(
            "ACTION_STARTED",
            entity_kind="ACTION",
            entity_id=interrupted.action_id,
            payload={"started_at": started_at},
        )

    with DaemonLedger(database, key_path=key) as ledger:
        daemon = RosclawDaemon(
            service=DaemonControlPlane(runtime=_runtime(), ledger=ledger),
            socket_path=tmp_path / "run" / "rosclawd.sock",
        )
        daemon.start()
        client = DaemonClient(socket_path=daemon.socket_path)
        try:
            assert client.get_runtime_status()["recovery"]["required"] is True
            with pytest.raises(DaemonRequestError) as unbound:
                client.call("runtime.recovery.acknowledge", {"reason": "legacy review"})
            assert unbound.value.code == "METHOD_NOT_ALLOWED"
            token = client.get_runtime_status()["recovery_review_id"]
            with pytest.raises(DaemonRequestError) as mismatch:
                client.acknowledge_recovery("wrong incident", review_id="other")
            assert mismatch.value.code == "RECOVERY_REVIEW_CHANGED"
            assert client.get_runtime_status()["recovery_review_id"] == token
            result = client.acknowledge_recovery("operator reviewed RPC evidence", review_id=token)
            assert result["review_id"] == token
            before_retry = len(ledger.events(entity_kind="RECOVERY"))
            with pytest.raises(DaemonRequestError) as consumed:
                client.acknowledge_recovery("already reviewed", review_id=token)
            assert consumed.value.code == "RECOVERY_REVIEW_CHANGED"
            assert len(ledger.events(entity_kind="RECOVERY")) == before_retry
            assert ledger.events(entity_kind="RECOVERY")[-1].payload["review_id"] == token
            assert client.get_runtime_status()["supervision_state"] == "ESTOPPED"
            assert client.get_runtime_status()["recovery"]["required"] is False
        finally:
            daemon.stop()

    assert result["acknowledged"] is True
    assert result["action_ids"] == [interrupted.action_id]
    assert result["emergency_stop_latched"] is True


def test_pending_recovery_relatches_estop_on_every_daemon_restart(tmp_path: Path) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    interrupted = _real_action(action_id="action-repeated-restart")
    started_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    with DaemonLedger(database, key_path=key) as ledger:
        ledger.append(
            "ACTION_SUBMITTED",
            entity_kind="ACTION",
            entity_id=interrupted.action_id,
            payload={
                "action": interrupted.to_dict(),
                "peer": peer.to_dict(),
                "submitted_at": started_at,
            },
        )
        ledger.append(
            "ACTION_STARTED",
            entity_kind="ACTION",
            entity_id=interrupted.action_id,
            payload={"started_at": started_at},
        )

    with DaemonLedger(database, key_path=key) as ledger:
        first_runtime = _runtime()
        first = DaemonControlPlane(runtime=first_runtime, ledger=ledger)
        first.start()
        assert first.get_runtime_status(peer)["emergency_stop_latched"] is True
        old = first.get_runtime_status(peer)["recovery_review_id"]
        first.close()

    with DaemonLedger(database, key_path=key) as ledger:
        second_runtime = _runtime()
        second = DaemonControlPlane(runtime=second_runtime, ledger=ledger)
        second.start()
        with pytest.raises(ControlPlaneError) as stale:
            second.acknowledge_recovery("previous generation", peer, review_id=old)
        assert stale.value.code == "RECOVERY_REVIEW_CHANGED"
        second_status = second.get_runtime_status(peer)
        assert second_status["recovery_review_id"] != old
        second.close()

    assert second_status["recovery"]["required"] is True
    assert second_status["emergency_stop_latched"] is True
    assert second_status["emergency_stop_requests"] == 1
    assert second_status["supervision_state"] == "ESTOPPED"


@pytest.mark.parametrize("phase", ["before_latch", "after_latch", "raised"])
def test_daemon_fences_arm_and_counts_stop_before_runtime_returns(phase, monkeypatch):
    runtime = _runtime()
    service = DaemonControlPlane(runtime=runtime)
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    entered = threading.Barrier(3)
    release = threading.Event()
    original = runtime.request_emergency_stop

    def hold(*args, **kwargs):
        if phase == "raised":
            raise RuntimeError("stop channel failed")
        if phase == "after_latch":
            receipt = original(*args, **kwargs)
        entered.wait(timeout=2)
        assert release.wait(4)
        return receipt if phase == "after_latch" else original(*args, **kwargs)

    service.start()
    try:
        service.arm_runtime("test", peer)
        with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as pool:
            patch.setattr(runtime, "request_emergency_stop", hold)
            futures = [pool.submit(service._request_safety_stop, "fault") for _ in range(2)]
            try:
                if phase == "raised":
                    for future in futures:
                        assert future.result(timeout=2)["final_status"] == "FAILED"
                else:
                    entered.wait(timeout=2)
                status = service.get_runtime_status(peer)
                assert status["emergency_stop_requests"] == 2
                assert status["supervision_state"] == "ESTOPPED"
                assert status["emergency_stop_latched"] is (phase == "after_latch")
                with pytest.raises(ControlPlaneError) as denied:
                    service.arm_runtime("try again", peer)
                assert denied.value.code == "EMERGENCY_STOP_LATCHED"
                assert status["emergency_stop_in_flight"] == (0 if phase == "raised" else 2)
            finally:
                release.set()
            for future in futures:
                assert future.result(timeout=2)["physical_stop_observed"] is False
        status = service.get_runtime_status(peer)
        assert status["emergency_stop_requests"] == 2
        assert status["emergency_stop_in_flight"] == 0
        assert status["supervision_state"] == "ESTOPPED"
    finally:
        service.close()


def test_start_cannot_erase_an_early_failed_stop(monkeypatch):
    service = DaemonControlPlane(runtime=_runtime())
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())

    def failed(*args, **kwargs):
        raise OSError("stop channel failed")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(service.runtime, "request_emergency_stop", failed)
            assert service._request_safety_stop("start")["final_status"] == "FAILED"
        service.start()
        assert service.get_runtime_status(peer)["supervision_state"] == "ESTOPPED"
        with pytest.raises(ControlPlaneError) as denied:
            service.arm_runtime("try again", peer)
        assert denied.value.code == "EMERGENCY_STOP_LATCHED"
    finally:
        service.close()


def test_runtime_latch_takes_precedence_over_armed_status():
    service = DaemonControlPlane(runtime=_runtime())
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    service.start()
    try:
        service.arm_runtime("test", peer)
        service.runtime.request_emergency_stop("runtime event")
        status = service.get_runtime_status(peer)
        assert status["supervision_state"] == "ESTOPPED"
        assert status["emergency_stop_requests"] == 0
        assert status["emergency_stop_generation"] == 1
    finally:
        service.close()


def test_repeated_restart_recovery_never_discards_pending_real_actions(
    tmp_path: Path,
) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    actions = [
        _real_action(action_id="action-recovery-a"),
        _real_action(action_id="action-recovery-b"),
    ]
    timestamp = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    receipt_runtime = _runtime()
    with DaemonLedger(database, key_path=key) as ledger:
        for action in actions:
            ledger.append(
                "ACTION_SUBMITTED",
                entity_kind="ACTION",
                entity_id=action.action_id,
                payload={
                    "action": action.to_dict(),
                    "peer": peer.to_dict(),
                    "submitted_at": timestamp,
                },
            )
            ledger.append(
                "ACTION_STARTED",
                entity_kind="ACTION",
                entity_id=action.action_id,
                payload={"started_at": timestamp},
            )
        action_ids = [action.action_id for action in actions]
        ledger.append(
            "RECOVERY_REQUIRED",
            entity_kind="RECOVERY",
            entity_id="rosclawd",
            payload={
                "action_ids": action_ids,
                "real_action_ids": action_ids,
                "required_at": timestamp,
                "reason": "interrupted_real_action_outcome_unknown",
            },
        )
        first_receipt = receipt_runtime.action_gateway.reject(
            actions[0],
            code="DAEMON_RESTART_OUTCOME_UNKNOWN",
            message="first action was terminalized before another restart",
            state=ActionState.FAILED,
        ).to_dict()
        ledger.append(
            "ACTION_TERMINAL",
            entity_kind="ACTION",
            entity_id=actions[0].action_id,
            payload={
                "scheduler_state": "FINISHED",
                "finished_at": timestamp,
                "receipt": first_receipt,
            },
        )

    with DaemonLedger(database, key_path=key) as ledger:
        service = DaemonControlPlane(
            runtime=_runtime(), ledger=ledger, max_queued_actions=1, max_retained_actions=1
        )
        # Even an older terminal REAL job may need publication reconciliation.
        assert set(service._jobs) == set(action_ids)
        service.start()
        status = service.get_runtime_status(peer)
        second_action = service.get_action_status(actions[1].action_id, peer)
        service.close()

    assert status["recovery"] == {
        "required": True,
        "action_ids": action_ids,
        "real_action_ids": action_ids,
    }
    assert second_action["error_code"] == "DAEMON_RESTART_OUTCOME_UNKNOWN"


def test_action_status_receipt_and_cancel_are_bound_to_authenticated_uid(
    daemon_client: tuple[DaemonClient, Runtime, PermitAuthority, RosclawDaemon],
) -> None:
    client, _runtime_instance, _permits, daemon = daemon_client
    action_id = "action-owner-bound"
    ticket = client.request_action(_shadow_action(action_id=action_id))
    other_peer = PeerCredentials(pid=99999, uid=os.geteuid() + 1, gid=os.getegid())

    for ref in (ticket["action_ref"], "ref_" + "0" * 32):
        with pytest.raises(ControlPlaneError) as denied:
            daemon._dispatch(
                "action.cancel_bound", {"action_id": action_id, "expected_action_ref": ref}, other_peer
            )
        assert denied.value.code == "ACTION_OWNERSHIP_MISMATCH"

    for operation in (
        daemon.service.get_action_status,
        daemon.service.get_execution_receipt,
        daemon.service.cancel_action,
    ):
        with pytest.raises(ControlPlaneError) as error:
            operation(action_id, other_peer)
        assert error.value.code == "ACTION_OWNERSHIP_MISMATCH"


def test_active_handoff_filters_by_peer_and_body_without_adopting_a_lease(
    daemon_client: tuple[DaemonClient, Runtime, PermitAuthority, RosclawDaemon],
) -> None:
    client, runtime, _, daemon = daemon_client
    running, release = threading.Event(), threading.Event()
    action = _shadow_action(action_id="handoff-once")
    action.body_snapshot_hash = "sha256:" + "b" * 64
    action.arguments = {"private": "controller input"}
    action.authorization = AuthorizationContext(approval_id="approval-private")

    def execute(envelope: ActionEnvelope) -> ActionExecutionResult:
        running.set()
        assert release.wait(5)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED, evidence_level=EvidenceLevel.TASK_VERIFIED
        )

    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.SHADOW, execute)
    ticket = client.request_action(action)
    fresh = DaemonClient(socket_path=client.socket_path)
    try:
        assert running.wait(2)
        sample = fresh.list_active_actions(action.body_id)
        assert sample["daemon_instance_id"] == client.get_runtime_status()["daemon_instance_id"]
        assert sample["body_id"] == action.body_id
        assert sample["truncated"] is sample["usable_for_real_execution"] is False
        (item,) = sample["active_actions"]
        assert item["action_id"] == action.action_id and item["state"] == "RUNNING"
        assert item["execution_mode"] == "SHADOW"
        assert item["capability_id"] == action.capability_id
        assert item["body_snapshot_hash"] == action.body_snapshot_hash
        assert item["action_intent_hash"] == action_intent_hash(action)
        assert item["deadline_at"] == action.to_dict()["deadline_at"]
        assert item["required_evidence"] == "TASK_VERIFIED"
        assert item["orphan_policy"] == "STOP_ON_CLIENT_LOSS"
        assert item["cancel_requested"] is False
        assert item["lease_expires_at"] == ticket["action_lease"]["expires_at"]
        for private in ("actor_id", "session_id", "arguments", "approval", "controller input"):
            assert private not in str(sample)
        assert fresh.list_active_actions("RH56-test")["active_actions"] == []
        outsider = PeerCredentials(pid=88, uid=os.geteuid() + 1, gid=os.getegid())
        assert daemon.service.list_active_actions(action.body_id, outsider)["active_actions"] == []
        assert not fresh._action_leases
        assert fresh.get_action_status(action.action_id)["action_lease"] == ticket["action_lease"]
    finally:
        release.set()
    assert client.wait_for_action(action.action_id, timeout_sec=2)["state"] == "FINISHED"
    assert fresh.list_active_actions(action.body_id)["active_actions"] == []


def test_active_handoff_is_bounded_and_does_not_inherit_admin_access() -> None:
    runtime = _runtime()
    running, release = threading.Event(), threading.Event()
    owner = PeerCredentials(pid=52, uid=os.geteuid() + 1, gid=os.getegid())
    admin = PeerCredentials(pid=53, uid=os.geteuid(), gid=os.getegid())

    def wait(action: ActionEnvelope) -> ActionExecutionResult:
        running.set()
        assert release.wait(5)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED, evidence_level=EvidenceLevel.TASK_VERIFIED
        )

    runtime.action_gateway.register_executor("rh56.finger.move", ExecutionMode.SHADOW, wait)
    service = DaemonControlPlane(runtime=runtime, max_workers=1)
    service.start()
    try:
        for n in range(9):
            service.request_action(_shadow_action(action_id=f"pending-{n}"), owner)
        assert running.wait(2)
        sample = service.list_active_actions("rh56-test", owner)
        assert sample["truncated"] is True
        assert [job["state"] for job in sample["active_actions"]] == ["RUNNING"] + ["QUEUED"] * 7
        empty = service.list_active_actions("rh56-test", admin)
        assert empty["active_actions"] == [] and empty["truncated"] is False
    finally:
        release.set()
        service.close()


@pytest.mark.parametrize("params", [{}, {"body_id": "  "}, {"body_id": "b", "uid": 2}])
def test_active_handoff_rejects_ambiguous_or_spoofed_scope(daemon_client, params) -> None:
    with pytest.raises(DaemonRequestError) as error:
        daemon_client[0].call("action.active", params)
    assert error.value.code == "INVALID_ARGUMENT"


def test_client_rejects_daemon_uid_outside_operator_expectation(
    daemon_client: tuple[DaemonClient, Runtime, PermitAuthority, RosclawDaemon],
) -> None:
    client, _runtime_instance, _permits, _daemon = daemon_client
    guarded_client = DaemonClient(
        socket_path=client.socket_path,
        expected_daemon_uid=os.geteuid() + 1,
    )

    with pytest.raises(DaemonSecurityError) as error:
        guarded_client.get_runtime_status()

    assert error.value.code == "UNEXPECTED_DAEMON_UID"


def test_client_rejects_socket_inside_writable_directory() -> None:
    # xdist 实证（0911 验证）：xdist 的 tmp 路径带 popen-gwN 段，拼接
    # socket 名后超过 AF_UNIX sun_path 107 字节上限——socket 目录用
    # 短前缀 mkdtemp（安全语义不变：目录 0o777 可写即攻击面）。
    runtime_dir = Path(tempfile.mkdtemp(prefix="rsock-")) / "attacker-controlled"
    runtime_dir.mkdir()
    runtime_dir.chmod(0o777)
    socket_path = runtime_dir / "rosclawd.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        listener.bind(str(socket_path))
        socket_path.chmod(0o600)

        with pytest.raises(DaemonSecurityError) as error:
            DaemonClient(socket_path=socket_path).get_runtime_status()
    finally:
        listener.close()

    assert error.value.code == "WRITABLE_SOCKET_DIRECTORY"


def test_daemon_side_single_use_permit_allows_exactly_one_dispatch(
    daemon_client: tuple[DaemonClient, Runtime, PermitAuthority, RosclawDaemon],
) -> None:
    client, runtime, permits, _daemon = daemon_client
    dispatched: list[str] = []

    def execute(action: ActionEnvelope) -> ActionExecutionResult:
        dispatched.append(action.action_id)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.DRIVER_CONFIRMED,
            authorization_decision={"authorized": True},
            dispatch_result={"accepted": True},
            driver_ack={"acknowledged": True},
        )

    runtime.action_gateway.register_executor(
        "rh56.finger.move",
        ExecutionMode.REAL,
        execute,
    )
    first = _real_action(action_id="action-allowed", approval_id="permit-daemon")
    permits.register(
        ExecutionPermit(
            permit_id="permit-daemon",
            principal_id="operator-1",
            peer_uid=os.getuid(),
            body_id="rh56-test",
            body_snapshot_hash="sha256:body",
            capabilities=("rh56.finger.move",),
            action_intent_hash=action_intent_hash(first),
            expires_at=datetime.now(UTC) + timedelta(minutes=1),
            max_uses=1,
        )
    )

    second = _real_action(action_id="action-replay", approval_id="permit-daemon")
    first_receipt = client.wait_for_action(
        client.request_action(first)["action_id"],
        timeout_sec=2.0,
    )["receipt"]
    second_receipt = client.wait_for_action(
        client.request_action(second)["action_id"],
        timeout_sec=2.0,
    )["receipt"]

    assert first_receipt["final_state"] == "COMPLETED"
    assert second_receipt["final_state"] == "BLOCKED"
    assert second_receipt["errors"][0]["code"] == "PERMIT_EXHAUSTED"
    assert dispatched == ["action-allowed"]
    assert client.get_runtime_status()["hardware_actions_executed"] == 1


def test_operator_permit_rpc_audits_and_dispatches_one_exact_action(
    tmp_path: Path,
) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    runtime = _runtime()
    dispatched: list[str] = []

    def execute(action: ActionEnvelope) -> ActionExecutionResult:
        dispatched.append(action.action_id)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.DRIVER_CONFIRMED,
            authorization_decision={"authorized": True},
            dispatch_result={"accepted": True},
            driver_ack={"acknowledged": True},
        )

    runtime.action_gateway.register_executor(
        "rh56.finger.move",
        ExecutionMode.REAL,
        execute,
    )
    with DaemonLedger(database, key_path=key) as ledger:
        daemon = RosclawDaemon(
            service=DaemonControlPlane(runtime=runtime, ledger=ledger),
            socket_path=tmp_path / "run" / "rosclawd.sock",
        )
        daemon.start()
        client = DaemonClient(socket_path=daemon.socket_path)
        try:
            client.create_session(
                session_id="session-1",
                actor_id="codex-agent",
                agent_framework="codex",
                body_scope=["rh56-test"],
                capability_scope=["rh56.finger.move"],
                ttl_ms=60_000,
            )
            client.arm_runtime("operator preflight complete")
            proposal = _real_action(
                action_id="action-operator-approved",
                approval_id="caller-supplied-value-is-replaced",
            )
            issued = client.issue_execution_permit(
                proposal,
                principal_id="operator-reviewer",
                target_peer_uid=os.geteuid(),
                expires_in_sec=30.0,
                reason="reviewed bounded hand motion and clear workspace",
            )
            authorized = issued["authorized_action"]
            first_receipt = client.wait_for_action(
                client.request_action(authorized)["action_id"],
                timeout_sec=2.0,
            )["receipt"]
            replay = {**authorized, "action_id": "action-operator-replay"}
            second_receipt = client.wait_for_action(
                client.request_action(replay)["action_id"],
                timeout_sec=2.0,
            )["receipt"]
            registration = next(
                event
                for event in ledger.events(entity_kind="PERMIT")
                if event.event_type == "PERMIT_REGISTERED"
            )
        finally:
            daemon.stop()

    permit = issued["permit"]
    assert permit["peer_uid"] == os.geteuid()
    assert permit["max_uses"] == 1
    assert permit["session_id"] == "session-1"
    assert authorized["authorization"] == {
        "principal_id": "operator-reviewer",
        "approved": True,
        "approval_id": permit["permit_id"],
        "scopes": ["rh56.finger.move"],
    }
    assert issued["operator_approval"]["operator_peer"]["uid"] == os.geteuid()
    assert registration.payload["audit_context"]["reason"].startswith("reviewed bounded")
    assert first_receipt["final_state"] == "COMPLETED"
    assert second_receipt["final_state"] == "BLOCKED"
    assert second_receipt["errors"][0]["code"] == "PERMIT_EXHAUSTED"
    assert dispatched == ["action-operator-approved"]


def test_operator_permit_rpc_rejects_non_daemon_uid_before_other_checks(
    tmp_path: Path,
) -> None:
    with DaemonLedger(
        tmp_path / "state" / "ledger.sqlite3",
        key_path=tmp_path / "state" / "ledger.key",
    ) as ledger:
        service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        service.start()
        with pytest.raises(ControlPlaneError) as denied:
            service.issue_execution_permit(
                _real_action(action_id="action-untrusted-issuer"),
                principal_id="untrusted-agent",
                target_peer_uid=os.geteuid() + 1,
                expires_in_sec=60.0,
                reason="Agent attempted self-approval",
                peer=PeerCredentials(
                    pid=123,
                    uid=os.geteuid() + 1,
                    gid=os.getegid(),
                ),
            )
        service.close()

    assert denied.value.code == "PERMISSION_DENIED"


def test_operator_permit_rpc_fails_closed_for_unusable_proposals(tmp_path: Path) -> None:
    peer = PeerCredentials(pid=123, uid=os.geteuid(), gid=os.getegid())
    proposal = _real_action(action_id="action-issuer-preconditions")
    runtime = _runtime()
    with DaemonLedger(
        tmp_path / "state" / "ledger.sqlite3",
        key_path=tmp_path / "state" / "ledger.key",
    ) as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        service.create_session(
            session_id=proposal.session_id,
            actor_id=proposal.actor_id,
            agent_framework=proposal.agent_framework,
            body_scope=[proposal.body_id],
            capability_scope=[proposal.capability_id],
            ttl_ms=60_000,
            peer=peer,
        )

        with pytest.raises(ControlPlaneError) as disarmed:
            service.issue_execution_permit(
                proposal,
                principal_id="operator-1",
                target_peer_uid=peer.uid,
                expires_in_sec=30.0,
                reason="preflight",
                peer=peer,
            )
        service.arm_runtime("test preflight complete", peer)
        with pytest.raises(ControlPlaneError) as no_executor:
            service.issue_execution_permit(
                proposal,
                principal_id="operator-1",
                target_peer_uid=peer.uid,
                expires_in_sec=30.0,
                reason="preflight",
                peer=peer,
            )
        with pytest.raises(ControlPlaneError) as invalid_ttl:
            service.issue_execution_permit(
                proposal,
                principal_id="operator-1",
                target_peer_uid=peer.uid,
                expires_in_sec=float("nan"),
                reason="preflight",
                peer=peer,
            )
        service.close()

    assert disarmed.value.code == "RUNTIME_DISARMED"
    assert no_executor.value.code == "REAL_EXECUTOR_UNAVAILABLE"
    assert invalid_ttl.value.code == "INVALID_ARGUMENT"


def test_emergency_stop_uses_daemon_driver_even_if_async_subsystems_are_absent(
    daemon_client: tuple[DaemonClient, Runtime, PermitAuthority, RosclawDaemon],
) -> None:
    client, runtime, _permits, _daemon = daemon_client

    class Driver:
        def emergency_stop(self) -> dict[str, Any]:
            return {
                "acknowledged": True,
                "physical_stop_observed": False,
                "execution_mode": "REAL",
            }

    runtime.register_driver("rh56", Driver())

    receipt = client.emergency_stop("operator halt", source="test")

    assert receipt["request_dispatched"] is True
    assert receipt["driver_acknowledged"] is True
    assert receipt["physical_stop_observed"] is False
    assert receipt["final_status"] == "ACKNOWLEDGED"
    assert receipt["authenticated_peer"]["uid"] == os.geteuid()
    assert receipt["requested_source"] == "test"


def test_unexpected_executor_failure_produces_terminal_failure_receipt(
    daemon_client: tuple[DaemonClient, Runtime, PermitAuthority, RosclawDaemon],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, runtime, _permits, _daemon = daemon_client

    def fail(_action: ActionEnvelope, *, admit_dispatch: Any = None) -> None:
        raise RuntimeError("executor implementation crashed")

    monkeypatch.setattr(runtime, "submit_action", fail)
    ticket = client.request_action(_shadow_action(action_id="action-daemon-failure"))
    status = client.wait_for_action(ticket["action_id"], timeout_sec=2.0)

    assert status["state"] == "FINISHED"
    assert status["receipt"]["final_state"] == "FAILED"
    assert status["receipt"]["errors"][0]["code"] == "DAEMON_ACTION_FAILED"


def test_terminal_fault_survives_reconciliation_without_exporting_private_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rosclaw.daemon.receipt_feed import project_event, receipt_fact, receipt_source_id

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("private-worker-info")

    path = tmp_path / "private" / "ledger"
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    action = _shadow_action(action_id="fault-durable")
    with DaemonLedger(path) as ledger:
        runtime = _runtime()
        monkeypatch.setattr(runtime, "submit_action", fail)
        service = DaemonControlPlane(runtime=runtime, ledger=ledger, receipt_feed_scope="lab")
        service.start()
        try:
            service.request_action(action, peer)
            until = time.monotonic() + 3
            while time.monotonic() < until:
                if service.get_action_status(action.action_id, peer)["state"] == "FINISHED":
                    break
                time.sleep(0.01)
            result = service.get_execution_receipt(action.action_id, peer)
            (event,) = ledger.events(entity_kind="ACTION", event_type="ACTION_TERMINAL")
            public = project_event(event)["receipt"]
            assert public["fault_code"] == "DAEMON_ACTION_FAILED"
            assert "errors" not in public and "private-worker-info" not in str(public)
            fact = receipt_fact(
                "lab", receipt_source_id(ledger), event.sequence, event.created_at, public
            )
            assert result["receipt_fact_sha256"] == fact["content_hash"]
        finally:
            service.close()
    with DaemonLedger(path) as ledger:
        restored = DaemonControlPlane(runtime=_runtime(), ledger=ledger, receipt_feed_scope="lab")
        try:
            assert restored.get_execution_receipt(action.action_id, peer) == result
        finally:
            restored.close()


def test_action_is_not_dispatched_when_started_event_cannot_be_persisted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    runtime = _runtime()
    dispatched: list[str] = []

    def execute(action: ActionEnvelope) -> ActionExecutionResult:
        dispatched.append(action.action_id)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
        )

    runtime.action_gateway.register_executor(
        "rh56.finger.move",
        ExecutionMode.SHADOW,
        execute,
    )
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    with DaemonLedger(database, key_path=key) as ledger:
        original_append = ledger.append

        def fail_started_event(event_type: str, **kwargs: Any):
            if event_type == "ACTION_STARTED":
                raise LedgerError("injected durable write failure")
            return original_append(event_type, **kwargs)

        monkeypatch.setattr(ledger, "append", fail_started_event)
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        action = _shadow_action(action_id="action-ledger-start-failure")
        service.request_action(action, peer)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            status = service.get_action_status(action.action_id, peer)
            if status["state"] == "FINISHED":
                break
            time.sleep(0.01)
        else:
            pytest.fail("ledger write failure did not produce a terminal action")

        with pytest.raises(ControlPlaneError) as unavailable:
            service.request_action(_shadow_action(action_id="action-after-ledger-failure"), peer)
        runtime_status = service.get_runtime_status(peer)
        service.close()

    assert dispatched == []
    assert status["final_state"] == "FAILED"
    assert status["error_code"] == "DAEMON_LEDGER_WRITE_FAILED"
    assert unavailable.value.code == "LEDGER_UNAVAILABLE"
    assert runtime_status["ledger"]["write_failed"] is True


def test_action_submission_fails_closed_when_ledger_write_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    with DaemonLedger(database, key_path=key) as ledger:
        original_append = ledger.append

        def fail_submission(event_type: str, **kwargs: Any):
            if event_type == "ACTION_SUBMITTED":
                raise LedgerError("injected submission write failure")
            return original_append(event_type, **kwargs)

        monkeypatch.setattr(ledger, "append", fail_submission)
        service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        service.start()
        with pytest.raises(ControlPlaneError) as failure:
            service.request_action(_shadow_action(action_id="action-submit-write-failure"), peer)
        runtime_status = service.get_runtime_status(peer)
        service.close()

    assert failure.value.code == "LEDGER_UNAVAILABLE"
    assert runtime_status["ledger"]["write_failed"] is True
    assert runtime_status["queue"] == {
        "QUEUED": 0,
        "RUNNING": 0,
        "FINISHED": 0,
        "CANCELLED": 0,
    }


def test_executor_scheduling_failure_is_durable_and_never_dispatches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    action = _shadow_action(action_id="action-scheduling-failure")
    with DaemonLedger(database, key_path=key) as ledger:
        service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        service.start()

        def fail_schedule(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("injected executor scheduling failure")

        monkeypatch.setattr(service._executor, "submit", fail_schedule)
        status = service.request_action(action, peer)
        service.close()

    with DaemonLedger(database, key_path=key) as ledger:
        restored = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        restored.start()
        restored_status = restored.get_action_status(action.action_id, peer)
        restored.close()

    assert status["state"] == "FINISHED"
    assert status["final_state"] == "FAILED"
    assert status["error_code"] == "DAEMON_SCHEDULING_FAILED"
    assert restored_status == status


def test_real_terminal_write_failure_revokes_success_and_requests_estop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    runtime = _runtime()
    dispatched: list[str] = []

    def execute(action: ActionEnvelope) -> ActionExecutionResult:
        dispatched.append(action.action_id)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.DRIVER_CONFIRMED,
            authorization_decision={"authorized": True},
            dispatch_result={"accepted": True},
            driver_ack={"acknowledged": True},
        )

    runtime.action_gateway.register_executor(
        "rh56.finger.move",
        ExecutionMode.REAL,
        execute,
    )
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    action = _real_action(
        action_id="action-terminal-ledger-failure",
        approval_id="permit-terminal-ledger-failure",
    )
    with DaemonLedger(database, key_path=key) as ledger:
        permits = PermitAuthority(ledger=ledger)
        permits.register(
            ExecutionPermit(
                permit_id="permit-terminal-ledger-failure",
                principal_id="operator-1",
                peer_uid=peer.uid,
                body_id="rh56-test",
                body_snapshot_hash="sha256:body",
                capabilities=("rh56.finger.move",),
                action_intent_hash=action_intent_hash(action),
                expires_at=datetime.now(UTC) + timedelta(minutes=1),
            )
        )
        original_append = ledger.append

        def fail_terminal_event(event_type: str, **kwargs: Any):
            if event_type == "ACTION_TERMINAL":
                raise LedgerError("injected terminal write failure")
            return original_append(event_type, **kwargs)

        monkeypatch.setattr(ledger, "append", fail_terminal_event)
        service = DaemonControlPlane(
            runtime=runtime,
            permits=permits,
            ledger=ledger,
        )
        service.start()
        service.arm_runtime("test preflight complete", peer)
        # Hold the non-authoritative mirror behind the final decision. Every
        # other observer must already see the same failure while it is stalled.
        staged, release = threading.Event(), threading.Event()
        publish = runtime.action_gateway.publish_receipt

        def delay(pending, receipt):
            staged.set()
            assert release.wait(5)
            return publish(pending, receipt)

        monkeypatch.setattr(runtime.action_gateway, "publish_receipt", delay)
        try:
            service.request_action(action, peer)
            assert staged.wait(2)
            status = service.get_action_status(action.action_id, peer)
            assert status["state"] == "FINISHED"
            runtime_status = service.get_runtime_status(peer)
            assert not runtime.event_bus.get_history("rosclaw.runtime.action.receipt")
            assert runtime.submit_action(action).to_dict() == status["receipt"]
            assert not ledger.events(event_type="ACTION_TERMINAL")
            release.set()
            _assert_one_final_receipt(service, action, status["receipt"])
        finally:
            release.set()
            service.close()

    assert dispatched == [action.action_id]
    assert status["final_state"] == "FAILED"
    assert status["error_code"] == "DAEMON_LEDGER_TERMINAL_WRITE_FAILED"
    assert runtime_status["recovery"]["required"] is True
    assert runtime_status["emergency_stop_latched"] is True
    assert runtime_status["hardware_actions_executed"] == 0


def test_concurrent_real_terminal_failures_accumulate_unknown_outcomes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    runtime = _runtime()
    release = threading.Event()
    dispatched: list[str] = []
    dispatched_lock = threading.Lock()

    def execute(action: ActionEnvelope) -> ActionExecutionResult:
        with dispatched_lock:
            dispatched.append(action.action_id)
        assert release.wait(timeout=5.0)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.DRIVER_CONFIRMED,
            authorization_decision={"authorized": True},
            dispatch_result={"accepted": True},
            driver_ack={"acknowledged": True},
        )

    runtime.action_gateway.register_executor(
        "rh56.finger.move",
        ExecutionMode.REAL,
        execute,
    )
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    actions = [
        _real_action(action_id="action-terminal-failure-a", approval_id="permit-two-uses"),
        _real_action(action_id="action-terminal-failure-b", approval_id="permit-two-uses"),
    ]
    with DaemonLedger(database, key_path=key) as ledger:
        permits = PermitAuthority(ledger=ledger)
        permits.register(
            ExecutionPermit(
                permit_id="permit-two-uses",
                principal_id="operator-1",
                peer_uid=peer.uid,
                body_id="rh56-test",
                body_snapshot_hash="sha256:body",
                capabilities=("rh56.finger.move",),
                action_intent_hash=action_intent_hash(actions[0]),
                expires_at=datetime.now(UTC) + timedelta(minutes=1),
                max_uses=2,
            )
        )
        original_append = ledger.append

        def fail_terminal_event(event_type: str, **kwargs: Any):
            if event_type == "ACTION_TERMINAL":
                raise LedgerError("injected concurrent terminal write failure")
            return original_append(event_type, **kwargs)

        monkeypatch.setattr(ledger, "append", fail_terminal_event)
        service = DaemonControlPlane(
            runtime=runtime,
            permits=permits,
            ledger=ledger,
            max_workers=2,
            max_queued_actions=2,
        )
        service.start()
        service.arm_runtime("test preflight complete", peer)
        for action in actions:
            service.request_action(action, peer)
        start_deadline = time.monotonic() + 2.0
        while time.monotonic() < start_deadline:
            started = [service.get_action_status(action.action_id, peer) for action in actions]
            if all(item["state"] == "RUNNING" for item in started):
                break
            time.sleep(0.01)
        else:
            pytest.fail("concurrent daemon jobs did not start")
        release.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            statuses = [service.get_action_status(action.action_id, peer) for action in actions]
            if all(item["state"] == "FINISHED" for item in statuses):
                break
            time.sleep(0.01)
        else:
            pytest.fail("concurrent terminal failures did not finish")
        runtime_status = service.get_runtime_status(peer)
        with pytest.raises(ControlPlaneError) as failed:
            service.acknowledge_recovery(
                "unreliable journal", peer, review_id=runtime_status["recovery_review_id"]
            )
        assert failed.value.code == "LEDGER_UNAVAILABLE"
        assert service.get_runtime_status(peer)["recovery"]["required"]
        service.close()

    action_ids = sorted(action.action_id for action in actions)
    assert dispatched
    assert len(dispatched) == len(set(dispatched))
    assert set(dispatched).issubset(action_ids)
    assert all(item["error_code"] == "DAEMON_LEDGER_TERMINAL_WRITE_FAILED" for item in statuses)
    assert runtime_status["recovery"] == {
        "required": True,
        "action_ids": action_ids,
        "real_action_ids": action_ids,
    }
    assert runtime_status["hardware_actions_executed"] == 0


def test_stopping_daemon_makes_further_action_requests_impossible(
    tmp_path: Path,
) -> None:
    socket_path = tmp_path / "run" / "rosclawd.sock"
    daemon = RosclawDaemon(
        service=DaemonControlPlane(runtime=_runtime()),
        socket_path=socket_path,
    )
    daemon.start()
    client = DaemonClient(socket_path=socket_path, timeout_sec=0.2)
    assert client.get_runtime_status()["running"] is True

    daemon.stop()

    with pytest.raises(DaemonUnavailableError):
        client.request_action(_real_action(action_id="action-after-stop"))


def test_terminal_action_history_is_bounded_and_releases_gateway_receipts(
    tmp_path: Path,
) -> None:
    runtime = _runtime()
    service = DaemonControlPlane(
        runtime=runtime,
        max_workers=1,
        max_queued_actions=1,
        max_retained_actions=2,
    )
    socket_path = tmp_path / "run" / "rosclawd.sock"
    daemon = RosclawDaemon(service=service, socket_path=socket_path)
    daemon.start()
    client = DaemonClient(socket_path=socket_path)
    action_ids = [f"action-retention-{index}" for index in range(3)]
    try:
        for action_id in action_ids:
            ticket = client.request_action(_shadow_action(action_id=action_id))
            client.wait_for_action(ticket["action_id"], timeout_sec=2.0)

        status = client.get_runtime_status()
        assert status["history"] == {
            "retained": 2,
            "capacity": 2,
            "evicted": 1,
        }
        with pytest.raises(DaemonRequestError) as error:
            client.get_action_status(action_ids[0])
        assert error.value.code == "ACTION_NOT_FOUND"
        assert runtime.action_gateway.get_receipt(action_ids[0]) is None
        assert client.get_action_status(action_ids[1])["state"] == "FINISHED"
        assert client.get_action_status(action_ids[2])["state"] == "FINISHED"
    finally:
        daemon.stop()


def test_queue_rejection_does_not_evict_retained_action_evidence(
    tmp_path: Path,
) -> None:
    runtime = _runtime()
    running = threading.Event()
    release = threading.Event()

    def execute(action: ActionEnvelope) -> ActionExecutionResult:
        if action.action_id == "action-running":
            running.set()
            assert release.wait(timeout=5.0)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
        )

    runtime.action_gateway.register_executor(
        "rh56.finger.move",
        ExecutionMode.SHADOW,
        execute,
    )
    service = DaemonControlPlane(
        runtime=runtime,
        max_workers=1,
        max_queued_actions=1,
        max_retained_actions=2,
    )
    daemon = RosclawDaemon(
        service=service,
        socket_path=tmp_path / "run" / "rosclawd.sock",
    )
    daemon.start()
    client = DaemonClient(socket_path=daemon.socket_path)
    try:
        first = _shadow_action(action_id="action-retained")
        client.wait_for_action(
            client.request_action(first)["action_id"],
            timeout_sec=2.0,
        )
        client.request_action(_shadow_action(action_id="action-running"))
        assert running.wait(timeout=2.0)

        with pytest.raises(DaemonRequestError) as error:
            client.request_action(_shadow_action(action_id="action-rejected"))

        assert error.value.code == "ACTION_QUEUE_FULL"
        assert client.get_action_status(first.action_id)["state"] == "FINISHED"
        assert client.get_runtime_status()["history"] == {
            "retained": 2,
            "capacity": 2,
            "evicted": 0,
        }
    finally:
        release.set()
        daemon.stop()


def test_owner_cancel_reports_request_before_active_action_is_terminal(tmp_path: Path) -> None:
    running = threading.Event()
    release = threading.Event()
    requested = []
    action = _shadow_action(action_id="action-active-cancel")
    owner = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    outsider = PeerCredentials(pid=102, uid=os.geteuid() + 1, gid=os.getegid())

    class Executor:
        def __call__(self, envelope: ActionEnvelope) -> ActionExecutionResult:
            running.set()
            assert release.wait(3.0)
            return ActionExecutionResult(
                final_state=ActionState.CANCELLED,
                evidence_level=EvidenceLevel.REQUESTED,
            )

        def request_cancel(self, action_id: str) -> bool:
            requested.append(action_id)
            return action_id == action.action_id

    runtime = _runtime()
    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.SHADOW, Executor())
    database = tmp_path / "ledger.sqlite3"
    key = tmp_path / "ledger.key"
    with DaemonLedger(database, key_path=key) as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        try:
            service.request_action(action, owner)
            assert running.wait(2.0)
            with pytest.raises(ControlPlaneError) as denied:
                service.cancel_action(action.action_id, outsider)
            assert denied.value.code == "ACTION_OWNERSHIP_MISMATCH"
            pending = service.cancel_action(action.action_id, owner)
            assert pending["cancel_requested"] is True
            assert pending["cancelled"] is False
            assert pending["state"] == "RUNNING"
            active = service.list_active_actions(action.body_id, owner)
            assert active["active_actions"][0]["cancel_requested"] is True
            assert service.cancel_action(action.action_id, owner) == pending
            assert requested == [action.action_id]
            assert service.get_action_status(action.action_id, owner)["cancel_requested"] is True
        finally:
            release.set()
            service.close()
        restored = service._load_persisted_job(action.action_id)

    assert restored is not None
    assert restored.to_dict()["cancel_requested"] is True
    assert restored.to_dict()["final_state"] == "CANCELLED"


@pytest.mark.parametrize(
    "change",
    ["cancel", "revoke", "expire_session", "expire_start_window", "revoke_io", "expire_lease"],
)
def test_owner_cancel_during_real_preflight_never_dispatches(
    tmp_path: Path, monkeypatch, change
) -> None:
    entered = threading.Event()
    release = threading.Event()
    dispatches = []
    action = _real_action(action_id="action-cancel-preflight", approval_id="permit-preflight")
    owner = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    outsider = PeerCredentials(pid=102, uid=owner.uid + 1, gid=owner.gid)
    runtime = _runtime()

    def execute(envelope: ActionEnvelope) -> ActionExecutionResult:
        dispatches.append(envelope.action_id)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.DRIVER_CONFIRMED,
            dispatch_result={"accepted": True},
        )

    class HeldPreflight:
        def check(self, envelope: ActionEnvelope) -> dict:
            assert envelope.action_id == action.action_id
            entered.set()
            assert release.wait(3)
            return {}

    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.REAL, execute)
    runtime.action_gateway.require_preflight_evidence(action.capability_id, HeldPreflight())
    with DaemonLedger(tmp_path / "ledger.sqlite3", key_path=tmp_path / "ledger.key") as ledger:
        permits = PermitAuthority(ledger=ledger)
        permits.register(
            ExecutionPermit(
                permit_id="permit-preflight",
                principal_id="operator-1",
                peer_uid=owner.uid,
                body_id=action.body_id,
                body_snapshot_hash=action.body_snapshot_hash,
                capabilities=(action.capability_id,),
                action_intent_hash=action_intent_hash(action),
                expires_at=datetime.now(UTC) + timedelta(minutes=1),
            )
        )
        service = DaemonControlPlane(runtime=runtime, permits=permits, ledger=ledger)
        service.start()
        try:
            service.arm_runtime("test preflight", owner)
            service._watchdog.stop()
            service.request_action(action, owner)
            assert entered.wait(2)
            with pytest.raises(ControlPlaneError) as denied:
                service.cancel_action(action.action_id, outsider)
            assert denied.value.code == "ACTION_OWNERSHIP_MISMATCH"
            if change == "cancel":
                pending = service.cancel_action(action.action_id, owner)
                assert pending.get("cancel_requested") is True
                assert pending["physical_stop_observed"] is False
                assert service.cancel_action(action.action_id, owner) == pending
            elif change == "expire_session":
                session = service.sessions.get_session(action.session_id, owner)
                session.expires_monotonic = time.monotonic() - 1
            elif change == "expire_start_window":

                class Later(datetime):
                    @classmethod
                    def now(cls, tz=None):
                        return datetime.now(tz) + timedelta(minutes=2)

                monkeypatch.setattr("rosclaw.daemon.permits.datetime", Later)
                assert permits.authorize(action, owner).code == "PERMIT_EXPIRED"
            elif change == "expire_lease":
                service._jobs[action.action_id].lease_expires_monotonic = time.monotonic() - 1
            elif change == "revoke_io":

                def fail_revoke(event, **kwargs):
                    if event == "PERMIT_REVOKED":
                        raise OSError("test unavailable ledger")
                    return append(event, **kwargs)

                append = ledger.append
                monkeypatch.setattr(ledger, "append", fail_revoke)
                with pytest.raises(OSError):
                    permits.revoke_all(reason="test")
            else:
                assert permits.revoke_all(reason="test") == 1
            release.set()
            receipt = service._jobs[action.action_id].future.result(timeout=3)
            if change == "expire_start_window":
                assert dispatches == [action.action_id]
                assert receipt["final_state"] == "COMPLETED"
            else:
                assert dispatches == []
                state, code = {
                    "cancel": ("CANCELLED", "ACTION_CANCELLED_BEFORE_DISPATCH"),
                    "expire_session": ("ORPHANED", "AGENT_SESSION_LOST"),
                    "expire_lease": ("TIMED_OUT", "ACTION_LEASE_EXPIRED"),
                    "revoke": ("BLOCKED", "PERMIT_REVOKED"),
                    "revoke_io": ("BLOCKED", "PERMIT_REVOKED"),
                }[change]
                assert receipt["final_state"] == state
                assert receipt["errors"][0]["code"] == code
                assert receipt["dispatch_result"] == {}
            if change != "expire_session":
                assert service.request_action(action, owner)["receipt"] == receipt
            assert service._load_persisted_job(action.action_id).receipt == receipt
            assert service.get_runtime_status(owner)["emergency_stop_latched"] is False
        finally:
            release.set()
            service.close()


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("revocation", "PERMIT_REVOKED"),
        ("epoch", "PERMIT_REVOKED"),
        ("session", "AGENT_SESSION_LOST"),
        ("lease", "ACTION_LEASE_EXPIRED"),
        ("disarm", "EMERGENCY_STOP_LATCHED"),
        ("stop", "EMERGENCY_STOP_LATCHED"),
        ("signal", "DAEMON_STOPPING"),
    ],
)
def test_late_success_between_ticks_cannot_override_interruption(tmp_path, change, expected):
    """The executor can return after withdrawal and before the next watchdog tick."""
    owner = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    action = _real_action(action_id="late-success", approval_id="permit-inflight")
    runtime = _runtime()
    dispatched = []
    ticks = []
    stopped = []
    entered = threading.Event()
    release = threading.Event()

    def execute(envelope):
        dispatched.append(envelope.action_id)
        entered.set()
        assert release.wait(5)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            dispatch_result={"accepted": True},
            artifact_directory=str(tmp_path / "worker"),
        )

    class Driver:
        def report_action_supervision(self, action_id, checked_at):
            ticks.append(action_id)

        def emergency_stop(self):
            stopped.append(True)
            return {"acknowledged": True, "physical_stop_observed": False}

    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.REAL, execute)
    runtime.register_driver(action.capability_id, Driver())
    with DaemonLedger(tmp_path / "ledger", key_path=tmp_path / "key") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.permits.register(
            ExecutionPermit(
                permit_id=action.authorization.approval_id,
                principal_id="operator-1",
                peer_uid=owner.uid,
                body_id=action.body_id,
                body_snapshot_hash=action.body_snapshot_hash,
                capabilities=(action.capability_id,),
                action_intent_hash=action_intent_hash(action),
                expires_at=datetime.now(UTC) + timedelta(minutes=1),
            )
        )
        service.start()
        try:
            service._watchdog.stop()
            service.arm_runtime("synthetic late success", owner)
            service.request_action(action, owner)
            assert entered.wait(2)
            service._report_worker_supervision()
            assert ticks == [action.action_id]
            if change == "revocation":
                service.permits.revoke_all(reason="fixture revocation")
            elif change == "epoch":
                service._on_worker_generation_change("fixture", "old", "new")
            elif change == "session":
                session = service.sessions.get_session(action.session_id, owner)
                session.expires_monotonic = time.monotonic() - 1
            elif change == "lease":
                service._jobs[action.action_id].lease_expires_monotonic = time.monotonic() - 1
            elif change == "disarm":
                service.disarm_runtime("test disarm", owner)
            elif change == "signal":
                RosclawDaemon(
                    service=service, socket_path=tmp_path / "unused"
                ).mark_shutdown_signal()
            else:
                service.emergency_stop("test stop", source="test", timeout_sec=1, peer=owner)
            service._report_worker_supervision()
            assert ticks == [action.action_id]
            release.set()
            service._jobs[action.action_id].future.result(timeout=2)
            status = service.get_action_status(action.action_id, owner)
            assert status["final_state"] in {"FAILED", "ORPHANED", "TIMED_OUT"}
            assert status["receipt"]["errors"][-1]["code"] == expected
            assert status["receipt"]["usable_for_real_execution"] is False
            assert status["receipt"]["dispatch_result"]["accepted"] is True
            assert status["receipt"]["safety_stop"].get("physical_stop_observed") is not True
            assert service._load_persisted_job(action.action_id).receipt == status["receipt"]
            _assert_one_final_receipt(service, action, status["receipt"])
            assert (
                json.loads((tmp_path / "worker" / "receipt.json").read_text()) == status["receipt"]
            )
            assert dispatched == [action.action_id]
            assert stopped == [True]
        finally:
            release.set()
            service.close()


def test_real_action_history_fails_closed_instead_of_reusing_action_ids(
    tmp_path: Path,
) -> None:
    service = DaemonControlPlane(
        runtime=_runtime(),
        max_workers=1,
        max_queued_actions=1,
        max_retained_actions=1,
    )
    daemon = RosclawDaemon(
        service=service,
        socket_path=tmp_path / "run" / "rosclawd.sock",
    )
    daemon.start()
    client = DaemonClient(socket_path=daemon.socket_path)
    try:
        first = _real_action(action_id="action-real-retained")
        status = client.wait_for_action(
            client.request_action(first)["action_id"],
            timeout_sec=2.0,
        )
        assert status["final_state"] == "BLOCKED"

        with pytest.raises(DaemonRequestError) as error:
            client.request_action(_shadow_action(action_id="action-after-real-history"))

        assert error.value.code == "ACTION_HISTORY_FULL"
        assert client.get_action_status(first.action_id)["final_state"] == "BLOCKED"
    finally:
        daemon.stop()


def test_terminal_action_frees_capacity_before_slow_receipt_mirror(tmp_path, monkeypatch):
    runtime = _runtime()
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    first = _shadow_action(action_id="slow-mirror")
    second = _shadow_action(action_id="next-in-line")
    resume, publishing = threading.Event(), threading.Event()
    original = runtime.action_gateway.publish_receipt

    def slow(pending, receipt):
        if receipt.action_id == first.action_id:
            publishing.set()
            assert resume.wait(5)
        original(pending, receipt)

    monkeypatch.setattr(runtime.action_gateway, "publish_receipt", slow)
    with DaemonLedger(tmp_path / "state" / "ledger") as ledger:
        service = DaemonControlPlane(
            runtime=runtime,
            ledger=ledger,
            max_workers=1,
            max_queued_actions=1,
            max_retained_actions=1,
        )
        service.start()
        try:
            service.request_action(first, peer)
            assert publishing.wait(2)
            terminal = service.get_action_status(first.action_id, peer)
            assert terminal["state"] == "FINISHED"
            # Hold the execution worker separately from the blocked mirror.
            service._executor.submit(resume.wait, 5)
            assert service.request_action(second, peer)["state"] == "QUEUED"
            assert service.request_action(first, peer) == terminal
            with pytest.raises(ControlPlaneError) as error:
                service.request_action(_shadow_action(action_id="overflow"), peer)
            assert error.value.code == "ACTION_QUEUE_FULL"
            assert service.cancel_action(second.action_id, peer)["cancelled"]
            third = _shadow_action(action_id="replacement")
            assert service.request_action(third, peer)["state"] == "QUEUED"
            resume.set()
            service._jobs[third.action_id].future.result(timeout=3)
            assert service.get_action_status(third.action_id, peer)["state"] == "FINISHED"
            assert service.request_action(first, peer) == terminal
        finally:
            resume.set()
            service.close()


def test_durable_history_allows_memory_eviction_without_action_id_replay(
    tmp_path: Path,
) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    first = _real_action(action_id="action-durable-real-history")
    with DaemonLedger(database, key_path=key) as ledger:
        service = DaemonControlPlane(
            runtime=_runtime(),
            ledger=ledger,
            max_workers=1,
            max_queued_actions=1,
            max_retained_actions=1,
        )
        service.start()
        service.request_action(first, peer)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            first_status = service.get_action_status(first.action_id, peer)
            if first_status["state"] == "FINISHED":
                break
            time.sleep(0.01)
        else:
            pytest.fail("durable REAL history action did not finish")

        second = _shadow_action(action_id="action-after-durable-real")
        service.request_action(second, peer)
        while time.monotonic() < deadline + 2.0:
            second_status = service.get_action_status(second.action_id, peer)
            if second_status["state"] == "FINISHED":
                break
            time.sleep(0.01)
        else:
            pytest.fail("action after durable REAL history did not finish")

        repeated = service.request_action(first, peer)
        terminal_cancel = service.cancel_action(first.action_id, peer)
        conflicting = _real_action(action_id=first.action_id)
        conflicting.arguments["delta_raw"] = 21
        with pytest.raises(ControlPlaneError) as conflict:
            service.request_action(conflicting, peer)
        service.close()

    assert repeated == first_status
    assert terminal_cancel == {
        "action_id": first.action_id,
        "cancelled": False,
        "state": "FINISHED",
        "message": "Action is already terminal.",
    }
    assert conflict.value.code == "ACTION_ID_CONFLICT"


def test_restart_bounds_memory_while_older_durable_actions_remain_queryable(
    tmp_path: Path,
) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    action_ids = ["z-oldest", "a-next", "m-newest"]
    with DaemonLedger(database, key_path=key) as ledger:
        service = DaemonControlPlane(
            runtime=_runtime(),
            ledger=ledger,
            max_retained_actions=3,
        )
        service.start()
        for action_id in action_ids:
            service.request_action(_shadow_action(action_id=action_id), peer)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                status = service.get_action_status(action_id, peer)
                if status["state"] == "FINISHED":
                    break
                time.sleep(0.01)
            else:
                pytest.fail(f"durable action did not finish: {action_id}")
        service.close()

    with DaemonLedger(database, key_path=key) as ledger:
        restored = DaemonControlPlane(
            runtime=_runtime(),
            ledger=ledger,
            max_queued_actions=1,
            max_retained_actions=1,
        )
        # Do not eagerly cache the full ledger, even for the interval before start().
        assert list(restored._jobs) == action_ids[-1:]
        restored.start()
        runtime_status = restored.get_runtime_status(peer)
        oldest = restored.get_action_status(action_ids[0], peer)
        restored.close()

    assert runtime_status["history"]["retained"] == 1
    assert runtime_status["history"]["evicted"] == 2
    assert oldest["action_id"] == action_ids[0]
    assert oldest["state"] == "FINISHED"


@pytest.mark.parametrize("fault", ["missing", "wrong-mode", "stale-transition"])
def test_restart_validates_evicted_and_acknowledged_actions(tmp_path, fault):
    path = tmp_path / "private" / "ledger"
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    timestamp = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    runtime = _runtime()
    with DaemonLedger(path) as ledger:
        # The second action finishes first. The original submission order controls retention.
        actions = [_shadow_action(action_id=key) for key in ("z-old", "b-new")]
        for action in actions:
            ledger.append(
                "ACTION_SUBMITTED", entity_kind="ACTION", entity_id=action.action_id,
                payload={"action": action.to_dict(), "peer": peer.to_dict(), "submitted_at": timestamp},
            )
        for action in reversed(actions):
            receipt = runtime.action_gateway.reject(action, code="DECLINED", message="test")
            ledger.append(
                "ACTION_TERMINAL", entity_kind="ACTION", entity_id=action.action_id,
                payload={
                    "scheduler_state": "FINISHED", "finished_at": timestamp,
                    "receipt": receipt.to_dict(),
                },
            )
        if fault == "stale-transition":
            ledger.append(
                "ACTION_STARTED", entity_kind="ACTION", entity_id="z-old",
                payload={"started_at": timestamp},
            )
            expected = "invalid start transition"
        else:
            keys = ["z-old" if fault == "wrong-mode" else "missing"]
            requirement = {"action_ids": keys, "real_action_ids": keys}
            ledger.append(
                "RECOVERY_REQUIRED", entity_kind="RECOVERY", entity_id="rosclawd",
                payload={
                    **requirement, "required_at": timestamp,
                    "reason": "interrupted_real_action_outcome_unknown",
                },
            )
            ledger.append(
                "RECOVERY_ACKNOWLEDGED", entity_kind="RECOVERY", entity_id="rosclawd",
                payload={
                    **requirement, "acknowledged_at": timestamp,
                    "reason": "fixture", "peer": peer.to_dict(),
                },
            )
            expected = "persisted recovery requirement is invalid"
        with pytest.raises(LedgerIntegrityError, match=expected):
            DaemonControlPlane(
                runtime=_runtime(), ledger=ledger, max_queued_actions=1, max_retained_actions=1
            )


def test_daemon_constructor_rejects_world_accessible_socket_mode(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="world"):
        RosclawDaemon(
            service=DaemonControlPlane(runtime=_runtime()),
            socket_path=tmp_path / "run" / "rosclawd.sock",
            socket_mode=0o666,
        )


def test_daemon_bounds_concurrent_client_connections(tmp_path: Path) -> None:
    daemon = RosclawDaemon(
        service=DaemonControlPlane(runtime=_runtime()),
        socket_path=tmp_path / "run" / "rosclawd.sock",
        request_timeout_sec=0.5,
        max_clients=1,
    )
    daemon.start()
    blocker = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        blocker.connect(str(daemon.socket_path))
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with daemon._lock:
                if len(daemon._client_threads) == 1:
                    break
            time.sleep(0.01)
        else:
            pytest.fail("blocking client was not accepted")

        with pytest.raises(DaemonUnavailableError):
            DaemonClient(socket_path=daemon.socket_path, timeout_sec=0.2).get_runtime_status()
    finally:
        blocker.close()
        daemon.stop()


@pytest.mark.parametrize("trigger", ["stop", "request_shutdown"])
def test_shutdown_stops_driver_before_waiting_for_idle_client_or_state_lock(tmp_path, trigger):
    runtime = _runtime()
    daemon = RosclawDaemon(
        service=DaemonControlPlane(runtime=runtime),
        socket_path=tmp_path / "run" / "rosclawd.sock",
        request_timeout_sec=3,
    )
    stopped = threading.Event()
    stops = []

    class Driver:
        def emergency_stop(self):
            stops.append(True)
            stopped.set()
            return {"acknowledged": True, "physical_stop_observed": False}

    runtime.register_driver("test", Driver())
    daemon.start()
    blocker = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        blocker.connect(str(daemon.socket_path))
        deadline = time.monotonic() + 1
        while not daemon._client_threads and time.monotonic() < deadline:
            time.sleep(0.005)
        assert daemon._client_threads
        with ThreadPoolExecutor(max_workers=1) as pool:
            with daemon.service._lock:
                future = pool.submit(getattr(daemon, trigger))
                try:
                    assert stopped.wait(0.6)
                finally:
                    blocker.close()
            future.result(timeout=3)
    finally:
        blocker.close()
        daemon.stop()
    assert len(stops) == 1


@pytest.mark.parametrize("trigger", ["signal", "rpc"])
def test_shutdown_signal_immediately_closes_admission_before_foreground_cleanup(tmp_path, trigger):
    daemon = RosclawDaemon(
        service=DaemonControlPlane(runtime=_runtime()),
        socket_path=tmp_path / "run" / "rosclawd.sock",
    )
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    daemon.start()
    try:
        if trigger == "signal":
            daemon.mark_shutdown_signal()
        else:
            client = DaemonClient(socket_path=daemon.socket_path)
            assert client.shutdown()["shutdown_requested"] is True
        status = daemon.service.get_runtime_status(peer)
        assert status["running"] is False
        assert status["supervision_state"] == "STOPPING"
        with pytest.raises(ControlPlaneError) as exc:
            daemon.service.request_action(_shadow_action(action_id="late"), peer)
        assert exc.value.code == "DAEMON_STOPPING"
        with pytest.raises(ControlPlaneError) as exc:
            daemon.service.arm_runtime("test", peer)
        assert exc.value.code in {"DAEMON_STOPPING", "EMERGENCY_STOP_LATCHED"}
    finally:
        daemon.stop()


def test_daemon_cleans_socket_when_service_start_fails(tmp_path: Path) -> None:
    service = DaemonControlPlane(runtime=_runtime())
    service.close()
    socket_path = tmp_path / "run" / "rosclawd.sock"
    daemon = RosclawDaemon(service=service, socket_path=socket_path)

    with pytest.raises(RuntimeError, match="cannot restart"):
        daemon.start()

    assert not socket_path.exists()


@pytest.mark.parametrize("kind", ["file", "symlink"])
def test_daemon_refuses_to_replace_non_socket_paths(tmp_path: Path, kind: str) -> None:
    socket_path = tmp_path / "run" / "rosclawd.sock"
    socket_path.parent.mkdir(parents=True)
    socket_path.parent.chmod(0o700)
    if kind == "file":
        socket_path.write_text("do not delete", encoding="utf-8")
    else:
        target = tmp_path / "target"
        target.write_text("do not delete", encoding="utf-8")
        socket_path.symlink_to(target)

    daemon = RosclawDaemon(
        service=DaemonControlPlane(runtime=_runtime()),
        socket_path=socket_path,
    )

    with pytest.raises(RuntimeError, match="refusing"):
        daemon.start()

    assert socket_path.exists()


@pytest.mark.parametrize("trigger", ["operator", "disarm", "generation"])
def test_stop_reaches_driver_while_daemon_state_lock_and_event_listener_are_blocked(
    daemon_client: tuple[DaemonClient, Runtime, PermitAuthority, RosclawDaemon],
    trigger,
) -> None:
    client, runtime, _, daemon = daemon_client
    stop_delivered = threading.Event()
    release_listener = threading.Event()

    class Driver:
        def emergency_stop(self) -> dict[str, Any]:
            stop_delivered.set()
            return {"acknowledged": True, "physical_stop_observed": False}

    def slow_listener(_event):
        release_listener.wait(2)

    runtime.register_driver("stop-fixture", Driver())
    runtime.event_bus.subscribe("robot.emergency_stop", slow_listener)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with daemon.service._lock:
            if trigger == "generation":
                response = pool.submit(
                    daemon.service._on_worker_generation_change, "adapter", "old", "new"
                )
            elif trigger == "disarm":
                response = pool.submit(client.disarm_runtime, "operator halt")
            else:
                response = pool.submit(client.emergency_stop, "operator halt")
            try:
                assert stop_delivered.wait(0.6)
            finally:
                release_listener.set()
        receipt = response.result(timeout=2)
    assert runtime.emergency_stop_latched
    if trigger == "generation":
        assert receipt is None
        return
    if trigger == "disarm":
        receipt = receipt["stop_receipt"]
    assert receipt["driver_acknowledged"] is True
    assert receipt["physical_stop_observed"] is False


@pytest.mark.parametrize("kind", ["cancel", "schedule", "startup", "expiration"])
def test_undispatched_receipt_only_visible_after_append(tmp_path, monkeypatch, kind):
    runtime = _runtime()
    action = _shadow_action(action_id="pre-dispatch-" + kind)
    owner = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    write, finish, worker_started, release = (threading.Event() for _ in range(4))
    mirrored = threading.Event()
    observed = []
    topic = "rosclaw.runtime.action.receipt"

    def observe(event):
        if event.payload["action_id"] == action.action_id:
            observed.append(event.payload)
            mirrored.set()

    runtime.event_bus.subscribe(topic, observe)
    with DaemonLedger(tmp_path / "state/ledger") as ledger:
        append = ledger.append

        def block(event_type, **kwargs):
            if event_type == "ACTION_TERMINAL" and kwargs["entity_id"] == action.action_id:
                write.set()
                assert finish.wait(5)
            return append(event_type, **kwargs)

        def fail(*args, **kwargs):
            raise OSError("test scheduling failed")

        def occupy():
            worker_started.set()
            release.wait(5)

        if kind == "startup":
            ledger.append(
                "ACTION_SUBMITTED",
                entity_kind="ACTION",
                entity_id=action.action_id,
                payload={
                    "action": action.to_dict(),
                    "peer": owner.to_dict(),
                    "submitted_at": datetime.now(UTC).isoformat(),
                },
            )
        service = DaemonControlPlane(runtime=runtime, ledger=ledger, max_workers=1)
        if kind != "startup":
            service.start()

        monkeypatch.setattr(ledger, "append", block)
        with ThreadPoolExecutor(1) as pool:
            try:
                if kind == "schedule":
                    monkeypatch.setattr(service._executor, "submit", fail)
                    result = pool.submit(service.request_action, action, owner)
                elif kind == "startup":
                    result = pool.submit(service.start)
                else:
                    service._executor.submit(occupy)
                    assert worker_started.wait(2)
                    service.request_action(action, owner)
                    if kind == "cancel":
                        result = pool.submit(service.cancel_action, action.action_id, owner)
                    else:
                        service._jobs[action.action_id].lease_expires_monotonic = 0
                        result = pool.submit(service._watchdog_tick)
                assert write.wait(2)
                assert runtime.action_gateway.get_receipt(action.action_id) is None
                assert not mirrored.is_set()
                assert not runtime.event_bus.get_history(topic)
                finish.set()
                release.set()
                result.result(timeout=2)
                assert mirrored.wait(2)
                status = service.get_action_status(action.action_id, owner)
                receipt = status["receipt"]
                assert receipt["final_state"] in ("CANCELLED", "FAILED", "TIMED_OUT")
                events = ledger.events(
                    entity_kind="ACTION", entity_id=action.action_id, event_type="ACTION_TERMINAL"
                )
                assert [e.payload["receipt"] for e in events] == observed == [receipt]
                _assert_one_final_receipt(service, action, receipt)
            finally:
                finish.set()
                release.set()
                if kind == "startup":
                    result.result(timeout=2)
                service.close()


def test_slow_cancellation_subscriber_cannot_block_stop_or_status(tmp_path):
    runtime = _runtime()
    owner = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    action = _shadow_action(action_id="cancel-listener")
    callback, resume, occupied = (threading.Event() for _ in range(3))

    def occupy():
        occupied.set()
        resume.wait(6)

    def slow(event):
        if event.payload["action_id"] == action.action_id:
            callback.set()
            resume.wait(6)

    runtime.event_bus.subscribe("rosclaw.runtime.action.receipt", slow)
    with DaemonLedger(tmp_path / "state/ledger") as ledger, ThreadPoolExecutor(3) as pool:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger, max_workers=1)
        service.start()
        try:
            service._executor.submit(occupy)
            assert occupied.wait(2)
            service.request_action(action, owner)
            cancel = pool.submit(service.cancel_action, action.action_id, owner)
            assert callback.wait(2)
            status = pool.submit(service.get_action_status, action.action_id, owner)
            stop = pool.submit(
                service.emergency_stop, "test", source="test", peer=owner, timeout_sec=0.2
            )
            assert status.result(timeout=1)["state"] == "CANCELLED"
            assert cancel.result(timeout=1)["cancelled"]
            assert stop.result(timeout=1)["physical_stop_observed"] is False
            assert runtime.emergency_stop_latched
        finally:
            resume.set()
            service.close()


def test_slow_mirror_cannot_consume_the_last_execution_worker(tmp_path, monkeypatch):
    runtime = _runtime()
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    first = _shadow_action(action_id="mirror-hung")
    second = _shadow_action(action_id="independent-work")
    blocked, resume = threading.Event(), threading.Event()
    publish = runtime.action_gateway.publish_receipt

    def slow(pending, receipt):
        if receipt.action_id == first.action_id:
            blocked.set()
            resume.wait(6)
        publish(pending, receipt)

    monkeypatch.setattr(runtime.action_gateway, "publish_receipt", slow)
    with DaemonLedger(tmp_path / "state/ledger") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger, max_workers=1)
        service.start()
        try:
            service.request_action(first, peer)
            assert blocked.wait(2)
            service.request_action(second, peer)
            result = service._jobs[second.action_id].future.result(timeout=1)
            assert service.get_execution_receipt(second.action_id, peer)["receipt"] == result
            assert len(ledger.events(event_type="ACTION_TERMINAL")) == 2
            assert not runtime.event_bus.get_history("rosclaw.runtime.action.receipt")
        finally:
            resume.set()
            service.close()
        events = runtime.event_bus.get_history("rosclaw.runtime.action.receipt")
        assert [e.payload["action_id"] for e in events] == [first.action_id, second.action_id]


def test_failed_cancel_append_fences_already_claimed_worker(tmp_path, monkeypatch):
    runtime = _runtime()
    owner = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    action = _shadow_action(action_id="cancel-after-claim")
    claimed, resume = threading.Event(), threading.Event()
    with DaemonLedger(tmp_path / "state/ledger") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        run, append = service._run_action, ledger.append

        def paused(job):
            claimed.set()
            assert resume.wait(4)
            return run(job)

        def fail_terminal(event_type, **kwargs):
            if event_type == "ACTION_TERMINAL":
                raise LedgerError("write failed")
            return append(event_type, **kwargs)

        monkeypatch.setattr(service, "_run_action", paused)
        monkeypatch.setattr(ledger, "append", fail_terminal)
        service.start()
        try:
            service.request_action(action, owner)
            assert claimed.wait(2)
            job = service._jobs[action.action_id]
            assert job.future.running()
            with pytest.raises(ControlPlaneError) as exc:
                service.cancel_action(action.action_id, owner)
            assert exc.value.code == "LEDGER_UNAVAILABLE"
            resume.set()
            receipt = job.future.result(timeout=2)
            assert not ledger.events(event_type="ACTION_STARTED")
            assert job.started_at is None
            assert receipt["errors"][0]["code"] == "DAEMON_LEDGER_TERMINAL_WRITE_FAILED"
            _assert_one_final_receipt(service, action, receipt)
        finally:
            resume.set()
            service.close()


def test_mirror_backlog_and_copy_errors_preserve_durable_outcomes(tmp_path, monkeypatch):
    runtime = _runtime()
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    actions = [_shadow_action(action_id=f"slow-copy-{n}") for n in range(4)]
    writing, resume = threading.Event(), threading.Event()
    results = []
    gateway = runtime.action_gateway
    write = gateway._write_receipt

    def execute(action):
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            artifact_directory=str(tmp_path / action.action_id),
        )

    def fail_first(receipt, path):
        if receipt.action_id == actions[0].action_id:
            writing.set()
            assert resume.wait(6)
            raise OSError("test copy failure")
        write(receipt, path)

    gateway.register_executor(actions[0].capability_id, actions[0].execution_mode, execute)
    monkeypatch.setattr(gateway, "_write_receipt", fail_first)
    with DaemonLedger(tmp_path / "state/ledger") as ledger:
        service = DaemonControlPlane(
            runtime=runtime,
            ledger=ledger,
            max_workers=1,
            max_queued_actions=1,
            max_retained_actions=1,
        )
        service.start()
        try:
            for action in actions:
                service.request_action(action, peer)
                job = service._jobs[action.action_id]
                results.append(job.future.result(timeout=2))
                assert writing.wait(2)
            assert service.get_runtime_status(peer)["receipt_mirror"] == {
                "queued": 1,
                "running": True,
                "dropped": 2,
                "failed": 0,
            }
            assert list(service._jobs) == [actions[-1].action_id]
            for action, result in zip(actions, results, strict=True):
                assert result["final_state"] == "COMPLETED"
                assert service.get_execution_receipt(action.action_id, peer)["receipt"] == result
        finally:
            resume.set()
            service.close()
        assert service.get_runtime_status(peer)["receipt_mirror"] == {
            "queued": 0,
            "running": False,
            "dropped": 2,
            "failed": 1,
        }
        events = runtime.event_bus.get_history("rosclaw.runtime.action.receipt")
        assert [event.payload for event in events] == results[:2]
        copied = tmp_path / actions[1].action_id / "receipt.json"
        assert json.loads(copied.read_text()) == results[1]
        assert stat.S_IMODE(copied.stat().st_mode) == 0o600


def test_close_during_watchdog_launch_cannot_join_unstarted_thread(monkeypatch):
    service = DaemonControlPlane(runtime=_runtime())
    launching, resume, closing = (threading.Event() for _ in range(3))
    start = threading.Thread.start
    shutdown = service.begin_shutdown

    def delay_watchdog(thread):
        if thread.name == "rosclawd-watchdog":
            launching.set()
            assert resume.wait(5)
        return start(thread)

    def signal_shutdown():
        shutdown()
        closing.set()

    monkeypatch.setattr(threading.Thread, "start", delay_watchdog)
    monkeypatch.setattr(service, "begin_shutdown", signal_shutdown)
    with ThreadPoolExecutor(2) as pool:
        starting = pool.submit(service.start)
        try:
            assert launching.wait(2)
            close = pool.submit(service.close)
            assert closing.wait(2)
            assert not close.done()
        finally:
            resume.set()
            starting.result(timeout=2)
            service._watchdog.stop()
        close.result(timeout=2)
        assert not service._watchdog.status()["running"]
        assert service.workers._stop.is_set()


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("actor_id", None),
        ("session_id", []),
        ("action_id", " padded "),
        ("risk_class", 4),
        ("body_id", 1),
        ("arguments", {10: "converted"}),
        ("authorization", {"approved": "false"}),
        ("arguments", {"target": "\ud800"}),
    ],
)
def test_recheck_detached_envelope_before_session_adoption(tmp_path, field, bad):
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    with DaemonLedger(
        tmp_path / "state" / "test.sqlite3", key_path=tmp_path / "state" / "test.key"
    ) as ledger:
        service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        service.start()
        try:
            changed = _shadow_action(action_id="mutated")
            setattr(changed, field, bad)
            before = service.get_runtime_status(peer)["ledger"]["head_sequence"]
            with pytest.raises(ControlPlaneError) as rejected:
                service.request_action(changed, peer)
            assert rejected.value.code == "INVALID_ACTION"
            assert not service._jobs
            assert service.get_runtime_status(peer)["ledger"]["head_sequence"] == before
        finally:
            service.close()


def test_action_ref_survives_restart_but_rejects_same_id_on_replacement_ledger(tmp_path):
    action = _shadow_action(action_id="same-id")
    client = DaemonClient(socket_path=tmp_path / "r.sock")
    for phase in ("first", "restart", "replacement"):
        path = tmp_path / ("other" if phase == "replacement" else "original")
        with DaemonLedger(path) as ledger:
            service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
            daemon = RosclawDaemon(service=service, socket_path=client.socket_path)
            daemon.start()
            try:
                if phase != "restart":
                    ticket = client.request_action(action)
                    client.wait_for_action(action.action_id, timeout_sec=2)
                if phase == "first":
                    original = ticket["action_ref"]
                    assert original != ticket.get("admission_id")
                for read in (client.get_action_status, client.get_execution_receipt):
                    if phase == "replacement":
                        assert read(action.action_id)["action_ref"] != original
                        with pytest.raises(DaemonRequestError) as error:
                            read(action.action_id, expected_action_ref=original)
                        assert error.value.code == "ACTION_REF_MISMATCH"
                    else:
                        result = read(action.action_id, expected_action_ref=original)
                        assert result["action_ref"] == original
                        assert "action_ref" not in result["receipt"]
                submissions = ledger.events(entity_kind="ACTION", event_type="ACTION_SUBMITTED")
                assert len(submissions) == 1
                payload = submissions[0].payload
                assert payload.pop("action_ref") == ticket["action_ref"]
                legacy = service._decode_persisted_job(submissions)
                assert "action_ref" not in legacy.summary()
                for invalid in (None, 1, "", "wrong"):
                    payload["action_ref"] = invalid
                    with pytest.raises(LedgerIntegrityError):
                        service._decode_persisted_job(submissions)
            finally:
                daemon.stop()


@pytest.mark.parametrize("operation", ["get_action_status", "get_execution_receipt"])
def test_pinned_read_never_downgrades_to_unpinned_lookup(monkeypatch, operation):
    client = DaemonClient()
    read = getattr(client, operation)
    calls = []
    result = {
        "action_id": "a",
        "state": "FINISHED",
        "receipt": {"action_id": "a", "final_state": "COMPLETED"},
    }
    monkeypatch.setattr(client, "call", lambda *args: calls.append(args) or result)
    for invalid in ("", "ref_" + "B" * 32, 12, "ref_" + "a" * 33):
        with pytest.raises(DaemonRequestError) as error:
            read("a", expected_action_ref=invalid)
        assert error.value.code == "INVALID_ACTION_REF"
    assert not calls
    assert read("a") == result
    with pytest.raises(DaemonRequestError) as error:
        read("a", expected_action_ref="ref_" + "a" * 32)
    assert error.value.code == "ACTION_REF_UNAVAILABLE"
    assert len(calls) == 2
    result["action_ref"] = "ref_" + "a" * 32
    if operation == "get_execution_receipt":
        result["receipt_fact_sha256"] = "1" * 64
        with pytest.raises(DaemonRequestError) as error:
            read("a", expected_action_ref=result["action_ref"], expected_fact_sha256="2" * 64)
        assert error.value.code == "RECEIPT_FACT_MISMATCH"


def test_active_discovery_rejects_inconsistent_or_private_responses(daemon_client, monkeypatch):
    client, _, _, daemon = daemon_client
    action = _shadow_action(action_id="lookup")
    client.request_action(action)
    client.wait_for_action(action.action_id, timeout_sec=2)
    snapshot = client.list_active_actions(action.body_id)
    item = dict(
        daemon.service._jobs[action.action_id].summary(),
        state="RUNNING",
        body_snapshot_hash=None,
        stop_requested=False,
        lease_expires_at=action.to_dict()["deadline_at"],
    )
    snapshot["active_actions"] = [item]
    monkeypatch.setattr(client, "call", lambda *args: snapshot)
    assert client.list_active_actions(action.body_id) == snapshot
    for patch in (
        {"body_id": "other"},
        {"active_actions": [item, item]},
        {"active_actions": [item] * 9},
        {"active_actions": ["invalid"]},
        {"truncated": 0},
        {"usable_for_real_execution": True},
        {"daemon_instance_id": ""},
        {"arguments": {}},
        *(
            {"active_actions": [{**item, key: value}]}
            for key, value in (
                ("arguments", {}),
                ("action_id", " "),
                ("state", "FINISHED"),
                ("action_ref", None),
                ("started_at", None),
                ("deadline_at", "bad"),
                ("execution_mode", "UNKNOWN"),
                ("stop_requested", 0),
                ("body_snapshot_hash", {"private": True}),
            )
        ),
    ):
        monkeypatch.setattr(client, "call", lambda *args, patch=patch: {**snapshot, **patch})
        with pytest.raises(DaemonRequestError) as error:
            client.list_active_actions(action.body_id)
        assert error.value.code == "INVALID_RESPONSE"


def test_operator_review_cannot_clear_an_action_added_after_inspection(tmp_path):
    peer = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
    with DaemonLedger(tmp_path / "ledger", key_path=tmp_path / "key") as ledger:
        service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        service.start()
        try:
            # Stage two independent interruptions at the same persistence boundary
            # used by concurrently finishing REAL jobs.
            service._record_recovery(["first"])
            old = service.get_runtime_status(peer)["recovery_review_id"]
            service._record_recovery(["second"])
            with pytest.raises(ControlPlaneError) as changed:
                service.acknowledge_recovery("only saw first", peer, review_id=old)
            assert changed.value.code == "RECOVERY_REVIEW_CHANGED"
            current = service.get_runtime_status(peer)
            assert current["recovery"]["real_action_ids"] == ["first", "second"]
            assert current["recovery_review_id"] != old
            assert all(
                e.event_type == "RECOVERY_REQUIRED" for e in ledger.events(entity_kind="RECOVERY")
            )
        finally:
            service.close()


def test_bound_recovery_client_never_falls_back_to_legacy_rpc(monkeypatch):
    client = DaemonClient()
    attempts = []

    def legacy(method, params):
        attempts.append(method)
        raise DaemonRequestError("METHOD_NOT_ALLOWED", "old daemon")

    monkeypatch.setattr(client, "call", legacy)
    with pytest.raises(DaemonRequestError) as exc:
        client.acknowledge_recovery("review", review_id="incident")
    assert exc.value.code == "DAEMON_UPGRADE_REQUIRED"
    assert attempts == ["runtime.recovery.acknowledge_bound"]
