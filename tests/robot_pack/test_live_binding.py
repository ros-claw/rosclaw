"""Current Body restrictions must reach an already-running daemon."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
import yaml

from rosclaw.body.notes import MaintenanceLog
from rosclaw.body.resolver import BodyResolver
from rosclaw.daemon.ledger import DaemonLedger
from rosclaw.daemon.protocol import PeerCredentials
from rosclaw.daemon.service import ControlPlaneError, DaemonControlPlane
from rosclaw.kernel import ActionEnvelope, ExecutionMode
from rosclaw.robot_pack.runtime_loader import LimoToneExecutor
from tests.robot_pack.test_runtime_loader import _limo_tone_action, _load_signed_limo_fixture


@pytest.fixture
def daemon(tmp_path, monkeypatch):
    runtime, instance = _load_signed_limo_fixture(
        tmp_path, "limo", endpoint=uuid.uuid4().hex + ".invalid", serial=uuid.uuid4().hex
    )
    action = _limo_tone_action(instance)
    peer = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
    dispatched = []

    def refused(self, request):
        dispatched.append(request.action_id)
        raise RuntimeError("test sentinel")

    monkeypatch.setattr(LimoToneExecutor, "__call__", refused)
    with DaemonLedger(tmp_path / "ledger") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        try:
            service.arm_runtime("offline fixture", peer)
            yield service, peer, action, tmp_path / "limo-home", dispatched
        finally:
            service.close()


def permit(service, peer, action):
    service.create_session(
        session_id=action.session_id,
        actor_id=action.actor_id,
        agent_framework=action.agent_framework,
        body_scope=[action.body_id],
        capability_scope=[action.capability_id],
        ttl_ms=60000,
        peer=peer,
    )
    result = service.issue_execution_permit(
        action,
        principal_id="operator",
        target_peer_uid=peer.uid,
        expires_in_sec=30,
        reason="offline fixture",
        peer=peer,
    )
    return ActionEnvelope.from_dict(result["authorized_action"])


def change(home, action, drift):
    resolver = BodyResolver(home, action.body_id)
    if drift == "fault":
        MaintenanceLog(resolver.maintenance_log_path).write_fault_event(
            action.body_id, "speaker", "high", "offline", "x"
        )
    elif drift == "journal":
        with resolver.maintenance_log_path.open("ab") as f:
            f.write(b'{"partial"')
    elif drift == "serial":
        body = resolver.body_yaml_path
        data = yaml.safe_load(body.read_bytes())
        data["body_instance"]["serial_number"] = "OTHER"
        body.write_text(yaml.safe_dump(data))
    elif drift == "instance":
        path = home / f"robots/instances/{action.body_id}.yaml"
        path.unlink()
    elif drift == "lock":
        lock = home / "robots/robot-packs.lock.json"
        record = json.loads(lock.read_bytes())
        next(iter(record["packs"].values()))["trusted"] = False
        lock.write_text(json.dumps(record))
    elif drift == "adapter":
        (home / "mcp/installed.yaml").unlink()
    elif drift == "calibration":
        resolver.calibration_yaml_path.write_bytes(b"invalid: [")
    else:
        raise AssertionError(drift)


def terminal(service, peer, action):
    limit = time.monotonic() + 4
    while time.monotonic() < limit:
        status = service.get_action_status(action.action_id, peer)
        if status["receipt"]:
            return status
        time.sleep(0.01)
    pytest.fail("Missing terminal receipt")


@pytest.mark.parametrize(
    "drift", ["fault", "serial", "journal", "instance", "lock", "adapter", "calibration"]
)
def test_invalidate_loaded_pack_without_mutating_registry_or_discovering_another_device(
    daemon, drift
):
    service, peer, action, home, dispatched = daemon
    assert service.get_capability_inventory("enabled", peer)["capabilities"][action.capability_id][
        "registered_modes"
    ]
    change(home, action, drift)
    inventory = service.get_capability_inventory("all", peer)
    for descriptor in inventory["capabilities"].values():
        assert descriptor["status"] == "disabled"
        assert not descriptor["registered_modes"]
        assert descriptor["readiness"]["reason"] == "ROBOT_PACK_BINDING_CHANGED"
    assert not service.get_capability_inventory("enabled", peer)["capabilities"]
    with pytest.raises(ControlPlaneError) as error:
        service.create_operator_proposal(action, display={}, ttl_sec=20, peer=peer)
    assert error.value.code == "ROBOT_PACK_BINDING_CHANGED"
    with pytest.raises(ControlPlaneError) as error:
        permit(service, peer, action)
    assert error.value.code == "ROBOT_PACK_BINDING_CHANGED"
    assert not dispatched


@pytest.mark.parametrize("mode", [ExecutionMode.REAL, ExecutionMode.SHADOW])
def test_issued_or_queued_action_cannot_outlive_its_binding(daemon, mode, monkeypatch):
    service, peer, action, home, dispatched = daemon
    if mode == ExecutionMode.REAL:
        action = permit(service, peer, action)
    else:
        action = replace(action, execution_mode=mode)
    admit = service._admit_executor_dispatch

    def change_at_dispatch(job):
        change(home, action, "fault")
        return admit(job)

    monkeypatch.setattr(service, "_admit_executor_dispatch", change_at_dispatch)
    service.request_action(action, peer)
    status = terminal(service, peer, action)
    assert not dispatched
    assert status["final_state"] == "BLOCKED", status
    assert status["error_code"] == "ROBOT_PACK_BINDING_CHANGED"
    assert status["receipt"]["dispatch_result"] == {}
    assert status["receipt"]["verification_result"]["executor_dispatch_started"] is False
    assert service.get_runtime_status(peer)["hardware_actions_executed"] == 0
    assert service.request_action(action, peer)["receipt"] == status["receipt"]
    assert not dispatched


@pytest.mark.parametrize("operation", ["cancel", "estop"])
def test_binding_check_does_not_hold_the_scheduler_lock(daemon, operation, monkeypatch):
    service, peer, action, _, dispatched = daemon
    action = permit(service, peer, action)
    entered, release = threading.Event(), threading.Event()
    resolve = BodyResolver.resolve_definition

    def stall(self):
        entered.set()
        assert release.wait(5)
        return resolve(self)

    monkeypatch.setattr(BodyResolver, "resolve_definition", stall)
    with ThreadPoolExecutor(2) as pool:
        try:
            service.request_action(action, peer)
            assert entered.wait(2)
            if operation == "cancel":
                ack = pool.submit(service.cancel_action, action.action_id, peer).result(timeout=1)
                assert ack["cancel_requested"]
            else:
                pool.submit(
                    service.emergency_stop, "test", source="fixture", timeout_sec=0.2, peer=peer
                ).result(timeout=1)
                assert service.get_runtime_status(peer)["emergency_stop_latched"]
            assert not dispatched
        finally:
            release.set()
    status = terminal(service, peer, action)
    assert status["final_state"] != "COMPLETED"
    assert not dispatched


def test_loaded_pack_requires_runtime_checker(tmp_path):
    runtime, _ = _load_signed_limo_fixture(
        tmp_path, "limo", endpoint=uuid.uuid4().hex + ".invalid", serial=uuid.uuid4().hex
    )
    runtime.check_robot_pack_binding = None
    with (
        DaemonLedger(tmp_path / "ledger") as ledger,
        pytest.raises(ValueError, match="binding"),
    ):
        DaemonControlPlane(runtime=runtime, ledger=ledger)
    runtime.stop()


@pytest.mark.parametrize("mode", [ExecutionMode.SHADOW, ExecutionMode.REAL])
def test_older_snapshot_does_not_reach_pack_executor(daemon, mode):
    service, peer, action, _, dispatched = daemon
    stale = replace(action, body_snapshot_hash="0" * 64, execution_mode=mode)
    if mode == ExecutionMode.REAL:
        with pytest.raises(ControlPlaneError) as error:
            permit(service, peer, stale)
        assert error.value.code == "ROBOT_PACK_BODY_SNAPSHOT_MISMATCH"
    else:
        with pytest.raises(ControlPlaneError) as error:
            service.request_action(stale, peer)
        assert error.value.code == "ROBOT_PACK_BODY_SNAPSHOT_MISMATCH"
        assert stale.action_id not in service._jobs
        assert service.get_runtime_status(peer)["hardware_actions_executed"] == 0
    assert not dispatched


@pytest.mark.parametrize("mode", [ExecutionMode.SHADOW, ExecutionMode.REAL])
def test_signed_pack_schema_rechecked_at_dispatch_and_replay_is_read_only(
    daemon, mode, monkeypatch
):
    service, peer, action, _, dispatched = daemon
    action = (
        permit(service, peer, action)
        if mode == ExecutionMode.REAL
        else replace(action, execution_mode=mode)
    )
    admit = service._admit_executor_dispatch

    def change_at_dispatch(job):
        caps = service.runtime.robot_pack_capabilities
        caps[action.capability_id]["input_schema"]["properties"]["volume_percent"]["maximum"] = 10
        return admit(job)

    monkeypatch.setattr(service, "_admit_executor_dispatch", change_at_dispatch)
    service.request_action(action, peer)
    status = terminal(service, peer, action)
    assert not dispatched
    assert (
        status["final_state"] == "BLOCKED"
        and status["error_code"] == "ROBOT_PACK_ARGUMENTS_INVALID"
    )
    assert status["receipt"]["dispatch_result"] == {}
    assert status["receipt"]["verification_result"]["executor_dispatch_started"] is False
    assert service.request_action(action, peer)["receipt"] == status["receipt"]
    assert not dispatched


def test_permit_contract_check_does_not_suspend_scheduler(daemon, monkeypatch):
    import rosclaw.daemon.service as module

    service, peer, action, _, _ = daemon
    original = module.pack_action_blocker

    def check(*args):
        assert not service._lock._is_owned()
        return original(*args)

    monkeypatch.setattr(module, "pack_action_blocker", check)
    permit(service, peer, action)


@pytest.mark.parametrize("change", ["integer_type", "boolean_type"])
def test_exact_retry_type_is_part_of_admission_identity(daemon, change):
    service, peer, action, _, dispatched = daemon
    original = replace(action, execution_mode=ExecutionMode.SHADOW)
    service.request_action(original, peer)
    first = terminal(service, peer, original)
    assert not dispatched
    retry = ActionEnvelope.from_dict(original.to_dict())
    if change == "integer_type":
        retry.arguments["volume_percent"] = float(original.arguments["volume_percent"])
    else:
        retry.arguments["expected_effect"]["playback_required"] = 1
    with pytest.raises(ControlPlaneError) as conflict:
        service.request_action(retry, peer)
    assert conflict.value.code == "ACTION_ID_CONFLICT"
    assert service.request_action(original, peer)["receipt"] == first["receipt"]
    assert not dispatched


def test_permit_rechecks_deadline_after_waiting_for_scheduler(daemon, monkeypatch):
    from datetime import timedelta

    import rosclaw.daemon.service as module

    service, peer, action, _, _ = daemon
    now = module.utc_now
    deadline = action.deadline_at

    def clock():
        if service._lock._is_owned():
            return deadline + timedelta(seconds=1)
        return now()

    monkeypatch.setattr(module, "utc_now", clock)
    with pytest.raises(ControlPlaneError) as error:
        permit(service, peer, action)
    assert error.value.code == "ACTION_DEADLINE_EXPIRED"


def test_session_closed_during_contract_validation_never_earns_a_permit(daemon, monkeypatch):
    service, peer, action, _, _ = daemon
    check = service._check_pack_action

    def close(*args, **kwargs):
        check(*args, **kwargs)
        service.close_session(action.session_id, peer)

    monkeypatch.setattr(service, "_check_pack_action", close)
    with pytest.raises(ControlPlaneError) as error:
        permit(service, peer, action)
    assert error.value.code == "SESSION_NOT_ACTIVE"
