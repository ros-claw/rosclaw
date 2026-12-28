"""Foreground REAL authority tests. All peers and devices are in-process fixtures."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest

from rosclaw.daemon.service import ControlPlaneError
from rosclaw.kernel import AuthorizationContext, EvidenceLevel, ExecutionMode, OrphanPolicy
from tests.daemon.test_operator_history import OTHER, OWNER, _daemon, _wait
from tests.daemon.test_operator_proposals import _action, _executor
from tests.operator_proof import build_proof, make_identity


@pytest.fixture
def station(tmp_path, monkeypatch):
    """The registered executor only records calls. Nothing accesses a device."""
    with _daemon(tmp_path) as control:
        action = _action("test-foreground")
        action.body_snapshot_hash = "a" * 64
        action.authorization = AuthorizationContext()
        action.verification_policy.required_evidence = EvidenceLevel.PHYSICALLY_OBSERVED
        cap = action.capability_id
        descriptor = {
            "supported_modes": ["REAL"],
            "safety_class": "actuation",
            "input_schema": {
                "type": "object",
                "properties": {"finger": {"type": "string"}, "delta_raw": {"type": "integer"}},
                "additionalProperties": False,
            },
            "required_evidence": "PHYSICALLY_OBSERVED",
        }
        runtime = control.runtime
        runtime.robot_pack_status = {
            "instance_id": action.body_id,
            "body_snapshot_hash": action.body_snapshot_hash,
        }
        runtime.robot_pack_capabilities = {cap: descriptor}
        calls = []

        def record(request):
            calls.append(request.action_id)
            return _executor(request)

        runtime.action_gateway.register_executor(cap, ExecutionMode.REAL, record)
        state = {
            "mode": "live",
            "body_state": {"source": "test"},
            "age_ms": 10,
            "readiness": {"capabilities": {cap: {"status": "ready"}}},
        }

        def sense(peer):
            if state["mode"] == "missing":
                raise ControlPlaneError("SENSE_NOT_CONFIGURED", "test")
            return state

        monkeypatch.setattr(control, "get_robot_state", sense)
        generation = control.arm_runtime("test only", OWNER)["daemon_instance_id"]
        watchdog = {"running": True, "failures": 0, "healthy": True}
        monkeypatch.setattr(control._watchdog, "status", lambda: dict(watchdog))

        def request(peer=OTHER):
            return control.create_operator_proposal(
                action,
                display={"title": cap},
                ttl_sec=60,
                peer=peer,
                expected_daemon_instance_id=generation,
                session_creation_id="test-creation",
            )["proposal"]["request_id"]

        def prepare_decision(rid):
            peer = replace(OTHER, uid=OTHER.uid + 1)
            identity = make_identity(tmp_path / "operator", uid=peer.uid)
            control.register_operator_enrollment(
                identity.enrollment_id,
                public_key_pem=identity.public_key_pem,
                operator_uid=identity.uid,
                peer=OWNER,
            )
            challenge = control.get_operator_challenge(rid, peer)["challenge"]
            return partial(
                control.decide_operator_proposal,
                rid,
                decision="ACCEPT",
                principal_id=f"user:local:{peer.uid}",
                channel="tty",
                reason="fixture",
                peer=peer,
                proof=build_proof(identity, challenge, "ACCEPT", method="tty-yn"),
            )

        yield SimpleNamespace(
            control=control,
            action=action,
            watchdog=watchdog,
            descriptor=descriptor,
            state=state,
            calls=calls,
            request=request,
            prepare_decision=prepare_decision,
            decide=lambda rid: prepare_decision(rid)(),
        )


@pytest.mark.parametrize(
    ("defect", "code"),
    [
        ("same_uid", "GUARDED_BOUNDARY_UNAVAILABLE"),
        ("no_pack", "BODY_SNAPSHOT_REQUIRED"),
        ("watchdog", "GUARDED_BOUNDARY_UNAVAILABLE"),
        ("past_failure", "GUARDED_BOUNDARY_UNAVAILABLE"),
        ("no_physical_proof", "ROBOT_PACK_EVIDENCE_MISMATCH"),
        ("handoff", "INVALID_ARGUMENT"),
        ("degraded", "CAPABILITY_NOT_READY"),
        ("stale", "CAPABILITY_NOT_READY"),
        ("replay", "CAPABILITY_NOT_READY"),
        ("missing", "CAPABILITY_NOT_READY"),
        ("unknown", "CAPABILITY_NOT_READY"),
        ("bad_address", "CAPABILITY_NOT_READY"),
    ],
)
def test_guard_before_durable_proposal(station, defect, code):
    s = station
    if defect == "no_pack":
        s.control.runtime.robot_pack_status = {}
    if defect == "watchdog":
        s.watchdog["healthy"] = False
    if defect == "past_failure":
        s.watchdog["failures"] = 1
    if defect == "no_physical_proof":
        s.action.verification_policy.required_evidence = EvidenceLevel.DRIVER_CONFIRMED
        s.descriptor["required_evidence"] = "DRIVER_CONFIRMED"
    if defect == "handoff":
        s.action.orphan_policy = OrphanPolicy.OPERATOR_HANDOFF_REQUIRED
    if defect in {"missing", "replay", "stale"}:
        s.state["mode"] = defect
    if defect in {"degraded", "unknown"}:
        s.state["readiness"]["capabilities"][s.action.capability_id]["status"] = defect
    if defect == "bad_address":
        s.state["mode"] = "missing"
        s.descriptor["safety_class"] = "read_only"
        s.control.runtime.robot_pack_status["observation"] = {
            "status": "endpoint_unconfigured_or_mismatched"
        }
    with pytest.raises(ControlPlaneError) as exc:
        s.request(OWNER if defect == "same_uid" else OTHER)
    assert exc.value.code == code
    assert s.control.sessions.status()["total"] == 0
    assert not s.control.operator_proposals.all() and not s.calls


@pytest.mark.parametrize("mode", ["live", "missing"])
def test_first_read_only_sample_can_be_proposed(station, mode):
    station.descriptor["safety_class"] = "read_only"
    station.state["mode"] = mode
    station.state["readiness"] = {}
    rid = station.request()
    station.state["mode"] = "stale"
    # ACK reconciliation never makes an old proposal into a new permission.
    assert station.request() == rid
    assert len(station.control.operator_proposals.all()) == 1
    assert not station.calls


@pytest.mark.parametrize("phase", ["approval", "dispatch"])
@pytest.mark.parametrize("change", ["stale", "watchdog"])
def test_recheck_after_delay(station, monkeypatch, phase, change):
    s = station
    rid = s.request()

    def expire():
        if change == "stale":
            s.state["mode"] = "stale"
        else:
            s.watchdog["healthy"] = False

    code = "CAPABILITY_NOT_READY" if change == "stale" else "GUARDED_BOUNDARY_UNAVAILABLE"
    if phase == "approval":
        expire()
        with pytest.raises(ControlPlaneError) as exc:
            s.decide(rid)
        assert exc.value.code == code
        assert s.control.get_runtime_status(OWNER)["permits"]["registered"] == 0
    else:
        admit = s.control._admit_executor_dispatch

        def late(job):
            expire()
            return admit(job)

        monkeypatch.setattr(s.control, "_admit_executor_dispatch", late)
        s.decide(rid)
        status = _wait(s.control, s.action)
        assert status["final_state"] == "BLOCKED"
        assert status["error_code"] == code
        assert not s.control._jobs[s.action.action_id].executor_dispatch_started
    assert not s.calls


@pytest.mark.parametrize("change", ["none", "stale", "watchdog", "no_send", "skipped", "bad_goal"])
def test_last_check_after_publication_record(station, monkeypatch, change):
    """The observed state can change while the durable publication event is written."""
    s = station
    service = s.control
    action = s.action
    cap = action.capability_id
    service._publication_capabilities.add(cap)
    generation = service.get_runtime_status(OWNER)["daemon_instance_id"]
    sent = []
    granted = []

    def publish(request):
        if change != "skipped":
            granted.append(
                service._admit_publication(
                    cap,
                    request.action_id,
                    "fixture-goal",
                    generation,
                    lambda expires: change != "no_send" and sent.append(expires) is None,
                )
            )
        # Even a plausible worker receipt cannot replace the actual grant.
        result = _executor(request)
        result.evidence_level = EvidenceLevel.PHYSICALLY_OBSERVED
        result.observations = [{"kind": "fixture"}]
        result.dispatch_result["ros_goal_id"] = (
            "different" if change == "bad_goal" else "fixture-goal"
        )
        return result

    service.runtime.action_gateway.register_executor(cap, ExecutionMode.REAL, publish)
    append = service.ledger.append

    def write(event, *args, **kwargs):
        result = append(event, *args, **kwargs)
        if event == "ACTION_PUBLISH_ADMISSION":
            if change == "stale":
                s.state["mode"] = "stale"
            if change == "watchdog":
                s.watchdog["healthy"] = False
        return result

    monkeypatch.setattr(service.ledger, "append", write)
    s.decide(s.request())
    status = _wait(service, action)
    granted_expected = change in ("none", "bad_goal")
    assert granted == ([] if change == "skipped" else [granted_expected])
    assert len(sent) == int(granted_expected)
    if change == "none":
        assert status["final_state"] == "COMPLETED"
    else:
        assert status["final_state"] == "FAILED"
        assert service.get_runtime_status(OWNER)["supervision_state"] == "ESTOPPED"
    if change in ("stale", "watchdog"):
        assert status["receipt"]["verification_result"]["publication_gate"] == {
            "granted": False,
            "code": "CAPABILITY_NOT_READY" if change == "stale" else "GUARDED_BOUNDARY_UNAVAILABLE",
        }


@pytest.mark.parametrize(
    "phase", ["dispatch", "publication", "clock_rollback", "elapsed", "short_window", "after_send"]
)
def test_verified_claim_is_current_until_publication(station, monkeypatch, phase):
    from datetime import timedelta
    from time import monotonic

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from rosclaw.kernel.preflight_evidence import PreflightEvidenceGuard
    from tests.kernel.test_preflight_evidence import CALIBRATION, NOW, PACK, _requirement, _signed

    service, action = station.control, station.action
    key = Ed25519PrivateKey.generate()
    first = _requirement(key)
    second = _requirement(key, "grasp.clearance")
    gateway = service.runtime.action_gateway
    gateway.require_preflight_evidence(
        action.capability_id,
        PreflightEvidenceGuard(
            (first, second),
            body_id=action.body_id,
            body_snapshot_hash=action.body_snapshot_hash,
            pack_manifest_digest=PACK,
            calibration_digest=CALIBRATION,
        ),
    )
    action.verification_evidence = [
        _signed(action, first, key),
        _signed(action, second, key, expires_at=int(NOW.timestamp()) + 1),
    ]
    now = NOW
    elapsed = 0
    monkeypatch.setattr("rosclaw.kernel.preflight_evidence.utc_now", lambda: now)
    monkeypatch.setattr(
        "rosclaw.kernel.preflight_evidence.monotonic", lambda: monotonic() + elapsed
    )
    admit = service._admit_executor_dispatch

    def at_dispatch(job):
        nonlocal now
        if phase == "dispatch":
            now = NOW + timedelta(seconds=1)
        return admit(job)

    monkeypatch.setattr(service, "_admit_executor_dispatch", at_dispatch)
    append = service.ledger.append

    def write(event, *args, **kwargs):
        nonlocal now, elapsed
        result = append(event, *args, **kwargs)
        if event == "ACTION_PUBLISH_ADMISSION":
            if phase == "publication":
                now = NOW + timedelta(seconds=1)
            elif phase == "elapsed":
                elapsed = 2
            elif phase == "clock_rollback":
                now = NOW - timedelta(seconds=6)
            elif phase == "short_window":
                now = NOW + timedelta(milliseconds=920)
        return result

    monkeypatch.setattr(service.ledger, "append", write)
    cap = action.capability_id
    generation = service.get_runtime_status(OWNER)["daemon_instance_id"]
    service._publication_capabilities.add(cap)
    sent = []
    grants = []

    def publish(request):
        nonlocal now
        station.calls.append(request.action_id)
        grants.append(
            service._admit_publication(
                cap,
                request.action_id,
                "fixture-goal",
                generation,
                lambda expires: sent.append(expires - monotonic()) is None,
            )
        )
        if phase == "after_send":
            now = NOW + timedelta(seconds=20)
        result = _executor(request)
        result.evidence_level = EvidenceLevel.PHYSICALLY_OBSERVED
        result.observations = [{"kind": "fixture"}]
        result.dispatch_result["ros_goal_id"] = "fixture-goal"
        return result

    gateway.register_executor(cap, ExecutionMode.REAL, publish)
    station.decide(station.request())
    status = _wait(service, action)
    job = service._jobs[action.action_id]
    if phase == "dispatch":
        assert status["error_code"] == "PREFLIGHT_EVIDENCE_STALE", status
        assert not job.executor_dispatch_started and not station.calls and not sent
        assert status["receipt"]["verification_result"]["executor_dispatch_started"] is False
    elif phase in {"publication", "clock_rollback", "elapsed"}:
        assert grants == [False] and not sent
        assert status["receipt"]["verification_result"]["publication_gate"] == {
            "granted": False,
            "code": "PREFLIGHT_EVIDENCE_STALE",
        }
    else:
        assert grants == [True] and len(sent) == 1
        assert status["final_state"] == "COMPLETED"
        if phase == "short_window":
            assert 0 < sent[0] <= 0.08


@pytest.mark.parametrize("callback", ["refuse", "timeout", "raise"])
def test_cancel_blocks_first_publication_even_during_a_slow_executor_callback(station, callback):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from rosclaw.kernel import ActionExecutionResult, ActionState

    service, action = station.control, station.action
    cap = action.capability_id
    generation = service.get_runtime_status(OWNER)["daemon_instance_id"]
    service._publication_capabilities.add(cap)
    started, signalling, release = threading.Event(), threading.Event(), threading.Event()
    checked = threading.Event()
    sent = []
    grants = []

    class Executor:
        def __call__(self, request):
            started.set()
            assert signalling.wait(3)
            grants.append(
                service._admit_publication(
                    cap,
                    request.action_id,
                    "synthetic",
                    generation,
                    lambda expires: sent.append(expires) is None,
                )
            )
            checked.set()
            return ActionExecutionResult(
                final_state=ActionState.CANCELLED,
                evidence_level=EvidenceLevel.REQUESTED,
                dispatch_result={"accepted": False},
            )

        def request_cancel(self, key):
            signalling.set()
            assert release.wait(3)
            if callback == "raise":
                raise OSError("fixture")
            return callback == "timeout"

    service.runtime.action_gateway.register_executor(cap, ExecutionMode.REAL, Executor())
    station.decide(station.request())
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            assert started.wait(1)
            cancel = pool.submit(service.cancel_action, action.action_id, OWNER)
            assert checked.wait(1) and not sent
            assert grants == [False]
            if callback != "timeout":
                release.set()
            result = cancel.result(timeout=2)
            assert result["cancelled"] is False
            job = service._jobs[action.action_id]
            job.future.result(timeout=2)
            status = service.get_action_status(action.action_id, OWNER)
            if callback == "refuse":
                assert result["cancel_requested"] is True
                assert status["final_state"] == "CANCELLED"
            else:
                assert result["code"] == "ACTIVE_ACTION_REQUIRES_EMERGENCY_STOP"
                assert status["final_state"] == "FAILED"
                assert status["error_code"] == "ACTION_CANCEL_UNCONFIRMED"
                assert service.get_runtime_status(OWNER)["supervision_state"] == "ESTOPPED"
                assert not status["receipt"]["safety_stop"]["physical_stop_observed"]
            restored = service._load_persisted_job(action.action_id)
            assert restored.to_dict()["cancel_requested"] == status["cancel_requested"]
            assert restored.to_dict()["receipt"] == status["receipt"]
        finally:
            release.set()
