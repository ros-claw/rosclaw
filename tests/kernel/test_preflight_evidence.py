"""A trusted preflight claim is a separate, action-specific dispatch condition."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import TypeAdapter

from rosclaw.contracts.verification import (
    SignedVerificationEvidence,
    VerificationClaim,
    VerificationRequirement,
)
from rosclaw.daemon.permits import action_intent_hash
from rosclaw.kernel import (
    ActionEnvelope,
    ActionExecutionResult,
    ActionState,
    AuthorizationContext,
    EvidenceLevel,
    ExecutionMode,
)
from rosclaw.kernel.action_gateway import ActionGateway
from rosclaw.kernel.preflight_evidence import (
    PreflightEvidenceGuard,
    verification_subject_digest,
)

PACK = "sha256:" + "1" * 64
CALIBRATION = "2" * 64
BODY = "3" * 64
WORLD = "4" * 64
NOW = datetime(2026, 12, 11, 12, tzinfo=UTC)
CAPABILITY = "robot.pick"


def _action() -> ActionEnvelope:
    return ActionEnvelope(
        action_id="exact-pick",
        actor_id="test",
        agent_framework="pytest",
        session_id="test-session",
        body_id="robot-a",
        body_snapshot_hash=BODY,
        capability_id=CAPABILITY,
        execution_mode=ExecutionMode.REAL,
        arguments={"position": [0.2, 0.0, 0.1]},
        authorization=AuthorizationContext(
            principal_id="operator", approved=True, approval_id="permit", scopes=[CAPABILITY]
        ),
        deadline_at=datetime.now(UTC) + timedelta(seconds=10),
    )


def _requirement(key, property_id="grasp.contacts"):
    return VerificationRequirement(
        property_id=property_id,
        evidence_kind="PHYSICS_ROLLOUT",
        backend_id="mujoco",
        backend_version="3.13.1",
        toolchain_digest="5" * 64,
        assumption_digest="6" * 64,
        world_digest=WORLD,
        verifier_public_key=key.public_key().public_bytes_raw().hex(),
        max_age_seconds=30,
    )


def _signed(action, requirement, key, **changes):
    profile = requirement.model_dump(exclude={"verifier_public_key", "max_age_seconds"})
    fields = {
        **profile,
        "schema_version": "rosclaw.preflight-verification.v1",
        "subject_digest": verification_subject_digest(
            action, pack_manifest_digest=PACK, calibration_digest=CALIBRATION
        ),
        "request_digest": "7" * 64,
        "result_digest": "8" * 64,
        "issued_at": int(NOW.timestamp()) - 5,
        "expires_at": int(NOW.timestamp()) + 10,
        "verdict": "PASS",
        **changes,
    }
    claim = VerificationClaim.model_validate(fields)
    return SignedVerificationEvidence(claim=claim, signature=key.sign(claim.signing_bytes()).hex())


def _gateway(monkeypatch, *requirements, calibration=CALIBRATION):
    monkeypatch.setattr("rosclaw.kernel.preflight_evidence.utc_now", lambda: NOW)
    gateway = ActionGateway()
    calls = []

    def dispatch(action):
        calls.append(action.action_id)
        return ActionExecutionResult(
            ActionState.COMPLETED,
            EvidenceLevel.TASK_VERIFIED,
            dispatch_result={"accepted": True},
        )

    gateway.register_executor(CAPABILITY, ExecutionMode.REAL, dispatch)
    gateway.register_executor(CAPABILITY, ExecutionMode.SHADOW, dispatch)
    gateway.register_executor("robot.observe", ExecutionMode.REAL, dispatch)
    gateway.require_preflight_evidence(
        CAPABILITY,
        PreflightEvidenceGuard(
            tuple(requirements),
            body_id="robot-a",
            body_snapshot_hash=BODY,
            pack_manifest_digest=PACK,
            calibration_digest=calibration,
        ),
    )
    return gateway, calls


@pytest.mark.parametrize(
    ("changes", "key_mismatch", "code"),
    [
        ({"evidence_kind": "NUMERIC_CHECK"}, False, "PREFLIGHT_EVIDENCE_MISMATCH"),
        ({"evidence_kind": "STATIC_CHECK"}, False, "PREFLIGHT_EVIDENCE_MISMATCH"),
        ({"evidence_kind": "FORMAL_PROOF"}, False, "PREFLIGHT_EVIDENCE_MISMATCH"),
        ({"evidence_kind": "REPLAY_ANALYSIS"}, False, "PREFLIGHT_EVIDENCE_MISMATCH"),
        ({"world_digest": "a" * 64}, False, "PREFLIGHT_EVIDENCE_MISMATCH"),
        ({"assumption_digest": "a" * 64}, False, "PREFLIGHT_EVIDENCE_MISMATCH"),
        ({"backend_version": "4.0"}, False, "PREFLIGHT_EVIDENCE_MISMATCH"),
        ({"toolchain_digest": "a" * 64}, False, "PREFLIGHT_EVIDENCE_MISMATCH"),
        ({"verdict": "UNKNOWN"}, False, "PREFLIGHT_EVIDENCE_NOT_PASS"),
        ({}, True, "PREFLIGHT_EVIDENCE_UNTRUSTED"),
        ({"expires_at": int(NOW.timestamp())}, False, "PREFLIGHT_EVIDENCE_STALE"),
        ({"issued_at": int(NOW.timestamp()) - 31}, False, "PREFLIGHT_EVIDENCE_STALE"),
        ({"issued_at": int(NOW.timestamp()) + 1}, False, "PREFLIGHT_EVIDENCE_STALE"),
        ({"expires_at": int(NOW.timestamp()) + 31}, False, "PREFLIGHT_EVIDENCE_STALE"),
    ],
)
def test_signed_mismatch_never_dispatches(monkeypatch, changes, key_mismatch, code):
    key = Ed25519PrivateKey.generate()
    requirement = _requirement(key)
    action = _action()
    signer = Ed25519PrivateKey.generate() if key_mismatch else key
    action.verification_evidence = [_signed(action, requirement, signer, **changes)]
    gateway, calls = _gateway(monkeypatch, requirement)

    receipt = gateway.submit(action)

    assert receipt.final_state is ActionState.BLOCKED
    assert receipt.evidence_level is EvidenceLevel.REQUESTED
    assert receipt.errors[0]["code"] == code
    assert calls == []


@pytest.mark.parametrize("change", ["body", "calibration", "arguments", "action_id", "signature"])
def test_evidence_cannot_be_reused_or_tampered(monkeypatch, change):
    key = Ed25519PrivateKey.generate()
    requirement = _requirement(key)
    action = _action()
    proof = _signed(action, requirement, key)
    if change == "signature":
        proof = proof.model_copy(update={"signature": "0" * 128})
    elif change == "arguments":
        action.arguments["position"][0] = 0.3
    elif change == "action_id":
        action.action_id = "another-pick"
    elif change == "body":
        action.body_snapshot_hash = "a" * 64
    action.verification_evidence = [proof]
    gateway, calls = _gateway(
        monkeypatch, requirement, calibration="b" * 64 if change == "calibration" else CALIBRATION
    )

    receipt = gateway.submit(action)

    assert receipt.final_state is ActionState.BLOCKED
    assert receipt.errors[0]["code"] in {
        "PREFLIGHT_EVIDENCE_SUBJECT_MISMATCH",
        "PREFLIGHT_EVIDENCE_UNTRUSTED",
    }
    assert calls == []


def test_all_claims_required_in_addition_to_operator_permit(monkeypatch):
    key = Ed25519PrivateKey.generate()
    first = _requirement(key)
    second = _requirement(key, "grasp.clearance")
    action = _action()
    one = _signed(action, first, key)
    two = _signed(action, second, key)

    for proofs in ([], [one], [one, one]):
        gateway, calls = _gateway(monkeypatch, first, second)
        receipt = gateway.submit(replace(action, verification_evidence=proofs))
        assert receipt.final_state is ActionState.BLOCKED
        assert receipt.errors[0]["code"] == "PREFLIGHT_EVIDENCE_REQUIRED"
        assert calls == []

    gateway, calls = _gateway(monkeypatch, first, second)
    unapproved = replace(
        action, verification_evidence=[one, two], authorization=AuthorizationContext()
    )
    assert gateway.submit(unapproved).errors[0]["code"] == "AUTHORIZATION_REQUIRED"
    assert calls == []

    gateway, calls = _gateway(monkeypatch, first, second)
    receipt = gateway.submit(replace(action, verification_evidence=[two, one]))
    assert receipt.final_state is ActionState.COMPLETED
    assert receipt.policy_decision["preflight_evidence"] == {
        "grasp.contacts": one.claim.result_digest,
        "grasp.clearance": two.claim.result_digest,
    }
    assert calls == [action.action_id]


def test_unconfigured_read_only_and_shadow_dispatch_without_verifier(monkeypatch):
    requirement = _requirement(Ed25519PrivateKey.generate())
    gateway, calls = _gateway(monkeypatch, requirement)
    action = _action()
    read_only = replace(
        action,
        capability_id="robot.observe",
        authorization=replace(action.authorization, scopes=["robot.observe"]),
    )
    shadow = replace(action, action_id="shadow-preview", execution_mode=ExecutionMode.SHADOW)

    assert gateway.submit(read_only).final_state is ActionState.COMPLETED
    assert gateway.submit(shadow).final_state is ActionState.COMPLETED
    assert calls == [action.action_id, shadow.action_id]


def test_claims_round_trip_and_are_bound_by_exact_permit():
    key = Ed25519PrivateKey.generate()
    action = _action()
    old_hash = action_intent_hash(action)
    assert "verification_evidence" not in action.to_dict()
    proof = _signed(action, _requirement(key), key)
    action.verification_evidence = [proof]
    payload = action.to_dict()
    assert ActionEnvelope.from_dict(payload).to_dict() == payload
    assert "verification_evidence" in TypeAdapter(ActionEnvelope).json_schema()["properties"]
    assert action_intent_hash(action) != old_hash
    action.verification_evidence = [proof.model_copy(update={"signature": "0" * 128})]
    assert action_intent_hash(action) != action_intent_hash(ActionEnvelope.from_dict(payload))
    with pytest.raises((TypeError, ValueError)):
        ActionEnvelope.from_dict({**payload, "verification_evidence": {"verdict": "PASS"}})
    with pytest.raises((TypeError, ValueError)):
        ActionEnvelope.from_dict({**payload, "verification_evidence": [True]})
    malformed = proof.model_dump()
    malformed["claim"]["issued_at"] = True
    with pytest.raises((TypeError, ValueError)):
        ActionEnvelope.from_dict({**payload, "verification_evidence": [malformed]})


def test_expired_after_tracing_cannot_start_a_standalone_executor(monkeypatch):
    key = Ed25519PrivateKey.generate()
    requirement = _requirement(key)
    action = _action()
    action.verification_evidence = [_signed(action, requirement, key)]
    gateway, calls = _gateway(monkeypatch, requirement)
    now = NOW
    monkeypatch.setattr("rosclaw.kernel.preflight_evidence.utc_now", lambda: now)
    summary = gateway._action_command_summary

    def delayed(envelope):
        nonlocal now
        now = NOW + timedelta(seconds=10)
        return summary(envelope)

    monkeypatch.setattr(gateway, "_action_command_summary", delayed)
    receipt = gateway.submit(action)
    assert not calls
    assert receipt.final_state is ActionState.BLOCKED
    assert receipt.errors[0]["code"] == "PREFLIGHT_EVIDENCE_STALE"
    assert receipt.verification_result["executor_dispatch_started"] is False


def test_request_does_not_change_after_verifier_check(monkeypatch):
    key = Ed25519PrivateKey.generate()
    requirement = _requirement(key)
    action = _action()
    action.verification_evidence = [_signed(action, requirement, key)]
    gateway, _ = _gateway(monkeypatch, requirement)
    summary = gateway._action_command_summary
    observed = []

    def update_caller(envelope):
        action.arguments["position"][0] = 0.9
        return summary(envelope)

    def record(request):
        observed.append(request.arguments["position"][0])
        return ActionExecutionResult(
            ActionState.COMPLETED, EvidenceLevel.TASK_VERIFIED, dispatch_result={"accepted": True}
        )

    monkeypatch.setattr(gateway, "_action_command_summary", update_caller)
    gateway.register_executor(CAPABILITY, ExecutionMode.REAL, record)
    gateway.submit(action)
    assert observed == [0.2]
    assert action.arguments["position"][0] == 0.9


def test_standalone_admission_cannot_extend_evidence_window(monkeypatch):
    key = Ed25519PrivateKey.generate()
    requirement = _requirement(key)
    action = _action()
    action.verification_evidence = [_signed(action, requirement, key)]
    gateway, calls = _gateway(monkeypatch, requirement)
    tick = 100.0
    monkeypatch.setattr("rosclaw.kernel.preflight_evidence.monotonic", lambda: tick)

    def delay():
        nonlocal tick
        tick += 10.0

    receipt = gateway.submit(action, admit_dispatch=delay)
    assert not calls
    assert receipt.errors[0]["code"] == "PREFLIGHT_EVIDENCE_STALE"


def test_claim_deadline_cannot_grow_on_small_clock_rollback(monkeypatch):
    from rosclaw.kernel.preflight_evidence import PreflightWindow

    action = _action()
    key = Ed25519PrivateKey.generate()
    action.verification_evidence = [_signed(action, _requirement(key), key)]
    now = NOW
    tick = 10.0
    monkeypatch.setattr("rosclaw.kernel.preflight_evidence.utc_now", lambda: now)
    monkeypatch.setattr("rosclaw.kernel.preflight_evidence.monotonic", lambda: tick)
    window = PreflightWindow.capture(action)
    assert window.deadline() == 20.0
    tick = 19.75
    now = NOW - timedelta(seconds=1)
    assert window.deadline() == 20.0 and not window.stale()
    tick = 20.0
    assert window.stale()


def test_standalone_admission_cannot_outlive_execution_deadline(monkeypatch):
    action = _action()
    key = Ed25519PrivateKey.generate()
    requirement = _requirement(key)
    action.verification_evidence = [_signed(action, requirement, key)]
    gateway, calls = _gateway(monkeypatch, requirement)
    now = datetime.now(UTC)

    class Clock:
        @staticmethod
        def now(tz):
            return now

    def delay():
        nonlocal now
        now = action.deadline_at

    monkeypatch.setattr("rosclaw.kernel.action_gateway.datetime", Clock)
    receipt = gateway.submit(action, admit_dispatch=delay)
    assert not calls
    assert receipt.final_state is ActionState.TIMED_OUT
    assert receipt.errors[0]["code"] == "ACTION_DEADLINE_EXPIRED"
