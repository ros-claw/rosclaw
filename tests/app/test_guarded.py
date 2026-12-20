"""Admission boundaries for foreground Apps. All transports are fixtures."""

from __future__ import annotations

import json

import pytest

from rosclaw.app.runner import AppRunner
from rosclaw.kernel import ExecutionMode
from tests.app.test_session_admission_cleanup import LostCreateAckClient, manifest

pytest_plugins = ("tests.daemon.test_server",)


@pytest.mark.parametrize("mode", list(ExecutionMode))
@pytest.mark.parametrize(
    "claim", [{"principal_id": "secret"}, {"permits": {"camera.capture_rgbd": "secret"}}]
)
def test_caller_cannot_supply_approval(mode, claim):
    client = LostCreateAckClient(AssertionError("no session"))
    result = AppRunner(client).run(
        manifest(),
        body_id="fixture-camera",
        body_snapshot_hash="a" * 64,
        execution_mode=mode,
        **claim,
    )
    assert result.error["code"] == "APP_OPERATOR_CLAIMS_FORBIDDEN"
    assert "secret" not in json.dumps(result.to_dict())
    assert client.created is None and not client.actions and not client.closed


def test_real_cannot_downgrade_to_direct_client():
    client = LostCreateAckClient(AssertionError("no session"))
    result = AppRunner(client).run(
        manifest(),
        body_id="fixture-camera",
        body_snapshot_hash="a" * 64,
        execution_mode=ExecutionMode.REAL,
    )
    assert result.error["code"] == "APP_GUARDED_CLIENT_REQUIRED"
    assert client.created is None and not client.actions and not client.closed


@pytest.mark.parametrize("lost", [False, True])
def test_existing_session_is_never_adopted_or_closed(daemon_client, monkeypatch, lost):
    client, *_ = daemon_client
    create = client.create_session
    calls = []

    def collide(**kw):
        create(**{**kw, "creation_id": "existing-owner"})
        result = create(**kw)
        if lost:
            raise TimeoutError("ack lost")
        return result

    monkeypatch.setattr(client, "create_session", collide)
    monkeypatch.setattr(client, "request_action", calls.append)
    run = AppRunner(client).run(
        manifest(), body_id="fixture-camera", execution_mode=ExecutionMode.SIMULATION
    )
    try:
        assert run.status == "failed"
        assert client.get_session(run.session_id)["session"]["state"] == "ACTIVE"
        assert not calls and not run.action_ids
    finally:
        client.close_session(run.session_id)


def test_close_before_delayed_create_cancels_only_that_attempt(daemon_client, monkeypatch):
    from rosclaw.daemon.client import DaemonRequestError

    client, *_ = daemon_client
    create = client.create_session
    delayed = {}

    def lost(**kw):
        delayed.update(kw)
        raise TimeoutError("create held in queue")

    monkeypatch.setattr(client, "create_session", lost)
    run = AppRunner(client).run(
        manifest(), body_id="fixture-camera", execution_mode=ExecutionMode.SIMULATION
    )
    assert run.status == "failed" and not run.action_ids
    with pytest.raises(DaemonRequestError) as err:
        create(**delayed)
    assert err.value.code == "SESSION_CREATION_REVOKED"
    other = create(**{**delayed, "creation_id": "different-owner"})
    assert other["session_created_by_request"] is True
    client.close_session(run.session_id)


@pytest.fixture
def camera(monkeypatch):
    from types import SimpleNamespace

    from rosclaw.contracts.common import fact_digest
    from rosclaw.daemon.client import DaemonClient
    from rosclaw.kernel import ActionState, EvidenceLevel
    from rosclaw.kernel.contracts import ExecutionReceipt
    from rosclaw.operator.store import proposal_id
    from tests.app.tickets import action_ticket
    from tests.interaction.test_guarded_wait import inventory

    client = DaemonClient(socket_path="/nonexistent-app-fixture.sock")
    body = "fixture-camera"
    sample = SimpleNamespace(
        body_id=body,
        body_snapshot_hash="b" * 64,
        capability_id="camera.capture_rgbd",
        verification_policy=SimpleNamespace(required_evidence=EvidenceLevel.PHYSICALLY_OBSERVED),
    )
    catalog = inventory(
        sample, "generation", kind="read_only", status="unknown", source="unavailable"
    )
    catalog["capabilities"][sample.capability_id]["input_schema"] = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }
    actions = []
    checks = []
    proposals = []
    reports = {}

    def forbidden(*a, **kw):
        pytest.fail("unexpected transport or direct action")

    monkeypatch.setattr(client, "call", forbidden)
    monkeypatch.setattr(client, "get_capability_inventory", lambda: catalog)

    def submit(action, *, expected_daemon_instance_id, on_pending=None):
        assert action.execution_mode is ExecutionMode.REAL
        assert action.body_snapshot_hash == sample.body_snapshot_hash
        assert not action.authorization.approved and not action.authorization.principal_id
        assert action.risk_class.lower() == "high"
        assert expected_daemon_instance_id == "generation"
        actions.append(action)
        rid = proposal_id(action.action_id)
        proposals.append(rid)
        if on_pending:
            on_pending(action.action_id, rid)
        frame = {
            "kind": "rgbd_capture",
            "artifacts": {"color": "file:///test/color.png", "depth": "file:///test/depth.png"},
            "artifact_hashes": {"color": "sha256:" + "a" * 64, "depth": "sha256:" + "e" * 64},
            "metrics": {"width": 640, "height": 480, "aligned": True},
            "captured_at": "2026-01-01T00:00:00Z",
        }
        receipt = ExecutionReceipt(
            action_id=action.action_id,
            trace_id="fixture",
            mode=action.execution_mode,
            body_id=body,
            body_snapshot_hash=sample.body_snapshot_hash,
            capability_id=sample.capability_id,
            final_state=ActionState.COMPLETED,
            dispatch_result={"accepted": True},
            observations=[frame],
            evidence_level=EvidenceLevel.PHYSICALLY_OBSERVED,
            authorization_decision={"approval_id": "private"},
        ).to_dict()
        reports[action.action_id] = {
            **frame,
            "action_id": action.action_id,
            "body_id": body,
            "capability_id": sample.capability_id,
            "verified": True,
            "receipt_sha256": fact_digest(receipt),
            "evidence_level": "PHYSICALLY_OBSERVED",
        }
        return {**action_ticket(action, "FINISHED"), "receipt": receipt, "final_state": "COMPLETED"}

    def verify(a, b):
        assert b == body
        checks.append(a)
        return reports[a]

    monkeypatch.setattr(client, "request_guarded_action", submit)
    monkeypatch.setattr(client, "verify_rgbd", verify)
    return SimpleNamespace(
        client=client,
        catalog=catalog,
        actions=actions,
        checks=checks,
        proposals=proposals,
        reports=reports,
    )


def run_camera(camera, steps=2, **kw):
    app = manifest()
    app.workflow *= steps
    return AppRunner(camera.client).run(
        app, body_id="fixture-camera", execution_mode=ExecutionMode.REAL, **kw
    )


def test_real_step_is_exclusive_verified_and_budgeted(camera):
    from datetime import UTC, datetime

    start = datetime.now(UTC)
    result = run_camera(camera)
    assert result.status == "success"
    assert len({a.session_id for a in camera.actions}) == 2
    assert result.action_ids == camera.checks
    assert result.proposal_ids == camera.proposals
    public = result.to_dict()
    assert public["proposal_ids"] == camera.proposals and "private" not in json.dumps(public)
    for action in camera.actions:
        assert 89 <= (action.deadline_at - start).total_seconds() < 92
        assert action.verification_policy.timeout_sec == 30
        assert action.session_id not in json.dumps(public)
    assert public["trust_level"] == "VERIFIED" and public["usable_for_real_execution"] is False


@pytest.mark.parametrize(
    "fault", ["artifact", "changed", "swapped", "unverified", "missing", "transport"]
)
def test_changed_files_never_advance_workflow(camera, monkeypatch, fault):
    from rosclaw.daemon.client import DaemonRequestError

    verify = camera.client.verify_rgbd

    def damaged(*a):
        result = verify(*a)
        if fault == "artifact":
            return {**result, "artifacts": {"color": "other"}}
        if fault == "changed":
            return {**result, "receipt_sha256": "a" * 64}
        if fault == "swapped":
            return {**result, "action_id": "swap"}
        if fault == "unverified":
            return {**result, "verified": False}
        if fault == "missing":
            return {}
        raise DaemonRequestError("CAMERA_FAILED", "secret")

    monkeypatch.setattr(camera.client, "verify_rgbd", damaged)
    result = run_camera(camera)
    assert result.error["code"] == "APP_CAPTURE_UNVERIFIED"
    assert len(result.action_ids) == len(result.receipts) == len(camera.actions) == 1
    assert result.to_dict()["trust_level"] == "UNVERIFIED"
    assert "secret" not in json.dumps(result.to_dict())


@pytest.mark.parametrize(
    "code",
    [
        "PROPOSAL_CANCELLED",
        "PROPOSAL_EXPIRED",
        "PROPOSAL_DECLINED",
        "OPERATOR_DECISION_UNKNOWN",
        "DAEMON_UPGRADE_REQUIRED",
        "GUARDED_BOUNDARY_UNAVAILABLE",
        "UNEXPECTED",
    ],
)
def test_declines_and_lost_replies_do_not_advance_workflow(camera, monkeypatch, code):
    from rosclaw.daemon.client import DaemonRequestError
    from rosclaw.operator.store import proposal_id

    def rejected(action, **kw):
        camera.actions.append(action)
        raise DaemonRequestError(
            code,
            "sensitive",
            details={"action_id": "swap", "request_id": "swap", "token": "sensitive"},
        )

    monkeypatch.setattr(camera.client, "request_guarded_action", rejected)
    run = run_camera(camera)
    assert len(camera.actions) == 1 and not run.receipts
    assert run.error["code"] == (code if code != "UNEXPECTED" else "OUTCOME_UNKNOWN")
    assert run.action_ids == [camera.actions[0].action_id]
    assert run.proposal_ids == [proposal_id(run.action_ids[0])]
    assert "swap" not in json.dumps(run.to_dict()) and "sensitive" not in json.dumps(run.to_dict())


@pytest.mark.parametrize(
    "case", ["degraded", "unverified", "unsupported", "bad_argument", "dynamic", "private_inputs"]
)
def test_unsupported_manifest_never_sends_first_proposal(camera, case):
    app = manifest()
    item = camera.catalog["capabilities"]["camera.capture_rgbd"]
    inputs = {}
    if case == "degraded":
        item["readiness"]["status"] = "degraded"
    if case == "unverified":
        item["required_evidence"] = "REQUESTED"
    if case == "unsupported":
        item["preflight_verification"] = [{"property_id": "joint.limits"}]
    if case == "bad_argument":
        app.workflow[0].input = {"config": {"permit_id": "placeholder"}}
    if case == "dynamic":
        app.workflow[0].input = {"config": "${input.config}"}
        inputs = {"config": [{"password": "placeholder"}]}
    if case == "private_inputs":
        inputs = {"token": "placeholder"}
    result = AppRunner(camera.client).run(
        app, body_id="fixture-camera", execution_mode=ExecutionMode.REAL, inputs=inputs
    )
    assert not camera.actions and result.status == "failed"
    assert "placeholder" not in json.dumps(result.to_dict())


@pytest.mark.parametrize("flag", ["--permit", "--principal"])
def test_cli_refuses_legacy_credentials_without_publishing_values(
    camera, flag, tmp_path, capsys, monkeypatch
):
    from rosclaw.app.cli import dispatch_app_argv
    from rosclaw.app.store import AppStore

    store = AppStore(tmp_path)
    store.install("limo-tone-preview")
    monkeypatch.setattr("rosclaw.app.cli.DaemonClient", lambda **kw: camera.client)
    code = dispatch_app_argv(
        [
            "app",
            "run",
            "limo-tone-preview",
            "--body",
            "fixture-camera",
            "--json",
            "--home",
            str(tmp_path),
            flag,
            "secret",
        ]
    )
    output = capsys.readouterr()
    assert code != 0 and not camera.actions
    assert json.loads(output.out)["error"]["code"] == "APP_OPERATOR_CLAIMS_FORBIDDEN"
    assert "secret" not in output.out + output.err


def test_camera_only_app_cli_single_json_and_safe_pending_notice(
    camera, tmp_path, capsys, monkeypatch
):
    from rosclaw.app.cli import dispatch_app_argv
    from rosclaw.app.store import AppStore

    AppStore(tmp_path).install("ros-claw/realsense-capture")
    monkeypatch.setattr("rosclaw.app.cli.DaemonClient", lambda **kw: camera.client)
    code = dispatch_app_argv(
        [
            "app",
            "run",
            "realsense-capture",
            "--mode",
            "REAL",
            "--body",
            "fixture-camera",
            "--home",
            str(tmp_path),
            "--json",
        ]
    )
    output = capsys.readouterr()
    assert code == 0 and len(camera.actions) == 1
    payload = json.loads(output.out)
    assert payload["proposal_ids"] == camera.proposals
    event = json.loads(output.err)
    assert event == {
        "decision": "APPROVAL_PENDING",
        "action_id": camera.checks[0],
        "request_id": camera.proposals[0],
    }
    assert "private" not in output.out + output.err
    assert len(payload["verification"]) >= 3


def test_hand_example_is_shadow_only_without_permission_inputs(tmp_path):
    from rosclaw.app.store import AppStore
    store = AppStore(tmp_path)
    store.install("ros-claw/rh56-rps")
    _, app = store.resolve("rh56-rps")
    assert app.requires.modes == ["SHADOW"]
    assert "permit" not in app.model_dump_json()
