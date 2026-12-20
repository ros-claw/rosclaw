"""Bound workflow verification to the exact terminal execution facts."""

from __future__ import annotations

import json

import pytest

from rosclaw.app.runner import AppRunner
from rosclaw.app.schema import AppManifest
from rosclaw.kernel import ActionState, EvidenceLevel, ExecutionMode
from rosclaw.kernel.contracts import ExecutionReceipt
from tests.app.tickets import action_ticket


def _manifest(
    *, steps=2, template="${input.kind}", rules=("first.observations.0.detected == True",)
):
    workflow = [
        {"call": "sensor.read", "save_as": "first", "input": {"kind": template}},
        {
            "call": "sensor.read",
            "save_as": "next",
            "input": {"value": "${first.observations.0.rgb}"},
        },
    ][:steps]
    return AppManifest.model_validate(
        {
            "kind": "App",
            "apiVersion": "rosclaw.io/v1",
            "metadata": {"name": "fixture-sensor"},
            "requires": {"capabilities": ["sensor.read"]},
            "workflow": workflow,
            "verification": {"require": list(rules)},
        }
    )


class _Daemon:
    def __init__(self, change=None, *, tamper_ticket=False):
        self.actions = []
        self.tamper_ticket = tamper_ticket
        self.change = change
        self.sessions = []
        self.closed = []
        self.observation = {"rgb": "camera-color", "detected": True}
        self.final_state = ActionState.COMPLETED
        self.mode = ExecutionMode.SHADOW

    def create_session(self, **kwargs):
        self.sessions.append(kwargs)
        return {"session": kwargs}

    def close_session(self, session_id, *, reason):
        self.closed.append(session_id)
        return {"session": {"session_id": session_id, "state": "CLOSED"}}

    def request_action(self, action):
        self.actions.append(action)
        return {
            **action_ticket(action),
            "action_created_by_request": True,
            "action_id": "injected" if self.tamper_ticket else action.action_id,
        }

    def wait_for_action(self, action_id, *, timeout_sec):
        action = self.actions[-1]
        receipt = ExecutionReceipt(
            action_id=action_id,
            trace_id=action.parent_trace_id or "app-test",
            mode=action.execution_mode,
            body_id=action.body_id,
            body_snapshot_hash=action.body_snapshot_hash,
            capability_id=action.capability_id,
            final_state=self.final_state,
            evidence_level=EvidenceLevel.REQUESTED,
            dispatch_result={"accepted": True},
            observations=[self.observation.copy()],
        ).to_dict()
        result = {
            **action_ticket(action, "FINISHED"),
            "final_state": receipt["final_state"],
            "receipt": receipt,
        }
        if self.change:
            self.change(result)
        return result


def _run(daemon, app=None, inputs=None):
    return AppRunner(daemon).run(
        app or _manifest(),
        body_id="sensor",
        body_snapshot_hash="sha256:camera",
        execution_mode=daemon.mode,
        inputs={"kind": "color"} if inputs is None else inputs,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("scheduler_state", "QUEUED"),
        ("orphan_policy", "invented"),
        ("action_lease", {}),
        ("required_evidence", "PHYSICALLY_OBSERVED"),
        ("deadline_at", "2020-01-02T12:00:00Z"),
        ("publication_attempt", {"ros_goal_id": None}),
        ("receipt.verification_result", {"passed": False, "success": True}),
        ("state", "RUNNING"),
        ("state", "CANCELLED"),
        ("action_id", "other"),
        ("body_id", "other"),
        ("session_id", "other"),
        ("capability_id", "other"),
        ("execution_mode", "REAL"),
        ("action_intent_hash", "other"),
        ("final_state", "FAILED"),
        ("receipt.schema_version", "other"),
        ("receipt.mode", "REAL"),
        ("receipt.action_id", "other"),
        ("receipt.body_id", "other"),
        ("receipt.body_snapshot_hash", "other"),
        ("receipt.capability_id", "other"),
        ("receipt.execution_mode", "REAL"),
        ("receipt.evidence_domain", "HARDWARE"),
        ("receipt.evidence_level", "SYNTHETIC"),
        ("receipt.trust_level", "VERIFIED"),
        ("receipt.verified", True),
        ("receipt.started_at", "2001-01-01"),
        ("receipt.finished_at", "2001-01-01T00:00:00Z"),
        ("receipt.dispatch_result", {"accepted": False}),
        ("receipt.verification_result", {"success": False}),
        ("receipt.usable_for_real_execution", True),
        ("receipt.valid_for_promotion", True),
        ("receipt.acknowledgement_stage", "unknown"),
        ("receipt.errors", [{"code": "STOP_FAILED"}]),
        (
            "receipt",
            {"final_state": "COMPLETED", "observations": [{"detected": True, "rgb": "fabricated"}]},
        ),
    ],
)
def test_foreign_or_inconsistent_receipts_never_feed_the_next_step(field, value):
    def change(row):
        if field.startswith("receipt."):
            row["receipt"][field[8:]] = value
        else:
            row[field] = value

    daemon = _Daemon(change)
    result = _run(daemon)
    assert result.status == "failed" and len(daemon.actions) == 1
    assert result.to_dict()["trust_level"] != "VERIFIED"
    assert daemon.closed == [result.session_id]
    assert result.to_dict()["action_ids"] == [daemon.actions[0].action_id]


def test_a_swapped_admission_ticket_is_never_followed():
    daemon = _Daemon(tamper_ticket=True)
    reads = []
    original = daemon.wait_for_action

    def tracked(action_id, *, timeout_sec):
        reads.append(action_id)
        return original(action_id, timeout_sec=timeout_sec)

    daemon.wait_for_action = tracked
    result = _run(daemon)
    assert result.status == "failed" and len(daemon.actions) == 1 and not reads
    assert result.to_dict()["action_ids"] == [daemon.actions[0].action_id]


@pytest.mark.parametrize("value", ["True", "true", 1, None])
def test_receipt_boolean_verification_is_type_preserving(value):
    daemon = _Daemon()
    daemon.observation["detected"] = value
    result = _run(daemon)
    assert result.status == "failed" and not result.verification[0]["passed"]
    assert len(daemon.actions) == 1


@pytest.mark.parametrize(
    ("expected", "value", "success"),
    [
        ("True", True, True),
        ("true", True, True),
        ("false", False, True),
        ("false", "false", False),
        ('"true"', "true", True),
        ("1", "1", False),
        ("1", True, False),
        ("1", 1, True),
        ("0.5", 0.5, True),
        ("COMPLETED", "COMPLETED", True),
    ],
)
def test_receipt_comparisons_accept_only_the_declared_scalar(expected, value, success):
    daemon = _Daemon()
    daemon.observation["detected"] = value
    result = _run(daemon, _manifest(rules=(f"first.observations.0.detected == {expected}",)))
    assert (result.status == "success") is success
    assert len(daemon.actions) == (2 if success else 1)


@pytest.mark.parametrize(
    "bad",
    [
        "first.observations.0.missing == None",
        "first.observations.0.missing == null",
        "first.final_state == COMPLETED == True",
        "first.final_state == 1e9999",
        "first..final_state.exists",
        "sensor.final_state == COMPLETED",
        "input.kind == color",
        "first.unknown != True",
        "first.final_state",
        "first == True",
    ],
)
def test_verification_syntax_and_receipt_paths_are_checked_before_admission(bad):
    with pytest.raises(ValueError):
        _manifest(rules=(bad,))


@pytest.mark.parametrize(
    "template",
    [
        "${first.observations}",
        "${next.observations.0}",
        "${missing.arg}",
        "${input..kind}",
        "${input.name",
        "${input.}",
        "${0.key}",
        "${input}",
    ],
)
def test_unresolved_or_forward_references_are_invalid(template):
    with pytest.raises(ValueError):
        _manifest(template=template)


@pytest.mark.parametrize(
    "inputs",
    [
        {"kind": {"device": "/dev/tty8"}},
        {"kind": "/cmd_vel"},
        {"kind": "/sys/device"},
        {"kind": float("nan")},
        {"kind": {"port": 7}},
        {},
    ],
)
def test_dynamic_inputs_are_checked_before_opening_a_session(inputs):
    daemon = _Daemon()
    result = _run(daemon, inputs=inputs)
    assert result.status == "failed"
    assert not daemon.actions and not daemon.sessions and not daemon.closed


def test_invalid_second_step_external_parameter_is_detected_before_any_step():
    daemon = _Daemon()
    manifest = _manifest()
    manifest.workflow[1].input["option"] = "${input.forgotten}"
    result = _run(daemon, manifest)
    assert result.status == "failed"
    assert not daemon.sessions and not daemon.actions


def test_observations_cannot_smuggle_driver_details_into_a_subsequent_call():
    daemon = _Daemon()
    daemon.observation["rgb"] = {"topic": "/cmd_vel"}
    assert _run(daemon).status == "failed"
    assert len(daemon.actions) == 1


def test_mutating_a_manifest_during_the_run_does_not_change_its_physical_steps():
    manifest = _manifest()

    def mutate(_):
        manifest.workflow[1].input["value"] = "other"
        manifest.workflow[1].call = "body.unapproved"

    daemon = _Daemon(mutate)
    result = _run(daemon, manifest)
    assert result.status == "success"
    assert daemon.actions[-1].arguments == {"value": "camera-color"}
    assert daemon.actions[-1].capability_id == "sensor.read"


def test_a_degraded_shadow_step_is_not_a_successful_physical_task():
    daemon = _Daemon()
    daemon.final_state = ActionState.DEGRADED
    result = _run(daemon)
    assert result.status != "success" and len(daemon.actions) == 1
    assert result.receipts[0]["final_state"] == "DEGRADED"
    assert result.to_dict()["usable_for_real_execution"] is False


def test_ambiguous_submission_keeps_the_original_lookup_key_and_no_retry():
    daemon = _Daemon()
    submit = daemon.request_action

    def lost(action):
        submit(action)
        raise TimeoutError("lost ack")

    daemon.request_action = lost
    result = _run(daemon)
    assert result.status == "failed" and len(daemon.actions) == 1
    assert result.error["code"] == "OUTCOME_UNKNOWN"
    assert result.to_dict()["action_ids"] == [daemon.actions[0].action_id]
    assert daemon.closed == [result.session_id]


def test_cli_output_does_not_republish_internal_control_fields():
    def add_internal(row):
        row["receipt"]["authorization_decision"] = {"provenance": {"permit_id": "sensitive"}}

    daemon = _Daemon(add_internal)
    result = _run(daemon)
    assert result.status == "success"
    public = result.to_dict()
    assert "sensitive" not in json.dumps(public)
    assert "session_id" not in public and public["usable_for_real_execution"] is False
    assert public["action_ids"] == [action.action_id for action in daemon.actions]
    assert result.receipts[0]["authorization_decision"]["provenance"]["permit_id"] == "sensitive"


@pytest.mark.parametrize("corrupt", [False, True])
def test_a_terminal_admission_is_checked_before_any_followup(corrupt):
    daemon = _Daemon()
    terminal = daemon.wait_for_action

    def already_done(action):
        daemon.actions.append(action)
        row = terminal(action.action_id, timeout_sec=0)
        if corrupt:
            row["receipt"]["body_id"] = "unrelated"
        return {**row, "action_created_by_request": True}

    daemon.request_action = already_done
    daemon.wait_for_action = lambda *a, **k: pytest.fail("Terminal ticket was discarded")
    result = _run(daemon)
    assert result.status == ("failed" if corrupt else "success")
    assert len(daemon.actions) == (1 if corrupt else 2)


@pytest.mark.parametrize("code", ["ACTION_WAIT_TIMEOUT", "INVALID_RESPONSE", "OUTCOME_UNKNOWN"])
def test_transport_errors_leave_only_a_lookup_key_and_safe_message(code):
    from rosclaw.daemon.client import DaemonRequestError

    daemon = _Daemon()

    def lost(*args, **kwargs):
        raise DaemonRequestError(code, "sensitive-session-or-token")

    daemon.wait_for_action = lost
    result = _run(daemon)
    assert len(daemon.actions) == 1
    assert "sensitive" not in json.dumps(result.to_dict())
    assert result.to_dict()["action_ids"] == [daemon.actions[0].action_id]
    assert result.error["code"] == "OUTCOME_UNKNOWN"


def test_app_public_error_leaves_private_transport_diagnostics_in_the_sdk():
    daemon = _Daemon()

    def lost(**kwargs):
        raise TimeoutError("sensitive-transport-diagnostic")

    daemon.create_session = lost
    result = _run(daemon)
    assert "sensitive" in result.error["message"]
    assert "sensitive" not in json.dumps(result.to_dict())
    assert not daemon.actions
