"""Installed App, daemon socket, signed Pack and a hardware-free SHADOW preview."""

from __future__ import annotations

import json
import uuid

import pytest

from rosclaw.app.cli import dispatch_app_argv
from rosclaw.app.runner import AppRunner
from rosclaw.app.schema import AppManifest
from rosclaw.app.store import AppStore
from rosclaw.daemon.client import DaemonClient
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.kernel import ExecutionMode
from tests.robot_pack.test_runtime_loader import _limo_tone_action, _load_signed_limo_fixture


@pytest.fixture
def packed(tmp_path, monkeypatch):
    home = tmp_path / "apps"
    runtime, instance = _load_signed_limo_fixture(
        tmp_path, "limo", endpoint=uuid.uuid4().hex + ".invalid", serial=uuid.uuid4().hex
    )
    action = _limo_tone_action(instance)
    manifest = AppManifest.model_validate(
        {
            "apiVersion": "rosclaw.io/v1",
            "kind": "App",
            "metadata": {"name": "preview-tone"},
            "requires": {"capabilities": [action.capability_id]},
            "workflow": [
                {"call": action.capability_id, "save_as": "preview", "input": action.arguments}
            ],
            "verification": {"require": ["preview.dispatch_result.hardware_dispatched == false"]},
        }
    )
    socket = tmp_path / "run" / "app.sock"
    service = DaemonControlPlane(runtime=runtime)
    daemon = RosclawDaemon(service=service, socket_path=socket)
    sessions = []
    create = service.create_session

    def counted(*a, **k):
        sessions.append(k)
        return create(*a, **k)

    monkeypatch.setattr(service, "create_session", counted)
    daemon.start()
    try:
        client = DaemonClient(socket_path=socket)
        yield manifest, client, instance, home, sessions
        assert client.get_runtime_status()["hardware_actions_executed"] == 0
    finally:
        daemon.stop()


def test_run_installed_shadow_app_without_copying_snapshot(packed, tmp_path, capsys):
    manifest, client, instance, home, sessions = packed
    path = tmp_path / "app.yaml"
    path.write_text(json.dumps(manifest.to_dict()))
    AppStore(home).install(path)
    capsys.readouterr()
    rc = dispatch_app_argv(
        [
            "app",
            "run",
            manifest.metadata.name,
            "--body",
            instance.instance_id,
            "--socket",
            str(client.socket_path),
            "--home",
            str(home),
            "--json",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert rc == 0, report
    assert len(sessions) == 1
    assert report["trust_level"] == "UNVERIFIED"
    assert report["status"] == "success"
    assert report["usable_for_real_execution"] is False
    (receipt,) = report["receipts"]
    assert receipt["body_snapshot_hash"] == instance.body_snapshot_hash
    assert receipt["evidence_domain"] == "SHADOW"
    assert receipt["dispatch_result"]["hardware_dispatched"] is False
    assert receipt["evidence_level"] == "TASK_VERIFIED"
    ticket = client.get_action_status(receipt["action_id"])
    assert ticket["required_evidence"] == "TASK_VERIFIED"
    assert client.get_session(ticket["session_id"])["session"]["state"] == "CLOSED"


@pytest.mark.parametrize(
    "fault,code",
    [
        ("wrong_body", "ROBOT_PACK_BODY_MISMATCH"),
        ("wrong_snapshot", "ROBOT_PACK_BODY_SNAPSHOT_MISMATCH"),
        ("invalid_hash", "BODY_SNAPSHOT_REQUIRED"),
        ("no_owner", "BODY_SNAPSHOT_REQUIRED"),
        ("no_generation", "BODY_SNAPSHOT_REQUIRED"),
        ("unconfigured", "BODY_SNAPSHOT_REQUIRED"),
        ("no_executor", "SHADOW_EXECUTOR_UNAVAILABLE"),
        ("incorrect_modes", "ROBOT_PACK_CONTRACT_INVALID"),
        ("bad_evidence", "ROBOT_PACK_CONTRACT_INVALID"),
        ("bad_schema", "ROBOT_PACK_CONTRACT_INVALID"),
        ("blocked", "LIMO_PREVIEW_BLOCKED"),
        ("static_arg", "ROBOT_PACK_ARGUMENTS_INVALID"),
        ("late_arg", "ROBOT_PACK_ARGUMENTS_INVALID"),
        ("dynamic_schema", "ROBOT_PACK_ARGUMENTS_INVALID"),
        ("missing_next", "ROBOT_PACK_CAPABILITY_MISMATCH"),
    ],
)
def test_entire_fixed_plan_checked_before_the_first_session(packed, monkeypatch, fault, code):
    manifest, client, instance, _, sessions = packed
    inventory = client.get_capability_inventory()
    body = inventory["body"]
    current = manifest.workflow[0]
    last = current.model_copy(deep=True)
    last.save_as = "last"
    manifest.workflow.append(last)
    item = inventory["capabilities"][current.call]
    if fault == "invalid_hash":
        body["body_snapshot_hash"] = "not-a-hash"
    if fault == "no_owner":
        inventory["inventory_owner"] = "other"
    if fault == "no_generation":
        inventory["daemon_instance_id"] = None
    if fault == "unconfigured":
        body["configured"] = False
    if fault == "no_executor":
        item["registered_modes"] = []
    if fault == "incorrect_modes":
        item["registered_modes"] = "SHADOW"
    if fault == "bad_evidence":
        item["required_evidence"] = "synthetic"
    if fault == "bad_schema":
        item["input_schema"] = {"type": "object"}
    if fault == "blocked":
        item["unavailable_modes"] = {
            "SHADOW": {"code": "LIMO_PREVIEW_BLOCKED", "message": "sensitive"}
        }
    if fault == "static_arg":
        current.input["volume_percent"] = "bad"
    if fault in {"late_arg", "dynamic_schema"}:
        last.input["frequency_hz"] = "bad"
    if fault == "dynamic_schema":
        last.input["volume_percent"] = "${preview.observations.0.arguments.volume_percent}"
    if fault == "missing_next":
        last.call = "missing.execution"
        manifest.requires.capabilities.append(last.call)
    monkeypatch.setattr(client, "get_capability_inventory", lambda: inventory)
    result = AppRunner(client).run(
        manifest,
        body_id="elsewhere" if fault == "wrong_body" else instance.instance_id,
        body_snapshot_hash="a" * 64 if fault == "wrong_snapshot" else "",
        execution_mode=ExecutionMode.SHADOW,
    )
    assert result.status == "failed" and result.error["code"] == code, result.to_dict()
    assert not sessions and result.action_ids == []
    assert "sensitive" not in json.dumps(result.to_dict())


@pytest.mark.parametrize(
    "path,steps",
    [
        ("observations.0.arguments.volume_percent", 2),
        ("final_state", 1),
    ],
)
def test_typed_dynamic_inputs_checked_when_receipts_arrive(packed, path, steps):
    manifest, client, instance, _, sessions = packed
    later = manifest.workflow[0].model_copy(deep=True)
    later.save_as = "again"
    later.input["volume_percent"] = "${preview." + path + "}"
    manifest.workflow.append(later)
    result = AppRunner(client).run(
        manifest,
        body_id=instance.instance_id,
        body_snapshot_hash="",
        execution_mode=ExecutionMode.SHADOW,
    )
    assert len(sessions) == 1
    assert len(result.action_ids) == len(result.receipts) == steps, result.to_dict()
    assert result.status == ("success" if steps == 2 else "failed")
    if steps == 1:
        assert result.error["code"] == "ROBOT_PACK_ARGUMENTS_INVALID"


def test_installed_preview_is_explicitly_shadow_only(packed, capsys):
    manifest, client, instance, home, sessions = packed
    store = AppStore(home)
    record = store.install("ros-claw/limo-tone-preview")
    _, installed = store.resolve(record.name)
    assert installed.workflow[0].input == manifest.workflow[0].input
    capsys.readouterr()
    assert dispatch_app_argv(["app", "validate", record.name, "--home", str(home), "--json"]) == 0
    validated = json.loads(capsys.readouterr().out)
    assert validated["modes"] == ["SHADOW"]
    for mode in ExecutionMode:
        result = AppRunner(client).run(installed, body_id=instance.instance_id, execution_mode=mode)
        if mode is ExecutionMode.SHADOW:
            assert result.status == "success"
            assert len(result.verification) == 3 and all(
                check["passed"] for check in result.verification
            )
        else:
            assert result.status == "failed" and result.error["code"] == "APP_MODE_FORBIDDEN"
            assert not result.action_ids
    assert len(sessions) == 1


@pytest.mark.parametrize(
    "modes", [[], ["shadow"], ["SHADOW", "SHADOW"], ["bogus"], "REAL", ["ANY"], [None]]
)
def test_invalid_app_modes_rejected(modes):
    manifest = AppManifest.from_path(AppStore.builtin_root() / "realsense-inspect")
    raw = manifest.to_dict()
    raw["requires"]["modes"] = modes
    with pytest.raises(ValueError):
        AppManifest.model_validate(raw)


def test_input_that_looks_like_a_receipt_is_not_deferred(packed):
    manifest, client, instance, _, sessions = packed
    last = manifest.workflow[0].model_copy(deep=True)
    last.save_as = "again"
    last.input["volume_percent"] = "${input.value}"
    manifest.workflow.append(last)
    result = AppRunner(client).run(
        manifest,
        body_id=instance.instance_id,
        execution_mode=ExecutionMode.SHADOW,
        body_snapshot_hash=instance.body_snapshot_hash,
        inputs={"value": "${preview.final_state}"},
    )
    assert result.status == "failed" and result.error["code"] == "ROBOT_PACK_ARGUMENTS_INVALID"
    assert not sessions
