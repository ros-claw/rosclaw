"""A repaired device keeps its identity, calibration, restrictions and history."""

from __future__ import annotations

import fcntl
import json
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
import yaml

from rosclaw.body.notes import MaintenanceLog
from rosclaw.body.registry import BodyRegistryError
from rosclaw.body.resolver import BodyResolver
from rosclaw.body.service import BodyInstanceService
from rosclaw.robot_pack.cli import dispatch_robot_pack_argv
from rosclaw.robot_pack.instance import (
    RobotInstanceError,
    configure_robot_instance,
    load_robot_instance,
)
from rosclaw.robot_pack.runtime_loader import RobotPackRuntimeError, load_daemon_robot_pack
from tests.robot_pack.test_live_binding import change
from tests.robot_pack.test_runtime_loader import _limo_tone_action, _load_signed_limo_fixture


@pytest.fixture
def bound(tmp_path):
    runtime, instance = _load_signed_limo_fixture(
        tmp_path, "limo", endpoint=uuid.uuid4().hex + ".invalid", serial=uuid.uuid4().hex
    )
    home = tmp_path / "limo-home"
    yield runtime, instance, home, BodyResolver(home, instance.instance_id)
    runtime.stop()


def rebind(home, snapshot, name="limo"):
    return dispatch_robot_pack_argv(
        ["robot", "rebind", name, "--body-snapshot", snapshot, "--home", str(home), "--json"]
    )


def repair(resolver):
    journal = MaintenanceLog(resolver.maintenance_log_path)
    journal.write_fault_event("limo", "speaker", "high", "broken", "x")
    journal.write_resolution_event("limo", "x", "speaker", "checked")
    return resolver.recompile_effective_body().effective_body_hash


def test_only_explicit_review_can_rebind_and_old_daemon_stays_stale(bound, capsys):
    runtime, original, home, resolver = bound
    current = repair(resolver)
    assert current != original.body_snapshot_hash
    journal = resolver.maintenance_log_path.read_bytes()
    _, path = load_robot_instance("limo", home=home)
    before = path.read_bytes()
    with pytest.raises(RobotPackRuntimeError):
        load_daemon_robot_pack(runtime, robot_id="limo", home=home)
    assert rebind(home, original.body_snapshot_hash) == 2
    assert path.read_bytes() == before
    capsys.readouterr()
    assert rebind(home, current) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["previous_body_snapshot_hash"] == original.body_snapshot_hash
    assert result["instance"]["body_snapshot_hash"] == current
    assert result["changed"] is True
    after = path.read_bytes()
    updated, _ = load_robot_instance("limo", home=home)
    assert updated == original.model_copy(
        update={"body_snapshot_hash": current, "configured_at": updated.configured_at}
    )
    assert rebind(home, current) == 0
    assert json.loads(capsys.readouterr().out)["changed"] is False
    assert path.read_bytes() == after
    assert resolver.maintenance_log_path.read_bytes() == journal
    with pytest.raises(RobotPackRuntimeError):
        runtime.check_robot_pack_binding()
    assert dispatch_robot_pack_argv(["robot", "status", "limo", "--home", str(home), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["instance"]["body_snapshot_hash"] == current


@pytest.mark.parametrize(
    "mutation", ["fault", "serial", "journal", "adapter", "lock", "alias", "policy", "invalid_hash"]
)
def test_rebind_cannot_rescue_invalid_identity_or_an_open_fault(bound, mutation, capsys):
    _, instance, home, resolver = bound
    current = repair(resolver)
    path = home / "robots/instances/limo.yaml"
    before = path.read_bytes()
    name = "limo"
    if mutation == "policy":
        body = yaml.safe_load(resolver.body_yaml_path.read_bytes())
        body["agent_policy"]["direct_real_robot_execution_allowed"] = True
        resolver.body_yaml_path.write_text(yaml.safe_dump(body))
        current = resolver.recompile_effective_body().effective_body_hash
    elif mutation == "alias":
        name = instance.pack.ref
    elif mutation == "invalid_hash":
        current = "bad"
    elif mutation == "fault":
        MaintenanceLog(resolver.maintenance_log_path).write_fault_event(
            "limo", "speaker", "warning", "broken", "followup"
        )
        current = resolver.recompile_effective_body().effective_body_hash
    else:
        change(home, _limo_tone_action(instance), mutation)
    assert rebind(home, current, name) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "ROBOT_PACK_REBIND_FAILED"
    assert path.read_bytes() == before


@pytest.mark.parametrize("mutation", ["fresh", "tampered", "orphan", "other", "repeat"])
def test_force_configure_never_replaces_existing_body(bound, mutation):
    _, instance, home, resolver = bound
    if mutation != "repeat":
        repair(resolver)
    _, path = load_robot_instance("limo", home=home)
    if mutation == "orphan":
        path.unlink()
    if mutation == "tampered":
        path.write_bytes(b"invalid: [")
    before = path.read_bytes() if path.exists() else None
    marker = resolver.body_dir / "local-calibration-note"
    marker.write_bytes(b"retain")
    journal = resolver.maintenance_log_path.read_bytes()

    def configure():
        return configure_robot_instance(
            instance.pack.ref,
            home=home,
            instance_id="limo",
            model="LIMO",
            serial="OTHER" if mutation == "other" else instance.device.serial,
            stable_uri=instance.device.stable_uri,
            allow_offline=True,
            force=True,
        )

    if mutation == "repeat":
        assert configure()[0] == instance
    else:
        with pytest.raises(RobotInstanceError):
            configure()
    assert (path.read_bytes() if path.exists() else None) == before
    assert marker.read_bytes() == b"retain"
    assert resolver.maintenance_log_path.read_bytes() == journal


@pytest.mark.parametrize("operation", ["remove", "overwrite"])
def test_bound_body_is_not_a_generic_replaceable_workspace(bound, operation):
    _, _, home, resolver = bound
    repair(resolver)
    journal = resolver.maintenance_log_path.read_bytes()
    with pytest.raises(BodyRegistryError, match="bound"):
        if operation == "remove":
            resolver.registry_manager.remove_body("limo", archive=False)
        else:
            BodyInstanceService(workspace=home).create_or_init(
                "ur5e", name="limo", mode="registry", force=True, update_registry=True
            )
    assert resolver.maintenance_log_path.read_bytes() == journal


def test_runtime_check_fails_promptly_during_fault_append(bound):
    runtime, _, _, resolver = bound
    with ThreadPoolExecutor(max_workers=1) as pool, resolver.maintenance_log_path.open("ab") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        result = pool.submit(runtime.check_robot_pack_binding)
        with pytest.raises(RobotInstanceError):
            result.result(timeout=1)
    runtime.check_robot_pack_binding()


def test_device_identity_is_part_of_the_operator_reviewed_snapshot(installed_pack, tmp_path):
    from rosclaw.robot_pack.store import RobotPackStore

    original_home, _, _ = installed_pack
    alternate_home = tmp_path / "other-device"
    RobotPackStore(alternate_home).install("realsense")
    snapshots = {
        configure_robot_instance(
            "realsense",
            home=root,
            instance_id="camera",
            serial=serial,
            model="D405",
            allow_offline=True,
        )[0].body_snapshot_hash
        for root, serial in ((original_home, "CAM_A"), (alternate_home, "CAM_B"))
    }
    assert len(snapshots) == 2


def test_binding_commit_failure_does_not_leave_an_active_unbound_body(installed_pack, monkeypatch):
    from rosclaw.robot_pack import instance as api

    home, _, _ = installed_pack
    configure_robot_instance(
        "realsense",
        home=home,
        instance_id="original",
        serial="A1",
        model="D405",
        allow_offline=True,
    )
    registry = home / "body_registry.yaml"
    before = registry.read_bytes()

    def full(*args):
        raise OSError("fixture full")

    monkeypatch.setattr(api, "_write_instance_atomic", full)
    with pytest.raises((OSError, RobotInstanceError)):
        configure_robot_instance(
            "realsense",
            home=home,
            instance_id="new",
            serial="A2",
            model="D405",
            allow_offline=True,
            switch_active=True,
        )
    assert registry.read_bytes() == before
    assert not (home / "bodies/new").exists()
    assert not (home / "robots/instances/new.yaml").exists()


def test_registry_commit_failure_leaves_no_orphan_record(installed_pack, monkeypatch):
    from rosclaw.body.registry import BodyRegistryManager

    home, _, _ = installed_pack

    def full(*args):
        raise OSError("fixture full")

    monkeypatch.setattr(BodyRegistryManager, "save", full)
    with pytest.raises(RobotInstanceError):
        configure_robot_instance(
            "realsense", home=home, instance_id="new", serial="D1", model="D405", allow_offline=True
        )
    assert not (home / "bodies/new").exists()
    assert not (home / "robots/instances/new.yaml").exists()


def test_concurrent_operator_review_is_idempotent(bound):
    from rosclaw.robot_pack.instance import rebind_robot_instance

    _, instance, home, resolver = bound
    current = repair(resolver)

    def apply(_):
        return rebind_robot_instance("limo", current, home=home)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(apply, range(4)))
    saved, _ = load_robot_instance("limo", home=home)
    assert [binding for binding, _ in results] == [saved] * 4
    assert sorted(old for _, old in results) == sorted(
        [instance.body_snapshot_hash, current, current, current]
    )
