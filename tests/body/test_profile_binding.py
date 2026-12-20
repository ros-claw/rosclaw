"""A workspace binds one immutable profile, even when a newer catalog is available."""

import hashlib
import json
import sys

import pytest
import yaml

from rosclaw.body.compatibility import SkillCompatibilityChecker
from rosclaw.body.references import RosclawURI
from rosclaw.body.registry import BodyRegistryError
from rosclaw.body.resolver import BodyResolver
from rosclaw.body.schema import EffectiveBody, SkillManifest
from rosclaw.body.service import BodyInstanceService
from rosclaw.body.workspace_validator import BodyValidator


@pytest.fixture()
def pinned(tmp_path):
    BodyInstanceService(tmp_path).create_or_init(
        "unitree-g1", name="arm", mode="registry", update_registry=True
    )
    return BodyResolver(tmp_path, "arm")


def rewrite(path, *parts, value):
    content = yaml.safe_load(path.read_bytes())
    target = content
    for key in parts[:-1]:
        target = target[key]
    target[parts[-1]] = value
    path.write_text(yaml.safe_dump(content))


def test_alias_uses_same_revision_for_validation_and_compilation(pinned):
    profile = pinned.get_current_eurdf_profile()
    assert profile.profile_id == "unitree_g1"
    assert pinned.resolve("rosclaw://eurdf/unitree-g1@1.0.0") == profile
    assert pinned.resolve("rosclaw://eurdf/g1") == profile
    checks = {c.check_id: c.status for c in BodyValidator(pinned).validate_all().checks}
    assert checks["eurdf-checksum"] == checks["eurdf-source-stale"] == "pass"
    current = pinned.get_effective_body()
    assert (
        current.source_trace["profile_checksum"]
        == pinned.get_current_body_yaml().model_ref["profile_checksum"]
    )
    assert current.effective_body_hash == pinned.get_effective_body(False).effective_body_hash


@pytest.mark.parametrize(
    "fault",
    [
        "missing_model",
        "missing_lock",
        "removed_pins",
        "modified_model",
        "swapped_id",
        "swapped_version",
        "lock_uri",
        "lock_id",
        "lock_version",
        "lock_checksum",
        "lock_bundle",
        "body_checksum",
        "body_id",
        "body_model",
        "body_uri",
        "body_lock_path",
        "body_version",
        "registry_version",
        "registry_profile",
        "linked_file",
        "linked_dir",
    ],
)
def test_disagreement_blocks_all_reads_and_updates(pinned, fault):
    model, lock, body = pinned.eurdf_profile_path, pinned.eurdf_lock_path, pinned.body_yaml_path
    if fault == "missing_model":
        model.unlink()
    elif fault == "missing_lock":
        lock.unlink()
    elif fault == "removed_pins":
        rewrite(body, "model_ref", value={})
    elif fault == "modified_model":
        rewrite(model, "safety", "safety_level", value="RELAXED")
    elif fault.startswith("swapped"):
        rewrite(model, "profile_id" if fault.endswith("id") else "profile_version", value="other")
        digest = "sha256:" + hashlib.sha256(model.read_bytes()).hexdigest()
        rewrite(lock, "checksum", value=digest)
        rewrite(body, "model_ref", "profile_checksum", value=digest)
    elif fault.startswith("lock_"):
        key = {
            "lock_uri": "uri",
            "lock_id": "profile_id",
            "lock_version": "profile_version",
            "lock_checksum": "checksum",
            "lock_bundle": "bundle_sha256",
        }[fault]
        rewrite(lock, key, value="wrong")
    elif fault in ("body_id", "body_model"):
        rewrite(body, "body_instance", "id" if fault == "body_id" else "robot_model", value="other")
    elif fault.startswith("body_"):
        key = {
            "body_checksum": "profile_checksum",
            "body_uri": "eurdf_uri",
            "body_lock_path": "lock_file",
            "body_version": "profile_version",
        }[fault]
        rewrite(body, "model_ref", key, value="other")
    elif fault.startswith("registry_"):
        key = "profile_id" if fault == "registry_profile" else "profile_version"
        rewrite(pinned.registry_manager.registry_path, "bodies", "arm", key, value="other")
    else:
        where = model if fault == "linked_file" else model.parent
        backup = where.rename(pinned.workspace / "other")
        where.symlink_to(backup)
    before = {p: p.read_bytes() for p in pinned.workspace.rglob("*") if p.is_file()}
    for read in (
        pinned.get_current_eurdf_profile,
        pinned.get_effective_body,
        lambda: pinned.get_effective_body(False),
        pinned.recompile_effective_body,
        lambda: pinned.update_body_yaml({"runtime_state.health": "unknown"}),
    ):
        with pytest.raises(BodyRegistryError):
            read()
    assert BodyValidator(pinned).validate_all().result in ("FAIL", "BLOCKED")
    assert all(p.read_bytes() == value for p, value in before.items())


@pytest.mark.parametrize("key", ["body_instance_id", "model_ref"])
def test_wrong_calibration_is_not_used_by_either_reader(pinned, key):
    rewrite(pinned.calibration_yaml_path, key, value="another")
    with pytest.raises(BodyRegistryError):
        pinned.get_effective_body()
    with pytest.raises(BodyRegistryError):
        pinned.get_effective_body(False)
    assert BodyValidator(pinned).validate_all().result in ("FAIL", "BLOCKED")


def calibration_update(pinned, monkeypatch, data):
    from rosclaw.cli import main

    source = pinned.workspace / "candidate.yaml"
    source.write_text(yaml.safe_dump(data))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rosclaw",
            "body",
            "calibration",
            "update",
            "--file",
            str(source),
            "--workspace",
            str(pinned.workspace),
            "--body",
            "arm",
        ],
    )
    return main()


@pytest.mark.parametrize(
    "changes",
    [
        {"body_instance_id": "another"},
        {"model_ref": "rosclaw://eurdf/ur5e@5.12.0"},
        {"schema": "unsupported"},
        {"validation": "done"},
        {"joint_offsets": {"invented": 0.3}},
        {"sensor_intrinsics": {"imaginary": {"fx": 3.0}}},
        {"joint_offsets": None},
        {"sensor_extrinsics": {"head_camera": {"x": float("nan")}}},
        {"body_instance_id": ""},
        {"validity": {"overall_status": "validated"}, "validation": {"status": "invalid"}},
    ],
)
def test_rejected_calibration_update_preserves_all_records(pinned, monkeypatch, changes):
    before = {p: p.read_bytes() for p in pinned.body_dir.rglob("*") if p.is_file()}
    assert calibration_update(pinned, monkeypatch, {"body_instance_id": "arm", **changes}) == 1
    assert all(p.read_bytes() == value for p, value in before.items())


def test_calibration_history_is_scoped_to_instance_and_pins_actual_inputs(pinned, monkeypatch):
    before = pinned.get_effective_body().effective_body_hash
    for fx in (480.0, 490.0):
        assert (
            calibration_update(
                pinned,
                monkeypatch,
                {
                    "body_instance_id": "arm",
                    "sensor_intrinsics": {"head_camera": {"fx": fx}},
                    "validation": {"status": "validated"},
                },
            )
            == 0
        )
        assert pinned.get_calibration().model_ref == "rosclaw://eurdf/unitree-g1@1.0.0"
        effective = pinned.get_effective_body(False)
        assert effective.effective_body_hash != before
        assert effective.sensors["head_camera"]["intrinsics"] == {"fx": fx}
        assert (
            effective.source_trace["calibration_checksum"]
            == "sha256:" + hashlib.sha256(pinned.calibration_yaml_path.read_bytes()).hexdigest()
        )
        event = pinned.get_maintenance_events()[-1]
        assert event.after["checksum"] == effective.source_trace["calibration_checksum"]
        assert event.before["checksum"] != event.after["checksum"]
        before = effective.effective_body_hash


def test_calibration_failure_rolls_back_files(pinned, monkeypatch):
    from rosclaw.body.notes import MaintenanceLog

    def fail(*args, **kwargs):
        raise OSError("journal unavailable")

    monkeypatch.setattr(MaintenanceLog, "write_calibration_event", fail)
    before = {p: p.read_bytes() for p in pinned.body_dir.rglob("*") if p.is_file()}
    assert (
        calibration_update(
            pinned, monkeypatch, {"body_instance_id": "arm", "validation": {"status": "validated"}}
        )
        == 1
    )
    assert all(p.read_bytes() == value for p, value in before.items())


@pytest.mark.parametrize("update_hash", [False, True])
def test_cached_snapshot_checked_against_source_without_writing(pinned, update_hash):
    cached = pinned.get_effective_body(False)
    cached.capabilities["enabled"].append("unapproved")
    if update_hash:
        cached.effective_body_hash = cached.compute_hash()
    snapshot = pinned.effective_body_path
    snapshot.write_text(json.dumps(cached.to_dict()))
    before = snapshot.read_bytes()
    with pytest.raises(BodyRegistryError):
        pinned.get_effective_body(False)
    assert "unapproved" not in pinned.get_effective_body().capabilities["enabled"]
    assert snapshot.read_bytes() == before
    fresh = pinned.recompile_effective_body()
    assert pinned.get_effective_body(False) == fresh


def test_invalid_target_does_not_replace_active_instance(pinned):
    manager = pinned.registry_manager
    BodyInstanceService(pinned.workspace).create_or_init(
        "ur5e", name="bad", mode="registry", update_registry=True
    )
    BodyResolver(pinned.workspace, "bad").eurdf_profile_path.unlink()
    with pytest.raises(BodyRegistryError):
        manager.set_current_body_id("bad")
    assert manager.get_current_body_id() == "arm"


@pytest.mark.parametrize(
    "uri",
    [
        "rosclaw://eurdf/ur5e",
        "rosclaw://eurdf/g1@1.0.1",
        "rosclaw://eurdf/g1@",
        "rosclaw://body/unknown",
        "rosclaw://body/current/unknown",
        "rosclaw://body/arm@old",
    ],
)
def test_resolve_cannot_return_the_active_body_for_an_unrelated_uri(pinned, uri):
    with pytest.raises(ValueError):
        pinned.resolve(uri)


def test_zoo_uri_and_skill_match_the_entire_id():
    name = "dexhands/inspire_hand/right"
    uri = f"rosclaw://eurdf/{name}@2.1.0"
    parsed = RosclawURI(uri)
    assert (parsed.path, parsed.version, parsed.qualifier) == (name, "2.1.0", None)
    body = EffectiveBody(
        body_instance_id="hand", eurdf_uri=uri, effective_body_hash="", compiled_at=""
    )
    for allowed in (
        [name],
        [name + "@2.1.0"],
        ["right"],
        ["dexhands/other/right"],
        [name + "@2.1.1"],
        name,
    ):
        skill = SkillManifest("open", requires={"eurdf": {"compatible_profiles": allowed}})
        status = SkillCompatibilityChecker().check_one(skill, body).status
        assert status == ("compatible" if allowed in ([name], [name + "@2.1.0"]) else "blocked")


def test_agent_summary_is_generated_from_current_pins(pinned, monkeypatch, capsys):
    from rosclaw.cli import main

    saved = pinned.generated_dir / "embodiment.agent.json"
    saved.write_text('{"capabilities": {"enabled": ["unapproved"]}}')
    monkeypatch.setattr(
        sys, "argv", ["rosclaw", "body", "show", "--agent", "--workspace", str(pinned.workspace)]
    )
    assert main() == 0
    info = json.loads(capsys.readouterr().out)
    assert "unapproved" not in info["capabilities"]["enabled"]
    assert info["effective_body_hash"] == pinned.get_effective_body_hash()
    pinned.eurdf_lock_path.unlink()
    assert main() != 0
    assert "unapproved" not in capsys.readouterr().out


def test_damaged_model_does_not_produce_a_cli_traceback(pinned, monkeypatch, capsys):
    from rosclaw.cli import main

    pinned.eurdf_profile_path.unlink()
    monkeypatch.setattr(
        sys, "argv", ["rosclaw", "body", "state", "--json", "--workspace", str(pinned.workspace)]
    )
    assert main() != 0
    assert "e-URDF" in capsys.readouterr().err


def test_switching_to_a_named_body_resolves_that_exact_snapshot(pinned):
    BodyInstanceService(pinned.workspace).create_or_init(
        "ur5e", name="other", mode="registry", update_registry=True
    )
    other = pinned.resolve("rosclaw://body/other/effective")
    assert other.body_instance_id == "other"
    assert other.eurdf_uri == "rosclaw://eurdf/ur5e@5.12.0"
    assert pinned.get_effective_body().body_instance_id == "arm"


def test_registry_never_reads_another_directory_as_a_body(pinned):
    manager = pinned.registry_manager
    rewrite(manager.registry_path, "bodies", "arm", "path", value="../outside")
    with pytest.raises(BodyRegistryError):
        BodyResolver(pinned.workspace, "arm")


def test_missing_active_body_cannot_silently_select_first_record(pinned):
    manager = pinned.registry_manager
    rewrite(manager.registry_path, "current_body_id", value="absent")
    with pytest.raises(BodyRegistryError):
        BodyResolver(pinned.workspace)


def test_switch_rejects_missing_instance_records(pinned):
    pinned.body_yaml_path.unlink()
    with pytest.raises(BodyRegistryError):
        pinned.registry_manager.set_current_body_id("arm")


@pytest.mark.parametrize("fault", ["archive", "save", "delete_save"])
def test_failed_removal_retains_registered_data(pinned, monkeypatch, fault):
    manager = pinned.registry_manager
    before = manager.registry_path.read_bytes()
    records = {p: p.read_bytes() for p in pinned.body_dir.rglob("*") if p.is_file()}

    def fail(*args):
        raise OSError("write failure")

    monkeypatch.setattr(manager, "_archive" if fault == "archive" else "save", fail)
    with pytest.raises(OSError):
        manager.remove_body("arm", archive=fault != "delete_save")
    assert manager.registry_path.read_bytes() == before
    assert all(p.read_bytes() == value for p, value in records.items())


def test_transition_cannot_choose_an_invalid_instance_implicitly(pinned):
    manager = pinned.registry_manager
    BodyInstanceService(pinned.workspace).create_or_init(
        "ur5e", name="bad", mode="registry", update_registry=True
    )
    BodyResolver(pinned.workspace, "bad").eurdf_lock_path.unlink()
    with pytest.raises(BodyRegistryError):
        manager.remove_body("arm")
    assert manager.get_current_body_id() == "arm"
    assert pinned.get_effective_body().body_instance_id == "arm"
