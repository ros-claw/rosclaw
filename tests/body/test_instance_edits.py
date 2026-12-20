"""A CLI edit must be validated against exactly one installed instance."""

import json
import sys

import pytest
import yaml

from rosclaw.body.resolver import BodyResolver
from rosclaw.body.service import BodyInstanceService
from rosclaw.cli import main


@pytest.fixture
def body(tmp_path, monkeypatch):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "walk.skill.yaml").write_text(
        yaml.safe_dump(
            {
                "skill_id": "walk_demo",
                "skill_version": "1",
                "requires": {"capabilities": {"all_of": ["walk"]}},
            }
        )
    )
    BodyInstanceService(workspace=tmp_path).create_or_init(robot="g1", name="cell", mode="single")
    return BodyResolver(workspace=tmp_path)


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["rosclaw", "body", *args])
    return main()


def test_status_resolves_actuator_instead_of_creating_sensor(body, monkeypatch):
    assert run(monkeypatch, "update-state", "--component-status", "right_arm=unavailable") == 0
    effective = body.get_effective_body()
    assert effective.actuators["right_arm"]["status"] == "unavailable"
    assert "right_arm" not in body.get_current_body_yaml().installed_components["sensors"]
    assert "dual_arm_coordination" in effective.capabilities["blocked"]


def test_repeated_capability_edits_merge_and_refresh(body, monkeypatch):
    for cap in ("walk", "reach"):
        assert run(monkeypatch, "update-state", "--disable-capability", cap) == 0
    assert {"walk", "reach"} <= set(body.get_effective_body().capabilities["blocked"])
    assert body.get_skill_compatibility().skills["walk_demo@1"].status == "blocked"
    assert run(monkeypatch, "update-state", "--enable-capability", "walk") == 0
    caps = body.get_effective_body().capabilities
    assert "walk" in caps["enabled"] and "reach" in caps["blocked"]


def test_capability_command_updates_agent_views_and_skills(body, monkeypatch):
    assert run(monkeypatch, "capability", "disable", "walk", "--reason", "inspection") == 0
    effective = body.get_effective_body()
    report = body.get_skill_compatibility()
    assert report.effective_body_hash == effective.effective_body_hash
    assert report.skills["walk_demo@1"].status == "blocked"
    assert effective.effective_body_hash in body.embodiment_md_path.read_text()


@pytest.mark.parametrize(
    "args",
    [
        ["--component-status", "missing=available"],
        ["--component-status", "right_arm=okayish"],
        ["--set", "installed_components.sensors.right_arm.status=unavailable"],
        ["--set", "installed_components.sensors.imu.installed=yes"],
        ["--set", "body_instance.id=alias"],
        ["--set", "model_ref=null"],
        ["--set", "agent_policy.direct_real_robot_execution_allowed=true"],
        ["--set", "metadata.robot_pack_manifest_digest=bad"],
        ["--set", "safety.status=nominal"],
        ["--set", "calibration.status=validated"],
        ["--set", "runtime_state..field=3"],
        ["--set", "runtime_state.battery_percent=nan"],
        ["--set", "runtime_state.online=OK"],
        ["--set", "runtime_state.battery_percent=105"],
        ["--set", "runtime_state=bad"],
        ["--set", "joints.arm.name=bad"],
        ["--enable-capability", "missing"],
        ["--enable-capability", "walk", "--disable-capability", "walk"],
        ["--unset", "agent_policy"],
    ],
)
def test_bad_update_preserves_state_and_history(body, monkeypatch, args):
    paths = [body.body_yaml_path, body.maintenance_log_path, body.effective_body_path]
    before = [p.read_bytes() for p in paths]
    assert run(monkeypatch, "update-state", "--set", "runtime_state.health=ok", *args) == 1
    assert [p.read_bytes() for p in paths] == before


def test_unset_runtime_value_really_removes_it(body, monkeypatch):
    assert run(monkeypatch, "update-state", "--set", "runtime_state.charge_count=12") == 0
    assert run(monkeypatch, "update-state", "--unset", "runtime_state.charge_count") == 0
    assert "charge_count" not in body.get_current_body_yaml().runtime_state


def test_skip_skill_check_does_not_carry_forward_stale_approval(body, monkeypatch):
    assert run(monkeypatch, "update-state", "--disable-capability", "walk", "--no-skill-check") == 0
    effective = body.get_effective_body()
    report = body.get_skill_compatibility()
    assert not report.skills and report.effective_body_hash == effective.effective_body_hash
    for filename in ("body.summary.json", "safety.summary.json", "embodiment.agent.json"):
        assert (
            json.loads((body.generated_dir / filename).read_text())["effective_body_hash"]
            == effective.effective_body_hash
        )
    assert "walk_demo@1" not in body.embodiment_md_path.read_text()


def test_forbidden_motion_cannot_be_marked_enabled(tmp_path, monkeypatch):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    BodyInstanceService(workspace=tmp_path).create_or_init(robot="limo", name="car", mode="single")
    resolver = BodyResolver(workspace=tmp_path)
    before = resolver.body_yaml_path.read_bytes()
    for command in [["capability", "enable"], ["update-state", "--enable-capability"]]:
        assert run(monkeypatch, *command, "limo_direct_cmd_vel") == 1
        assert resolver.body_yaml_path.read_bytes() == before


def test_recover_disabled_entries_written_by_previous_cli(body, monkeypatch):
    data = yaml.safe_load(body.body_yaml_path.read_text())
    data["capabilities"]["disabled"] = [
        {"capability": "reach", "reason": "legacy", "source": "human"}
    ]
    body.body_yaml_path.write_text(yaml.safe_dump(data))
    assert "reach" in body.get_effective_body().capabilities["blocked"]
    assert run(monkeypatch, "update-state", "--disable-capability", "walk") == 0
    assert body.get_current_body_yaml().capabilities["disabled"] == ["reach", "walk"]


def test_disable_clears_only_selected_capability(body, monkeypatch):
    assert run(monkeypatch, "capability", "degrade", "reach", "--reason", "service") == 0
    assert run(monkeypatch, "update-state", "--disable-capability", "walk") == 0
    assert body.get_current_body_yaml().capabilities["degraded"] == ["reach"]


def test_runtime_only_edit_regenerates_views(body, monkeypatch):
    assert run(monkeypatch, "update-state", "--set", "runtime_state.health=degraded") == 0
    current = body.get_effective_body_hash()
    assert body.get_skill_compatibility().effective_body_hash == current
    assert (
        json.loads((body.generated_dir / "safety.summary.json").read_text())["effective_body_hash"]
        == current
    )


def test_stale_reports_never_cross_body_or_updated_skill(body):
    from rosclaw.body.compatibility import SkillCompatibilityChecker
    from rosclaw.body.schema import SkillManifest

    checker = SkillCompatibilityChecker()
    skill = SkillManifest("demo", requires={"capabilities": {"all_of": ["walk"]}})
    model = body.get_effective_body()
    previous = checker.check_all([skill], model)
    assert previous.skills["demo@1.0.0"].status == "compatible"
    skill.requires["capabilities"]["all_of"] = ["missing"]
    result = checker.check_incremental(previous, [skill], model, {"head_camera"})
    assert result.skills["demo@1.0.0"].status == "blocked"


def test_incremental_rechecks_denied_capabilities_omitted_from_diff(body):
    from rosclaw.body.compatibility import SkillCompatibilityChecker
    from rosclaw.body.schema import SkillManifest

    checker = SkillCompatibilityChecker()
    skill = SkillManifest("demo", requires={"capabilities": {"all_of": ["walk"]}})
    model = body.get_effective_body()
    previous = checker.check_all([skill], model)
    model.capabilities["blocked"].append("walk")
    model.effective_body_hash = model.compute_hash()
    result = checker.check_incremental(previous, [skill], model, {"head_camera"})
    assert result.skills["demo@1.0.0"].status == "blocked"


def test_reader_ignores_cached_skill_results_after_a_direct_instance_change(body):
    before = body.get_skill_compatibility()
    assert before.skills["walk_demo@1"].status == "compatible"
    body.update_body_yaml({"capabilities.disabled": ["walk"]})
    after = body.get_skill_compatibility()
    assert after.effective_body_hash == body.get_effective_body_hash()
    assert not after.skills or after.skills["walk_demo@1"].status == "blocked"


def test_nested_or_duplicate_runtime_patch_rejected(body, monkeypatch):
    for opts in (
        ["--set", "runtime_state.health=ok", "--set", "runtime_state.health.state=bad"],
        ["--set", "runtime_state.a.x=1", "--set", "runtime_state.a=2"],
        ["--unset", "runtime_state.health", "--unset", "runtime_state.health"],
    ):
        assert run(monkeypatch, "update-state", *opts) == 1


@pytest.mark.parametrize(
    ("category", "spec"),
    [
        ("sensors", {"id": "imu", "type": "lidar"}),
        ("actuators", {"group": "left_arm", "type": "rotor"}),
    ],
)
def test_same_name_is_insufficient_for_component_matching(body, category, spec):
    from rosclaw.body.compatibility import SkillCompatibilityChecker
    from rosclaw.body.schema import SkillManifest

    skill = SkillManifest("typed", requires={category: {"all_of": [spec]}})
    assert (
        SkillCompatibilityChecker().check_one(skill, body.get_effective_body()).status == "blocked"
    )
