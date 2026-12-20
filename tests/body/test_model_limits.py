"""Model safety survives conversion, instance patches, persistence and skill checks."""

import copy
import sys

import pytest
import yaml

from rosclaw.body.compatibility import SkillCompatibilityChecker
from rosclaw.body.compiler import EffectiveBodyCompiler
from rosclaw.body.resolver import BodyResolver
from rosclaw.body.schema import BodyYaml, EurdfProfile, SkillManifest
from rosclaw.body.service import BodyInstanceService
from rosclaw.cli import main
from rosclaw.runtime.eurdf_loader import EURDFLoader


def model(name="limo"):
    return EurdfProfile.from_robot_complete_profile(EURDFLoader().load(name))


def compile_with(overrides, name="limo"):
    return EffectiveBodyCompiler().compile(model(name), BodyYaml(safety_overrides=overrides))


@pytest.mark.parametrize("name", ["limo", "skydio_x2", "crazyflie_2"])
def test_domain_specific_safety_survives_profile_normalization(name):
    loader = EURDFLoader()
    raw = yaml.safe_load((loader.zoo_path / name / "safety.yaml").read_text())
    full = loader.load(name)
    effective = compile_with({}, name)
    for result in (full.safety.to_dict(), model(name).safety, effective.safety):
        for key, value in raw.items():
            assert result[key] == value


def test_nested_overrides_preserve_peer_guards_and_the_model():
    profile = model()
    original = copy.deepcopy(profile.safety)
    tighter = {"safety_limits": {"motion": {"max_low_level_duration_sec": 0.5}}}
    effective = EffectiveBodyCompiler().compile(profile, BodyYaml(safety_overrides=tighter))
    assert profile.safety == original
    expected = original["safety_limits"]
    expected["motion"]["max_low_level_duration_sec"] = 0.5
    assert effective.safety["safety_limits"] == expected
    tighter["safety_limits"]["motion"].clear()
    assert effective.safety["safety_limits"] == expected


@pytest.mark.parametrize("value", [0.5, -0.02, True, "0.1", float("nan"), float("inf"), None, {}])
def test_deny_looser_or_invalid_nested_limit(value):
    with pytest.raises(ValueError, match="linear_x"):
        compile_with({"safety_limits": {"velocity_limits": {"linear_x": value}}})


@pytest.mark.parametrize(
    "patch",
    [
        {"safety_limits": {"motion": {"direct_cmd_vel_exposed": True}}},
        {"safety_limits": {"motion": {"stop_guard_required": False}}},
        {"safety_limits": {"motion": {"obstacle_check_required": 1}}},
        {"safety_limits": {"motion": False}},
        {"safety_limits": {"battery": {"nominal_voltage": 5}}},
        {"safety_level": "LOW"},
        {"environment": {"real_robot_execution_allowed": True}},
        {"environment": {"ambient_temp_min": -20}},
        {"environment": {"ambient_temp_min": 45}},
        {"collision_detection": {"threshold_distance": 0.1}},
        {"max_base_speed_mps": 0.4},
        {"max_base_speed_mps": False},
        {"max_speed_typo": 0.4},
    ],
)
def test_unknown_or_relaxing_changes_are_rejected(patch):
    with pytest.raises(ValueError, match="safety"):
        compile_with(patch)


@pytest.mark.parametrize("bounds", [{"lower": -4}, {"upper": 3}, {"upper": -1, "lower": 1}])
def test_joint_limits_must_get_narrower_and_remain_ordered(bounds):
    with pytest.raises(ValueError, match="left_hip_pitch_joint"):
        compile_with({"joint_soft_limits": {"left_hip_pitch_joint": bounds}}, "g1")


def test_joint_lower_bound_can_increase_without_losing_gain_or_upper():
    old = model("g1").safety["joint_soft_limits"]["left_hip_pitch_joint"]
    body = compile_with({"joint_soft_limits": {"left_hip_pitch_joint": {"lower": -1.5}}}, "g1")
    assert body.safety["joint_soft_limits"]["left_hip_pitch_joint"] == {**old, "lower": -1.5}


def test_instance_base_speed_applies_to_skill_checks_and_longitudinal_limit():
    check = SkillCompatibilityChecker().check_one
    skill = SkillManifest("drive", requires={"safety": {"max_base_speed_mps_at_least": 0.15}})
    assert check(skill, compile_with({})).status == "compatible"
    assert check(skill, compile_with({}, "realsense_d405")).status == "blocked"
    assert (
        check(skill, compile_with({"safety_limits": {"velocity_limits": {"linear_x": 0.1}}})).status
        == "blocked"
    )
    body = compile_with({"max_base_speed_mps": 0.1})
    assert body.safety["safety_limits"]["velocity_limits"]["linear_x"] == 0.1
    assert check(skill, body).status == "blocked"
    skill.degradation_policy = {"allow_lower_speed": True}
    assert check(skill, body).status == "degraded"
    assert check(skill, compile_with({}, "g1")).status == "blocked"


@pytest.fixture
def linked(tmp_path, monkeypatch):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    BodyInstanceService(workspace=tmp_path).create_or_init(robot="limo", name="cell", mode="single")
    return BodyResolver(workspace=tmp_path)


def test_direct_update_must_validate_before_commit_and_keep_tighter_instance_bound(linked):
    key = "safety_overrides.safety_limits.velocity_limits.linear_x"
    linked.update_body_yaml({key: 0.1})
    previous = linked.body_yaml_path.read_bytes()
    for value in (0.15, 0.3, float("nan")):
        with pytest.raises(ValueError, match="linear_x"):
            linked.update_body_yaml({key: value})
        assert linked.body_yaml_path.read_bytes() == previous


@pytest.mark.parametrize("extra", [[], ["--dry-run"]])
def test_invalid_mixed_cli_changes_leave_workspace_intact(linked, monkeypatch, extra, capsys):
    paths = [linked.body_yaml_path, linked.maintenance_log_path, linked.effective_body_path]
    before = [path.read_bytes() for path in paths]
    key = "safety_overrides.safety_limits.motion.stop_guard_required"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rosclaw",
            "body",
            "update-state",
            "--set",
            "runtime_state.health=ok",
            "--set",
            key + "=false",
            *extra,
        ],
    )
    assert main() == 1
    assert "stop_guard_required" in capsys.readouterr().out
    assert [path.read_bytes() for path in paths] == before


def test_limo_manual_and_summary_contain_effective_rules_without_inventing_limits(linked):
    import json

    linked.update_body_yaml({"safety_overrides.safety_limits.velocity_limits.linear_x": 0.08})
    body, _ = linked.refresh_all_artifacts()
    text = linked.embodiment_md_path.read_text()
    assert "min_battery_percent_for_motion: 30" not in text
    assert "max_joint_speed_scale: 0.5" not in text
    assert "linear_x: 0.08" in text and "stop_guard_required: true" in text
    assert "require_daemon_permit: true" in text and "mobile_base" in text
    assert "No workspace limits defined" not in text and "require_configured_map: true" in text
    summary = json.loads((linked.generated_dir / "safety.summary.json").read_text())
    assert summary["effective_body_hash"] == body.effective_body_hash
    assert summary["constraints"] == body.safety


def test_safety_summary_cannot_be_mistaken_for_a_live_clearance(linked):
    import json

    linked.update_body_yaml({"runtime_state.health": "nominal"})
    body, _ = linked.refresh_all_artifacts()
    for key in ("body.summary.json", "safety.summary.json"):
        summary = json.loads((linked.generated_dir / key).read_text())
        assert summary["safety_status"] == "unknown"
        assert summary["effective_body_hash"] == body.effective_body_hash


def test_capability_view_cannot_mint_approval_or_execution_modes(linked):
    linked.update_body_yaml({"capabilities.degraded": ["limo_navigate_to_pose"]})
    body, _ = linked.refresh_all_artifacts()
    assert "limo_navigate_to_pose" in body.capabilities["degraded"]
    text = linked.embodiment_md_path.read_text()
    assert "human_approval_required: false" not in text
    assert "allowed_mode:" not in text
    assert "max_risk:" not in text
    assert "limo_navigate_to_pose" in text and "limo_direct_cmd_vel" in text
    assert "rosclawd" in text


def test_agent_summary_keeps_all_forbidden_rules(linked):
    from rosclaw.body.agent_view import BodyAgentView

    linked.update_body_yaml({"forbidden_capabilities": [{"id": "extra_rule"}]})
    summary = BodyAgentView(workspace=linked.workspace).get_agent_summary()
    assert "extra_rule" in summary and "limo_direct_cmd_vel" in next(
        line for line in summary.splitlines() if line.startswith("Forbidden capabilities")
    )
