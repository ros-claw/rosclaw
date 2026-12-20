"""The same body contract must survive the YAML, instance and skill paths."""

from __future__ import annotations

import pytest

from rosclaw.body.compatibility import SkillCompatibilityChecker
from rosclaw.body.compiler import EffectiveBodyCompiler
from rosclaw.body.resolver import BodyResolver
from rosclaw.body.schema import BodyYaml, EurdfProfile, SkillManifest
from rosclaw.body.service import BodyInstanceService
from rosclaw.provider.body_binder import ProviderBodyBinder
from rosclaw.runtime.eurdf_loader import EURDFLoader

CLASSES = {
    "crazyflie_2": "uav",
    "fetch_robot": "mobile_manipulator",
    "franka_panda": "manipulator",
    "g1": "humanoid",
    "limo": "mobile_base",
    "mock_mobile_base": "mobile_base",
    "skydio_x2": "uav",
    "unitree_go2": "quadruped",
    "ur5e": "manipulator",
}


def profile(robot):
    return EurdfProfile.from_robot_complete_profile(EURDFLoader().load(robot))


def instance(tmp_path, robot):
    BodyInstanceService(workspace=tmp_path).create_or_init(robot=robot, name="demo", mode="single")
    return BodyResolver(workspace=tmp_path).get_effective_body()


@pytest.mark.parametrize("robot", CLASSES)
def test_bundled_profiles_declare_their_kind(robot):
    raw = EURDFLoader().load(robot)
    model = EurdfProfile.from_robot_complete_profile(raw)
    assert raw.identity["robot_class"] == model.identity["robot_class"] == CLASSES[robot]
    if CLASSES[robot] in {"mobile_base", "uav"}:
        assert "joint_trajectory" not in str(model.provider_interfaces)


@pytest.mark.parametrize("robot,wrong", [("limo", "manipulator"), ("unitree-go2", "humanoid")])
def test_skill_match_checks_the_actual_machine_class(tmp_path, robot, wrong):
    body = instance(tmp_path, robot)
    check = SkillCompatibilityChecker().check_one
    rejected = check(SkillManifest("other", requires={"robot_class": wrong}), body)
    assert rejected.status == "blocked"
    assert "robot_class" in rejected.reason
    expected = CLASSES[robot.replace("-", "_")]
    assert (
        check(SkillManifest("own", requires={"robot_class": [expected]}), body).status
        == "compatible"
    )


def test_undeclared_interfaces_and_class_do_not_become_a_manipulator():
    raw = EURDFLoader().load("limo")
    raw.identity = {}
    raw.provider_interfaces = {}
    model = EurdfProfile.from_robot_complete_profile(raw)
    assert model.identity["robot_class"] == "generic"
    assert model.provider_interfaces == {}


def test_required_interface_cannot_become_available_without_evidence():
    model = profile("limo")
    model.provider_interfaces = {"command": {"required": ["navigate"], "optional": []}}
    body = EffectiveBodyCompiler().compile(model, BodyYaml())
    binder = ProviderBodyBinder(body)
    assert binder.diagnose().interfaces["navigate"]["status"] == "unknown"
    assert binder.diagnose().status == "blocked"
    assert binder.diagnose(available={"navigate"}).interfaces["navigate"]["status"] == "available"


def test_forbidden_motion_is_retained_in_the_compiled_limo_instance(tmp_path):
    body = instance(tmp_path, "limo")
    assert "limo_direct_cmd_vel" in body.capabilities["blocked"]
    assert {f["id"] for f in body.forbidden_capabilities} == {"limo_direct_cmd_vel"}
    assert "precision_grasp" not in body.capabilities["degraded"]
    assert "joint_trajectory" not in str(body.provider_interfaces)
    assert body.provider_interfaces["state"]["required"] == ["odometry"]
    assert body.provider_interfaces["command"]["required"] == ["move_base"]
    assert body.effective_body_hash == body.compute_hash()


def test_instance_cannot_undo_profile_prohibitions():
    model = profile("limo")
    model.forbidden_capabilities = [{"id": "restricted", "severity": "critical"}]
    instance_data = BodyYaml(
        capabilities={"enabled": ["restricted"], "degraded": ["restricted"]},
        forbidden_capabilities=[{"id": "different", "severity": "critical"}],
    )
    body = EffectiveBodyCompiler().compile(model, instance_data)
    assert {item["id"] for item in body.forbidden_capabilities} == {"restricted", "different"}
    assert {"restricted", "different"} <= set(body.capabilities["blocked"])
    assert "restricted" not in body.capabilities["enabled"] + body.capabilities["degraded"]


def test_optional_equipment_is_not_assumed_present(tmp_path):
    body = instance(tmp_path, "limo")
    require_camera = SkillManifest(
        "vision", requires={"sensors": {"all_of": [{"id": "depth_camera"}]}}
    )
    assert not body.sensors["depth_camera"]["installed"]
    assert body.sensors["depth_camera"]["status"] != "available"
    assert SkillCompatibilityChecker().check_one(require_camera, body).status == "blocked"


def test_missing_installation_overrides_available_status():
    body = EffectiveBodyCompiler().compile(
        profile("limo"),
        BodyYaml(
            installed_components={
                "sensors": {"odometry": {"installed": False, "status": "available"}}
            },
        ),
    )
    assert body.sensors["odometry"]["status"] != "available"
    req = SkillManifest("locate", requires={"sensors": {"all_of": [{"id": "odometry"}]}})
    assert SkillCompatibilityChecker().check_one(req, body).status == "blocked"


def test_capability_sets_never_overlap():
    body = EffectiveBodyCompiler().compile(
        profile("limo"),
        BodyYaml(
            capabilities={
                "enabled": ["inspect", "bad"],
                "degraded": ["inspect", "bad"],
                "disabled": ["bad"],
            },
        ),
    )
    caps = body.capabilities
    assert "inspect" in caps["degraded"] and "bad" in caps["blocked"]
    assert set(caps["enabled"]).isdisjoint(caps["degraded"] + caps["blocked"])
    assert set(caps["degraded"]).isdisjoint(caps["blocked"])


def test_declared_forbidden_rules_from_both_locations_survive_roundtrip():
    raw = EURDFLoader().load("limo")
    raw.capability.skill_registry = {"forbidden_capabilities": [{"id": "external"}]}
    model = EurdfProfile.from_robot_complete_profile(raw)
    assert {item["id"] for item in model.forbidden_capabilities} == {
        "limo_direct_cmd_vel",
        "external",
    }
    assert raw.to_dict()["capability"]["forbidden_capabilities"][0]["id"] == "limo_direct_cmd_vel"
    assert raw.to_dict()["provider_interfaces"] == model.provider_interfaces


def test_duplicate_optional_interface_cannot_weaken_required_interface():
    model = profile("limo")
    model.provider_interfaces = {
        "state": {"required": ["unknown"]},
        "sensor": {"optional": ["unknown"]},
    }
    binder = ProviderBodyBinder(EffectiveBodyCompiler().compile(model, BodyYaml()))
    assert binder.diagnose(available=set()).status == "blocked"


def test_runtime_cannot_enable_absent_equipment(tmp_path):
    body = instance(tmp_path, "limo")
    body.provider_interfaces = {"sensor": {"required": ["depth_camera"]}}
    report = ProviderBodyBinder(body).diagnose(available={"depth_camera"})
    assert report.status == "blocked"


def test_no_interface_or_device_info_is_unknown():
    model = profile("limo")
    model.sensors = []
    model.actuators = []
    model.provider_interfaces = {}
    binder = ProviderBodyBinder(EffectiveBodyCompiler().compile(model, BodyYaml()))
    assert binder.diagnose().status == "unknown"


def test_model_optional_sensors_require_explicit_installation():
    model = profile("limo")
    raw = EffectiveBodyCompiler().compile(model, BodyYaml())
    assert raw.sensors["depth_camera"]["installed"] is False
    custom = BodyYaml(
        installed_components={
            "sensors": {"depth_camera": {"installed": True, "status": "available"}}
        }
    )
    present = EffectiveBodyCompiler().compile(model, custom)
    assert present.sensors["depth_camera"]["status"] == "available"
    assert "installed" not in next(s for s in model.sensors if s["name"] == "depth_camera")


@pytest.mark.parametrize(
    "kind,old,current",
    [
        ("sensors", "head_rgb_camera", "head_camera"),
        ("actuators", "right_arm_actuator_group", "right_arm"),
    ],
)
def test_existing_component_fault_aliases_cannot_be_silently_lost(kind, old, current):
    model = profile("g1")
    data = {old: {"status": "unavailable"}, current: {"status": "available"}}
    body = EffectiveBodyCompiler().compile(model, BodyYaml(installed_components={kind: data}))
    assert getattr(body, kind)[current]["status"] == "unavailable"
    assert old not in getattr(body, kind)
    data[old], data[current] = data[current], data[old]
    body = EffectiveBodyCompiler().compile(model, BodyYaml(installed_components={kind: data}))
    assert getattr(body, kind)[current]["status"] == "unavailable"
