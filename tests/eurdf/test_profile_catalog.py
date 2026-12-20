"""All public ways of reading a Body model must agree on a single profile."""

from importlib import import_module

import pytest

from rosclaw.body.schema import EurdfProfile
from rosclaw.runtime.eurdf_loader import EURDFLoader, RobotRegistry

COMPAT = (
    "franka_panda",
    "fetch_robot",
    "unitree_go2",
    "realsense_d405",
    "realsense_d435i",
    "realsense_dual",
)


@pytest.mark.parametrize("name", COMPAT)
def test_exported_constant_matches_the_full_catalog(name, tmp_path):
    module = import_module("rosclaw.eurdf_zoo.profiles." + name)
    py = getattr(module, name.upper() + "_PROFILE")
    profile = EURDFLoader().load(name)
    assert py == profile == RobotRegistry(EURDFLoader(tmp_path)).get(name)
    for part in ("embodiment", "safety", "capability", "simulation", "semantic", "benchmark"):
        assert getattr(module, part.upper()) == getattr(profile, part)
    if name.startswith("realsense_"):
        model = EurdfProfile.from_robot_complete_profile(profile)
        assert model.identity["robot_class"] == "perception_only_camera"
        assert not model.actuators and "command" not in model.provider_interfaces
        assert model.safety["environment"]["real_robot_execution_allowed"] is False
        assert model.forbidden_capabilities


@pytest.mark.parametrize("name", ["franka_panda", "ur5e", "g1", "crazyflie_2"])
def test_every_subprofile_identifies_the_same_robot(name):
    profile = EURDFLoader().load(name)
    for part in ("embodiment", "safety", "capability", "simulation", "semantic", "benchmark"):
        assert getattr(profile, part).robot_id == profile.robot_id


@pytest.mark.parametrize(
    "alias,name",
    [
        ("franka_emika_panda", "franka_panda"),
        ("unitree_g1", "g1"),
        ("crazyflie_2_1", "crazyflie_2"),
        ("d405", "realsense_d405"),
        ("d435i", "realsense_d435i"),
        ("dual", "realsense_dual"),
        ("unitree-go2", "unitree_go2"),
        ("sim_ur5e", "ur5e"),
    ],
)
def test_request_order_does_not_change_the_profile(alias, name):
    registry = RobotRegistry()
    assert alias in registry.list_available()
    assert registry.inspect(alias) == EURDFLoader().load(name).to_dict()
    assert registry.zoo_id(alias) == name
    assert registry.validate(alias)["valid"]
    assert registry.get(alias) is registry.get(name)


def test_custom_catalog_fallback_does_not_share_mutable_state(tmp_path):
    registries = [RobotRegistry(EURDFLoader(tmp_path)) for _ in range(2)]
    first = registries[0].get("franka_panda")
    second = registries[1].get("franka_panda")
    assert first.safety.joint_soft_limits is not second.safety.joint_soft_limits
    assert (
        second.safety.joint_soft_limits
        == EURDFLoader().load("franka_panda").safety.joint_soft_limits
    )


def test_incomplete_custom_profile_does_not_select_bundled_asset(tmp_path):
    (tmp_path / "unitree_go2").mkdir()
    assert RobotRegistry(EURDFLoader(tmp_path)).get("unitree_go2") is None


def test_direct_loader_and_registry_restrict_ids_to_one_model_directory(tmp_path):
    catalog = tmp_path / "zoo"
    catalog.mkdir()
    outside = tmp_path / "not-a-member"
    outside.mkdir()
    for f in EURDFLoader.REQUIRED_FILES:
        (outside / f).write_text(
            "robot_id: outside\nname: Outside\nvendor: me\ndof: 0\nlinks: []\njoints: []"
        )
    (catalog / "linked").symlink_to(outside)
    loader = EURDFLoader(catalog)
    for name in ("../not-a-member", str(outside), "linked"):
        assert not loader.validate(name)["valid"]
        assert RobotRegistry(loader).get(name) is None
        with pytest.raises(FileNotFoundError):
            loader.load(name)
    assert loader.list_robots() == []


def test_installed_profile_assets_take_priority_over_checkout_layout(tmp_path, monkeypatch):
    import rosclaw.runtime.eurdf_loader as loader

    (tmp_path / "e-urdf-zoo").mkdir()
    packaged = tmp_path / "wheel-data"
    packaged.mkdir()
    monkeypatch.setattr(loader, "__file__", str(tmp_path / "src/rosclaw/runtime/eurdf_loader.py"))
    monkeypatch.setattr(loader, "_packaged_zoo_path", lambda: packaged)
    assert EURDFLoader().zoo_path == packaged


def test_profile_catalog_is_not_populated_from_shared_python_objects():
    first = RobotRegistry()
    other = RobotRegistry()
    assert first.get("realsense-d405") is not other.get("realsense-d405")


@pytest.mark.parametrize(
    "file", ["safety.yaml", "semantic.yaml", "capabilities.yaml", "benchmark.yaml"]
)
def test_explicit_identity_in_subprofile_must_match(tmp_path, file):
    directory = tmp_path / "cell"
    directory.mkdir()
    for f in EURDFLoader.REQUIRED_FILES:
        (directory / f).write_text(
            "robot_id: cell\nname: Cell\nvendor: me\ndof: 0\nlinks: []\njoints: []"
        )
    (directory / file).write_text("robot_id: another_model\n")
    loader = EURDFLoader(tmp_path)
    assert not loader.validate("cell")["valid"]
    with pytest.raises(ValueError, match=file):
        loader.load("cell")
