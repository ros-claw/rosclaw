"""Paired SIM setup must retain Body-specific defaults and reject unsafe arms."""

import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "coverage_experiments", ROOT / "integrations/ros_probe/acceptance/experiments.py"
)
experiments = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiments)


def test_profile_specific_baseline_and_body_are_preserved():
    waffle = SimpleNamespace(name="waffle", coverage_width_m=0.5, physical_radius_m=0.25)
    burger = SimpleNamespace(name="burger", coverage_width_m=0.3, physical_radius_m=0.15)
    before = dict(vars(burger))
    assert experiments.planning_parameters(waffle)["default_headland_width"] == 0.5
    assert experiments.planning_parameters(burger)["default_headland_width"] == 0.3
    experiments.planning_parameters(burger, "headland")
    assert vars(burger) == before
    with pytest.raises(ValueError, match="safe offline clearance"):
        experiments.planning_parameters(burger, "diagonal")
    with pytest.raises(ValueError, match="unknown"):
        experiments.planning_parameters(waffle, "arbitrary")


def test_seed_changes_only_sim_randomness_and_is_validated():
    old = ["gz", "sim", "-r", "-s", "--headless-rendering", "/evidence/world.sdf"]
    assert experiments.gazebo_arguments("/evidence/world.sdf") == old
    seeded = experiments.gazebo_arguments("/evidence/world.sdf", 100801)
    assert seeded == old[:-1] + ["--seed", "100801", old[-1]]
    for invalid in [True, -1, 2**31, 1.0, "1"]:
        with pytest.raises(ValueError, match="SIM seed"):
            experiments.gazebo_arguments("world.sdf", invalid)


def test_failed_journey_stops_owned_fixture_and_retains_failure(tmp_path, monkeypatch):
    runner = ROOT / "integrations/ros_probe/acceptance"
    monkeypatch.syspath_prepend(str(runner))
    spec = importlib.util.spec_from_file_location("coverage_pairs", runner / "paired_efficiency.py")
    pairs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pairs)
    (tmp_path / "protocol.json").write_text("{}")
    calls = []

    def fake_command(args, **kwargs):
        calls.append(args)
        return "owned-container"

    def fail_journey(*args):
        raise RuntimeError("injected incomplete journey")

    monkeypatch.setattr(pairs, "command", fake_command)
    monkeypatch.setattr(pairs, "wait_ready", lambda *args: None)
    monkeypatch.setattr(pairs, "journey", fail_journey)
    args = SimpleNamespace(
        profile="waffle",
        seed=100801,
        port_base=20191,
        domain_base=201,
        candidate="diagonal",
        image="test-image",
        mission_timeout=900,
        network_id="a" * 64,
    )
    result = pairs.run_arm(tmp_path, "candidate", args, 0, "test-digest", "test-commit")
    assert result["status"] == "FAIL"
    assert "incomplete journey" in result["failure"]
    assert any(call[:2] == ["docker", "stop"] for call in calls)
    assert not any(call[:2] == ["docker", "rm"] for call in calls)
    launched = next(call for call in calls if call[:2] == ["docker", "run"])
    assert launched[launched.index("--network") + 1] == args.network_id
    assert result["container_network_id"] == args.network_id
    assert (tmp_path / "candidate/container.log").read_text() == "owned-container\n"
    assert json.loads((tmp_path / "candidate/run-result.json").read_text()) == result
    assert (tmp_path / "candidate/protocol.json").read_text() == "{}"


def test_startup_ready_does_not_wait_for_task_generated_snapshot(tmp_path, monkeypatch):
    runner = ROOT / "integrations/ros_probe/acceptance"
    monkeypatch.syspath_prepend(str(runner))
    spec = importlib.util.spec_from_file_location(
        "coverage_pair_ready", runner / "paired_efficiency.py"
    )
    pairs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pairs)
    (tmp_path / "measured_map.json").write_text("{}")
    for name in ["nav2.log", "coverage_lifecycle.log"]:
        (tmp_path / name).write_text("Managed nodes are active")
    sample = {
        "captured_at": datetime.now(UTC).isoformat(),
        "observation_complete": True,
        "collision_count": 0,
        "cleaning_enabled": False,
    }
    monkeypatch.setattr(pairs, "command", lambda *args: "true")
    monkeypatch.setattr(pairs, "latest_completed_observation", lambda *args: sample)
    pairs.wait_ready(tmp_path, "mock-owned", timeout=1)
    assert not (tmp_path / "snapshot.json").exists()


def test_private_bridge_requires_disabled_peer_forwarding_and_masquerading(monkeypatch):
    runner = ROOT / "integrations/ros_probe/acceptance"
    monkeypatch.syspath_prepend(str(runner))
    spec = importlib.util.spec_from_file_location("private_pair", runner / "paired_efficiency.py")
    pairs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pairs)
    immutable_id = "a" * 64
    monkeypatch.setattr(pairs, "command", lambda _: f"bridge false false false {immutable_id}")
    assert pairs.isolated_network_id("waffle-sim") == immutable_id
    monkeypatch.setattr(pairs, "command", lambda _: f"bridge false true true {immutable_id}")
    with pytest.raises(ValueError, match="peer forwarding and masquerading disabled"):
        pairs.isolated_network_id("shared-bridge")


def test_rotation_latch_candidate_changes_no_speed_guard_or_planner_setting():
    for name, width in [("waffle", 0.5), ("burger", 0.3)]:
        profile = SimpleNamespace(name=name, coverage_width_m=width)
        before = dict(vars(profile))
        assert experiments.controller_parameters(profile, "baseline") == {}
        assert experiments.controller_parameters(profile, "perimeter_sequential") == {}
        assert experiments.controller_parameters(profile, "perimeter_stateless") == {
            "stateful": False
        }
        assert experiments.planning_parameters(
            profile, "perimeter_stateless"
        ) == experiments.planning_parameters(profile, "baseline")
        assert vars(profile) == before


def test_burger_combined_candidate_only_adds_screened_headland_to_stateless():
    profile = SimpleNamespace(name="burger", coverage_width_m=0.3)
    original = experiments.planning_parameters(profile, "perimeter_stateless")
    combined = experiments.planning_parameters(profile, "perimeter_stateless_headland")
    assert combined.pop("default_headland_width") == 0.35
    original.pop("default_headland_width")
    assert combined == original
    assert experiments.controller_parameters(profile, "perimeter_stateless_headland") == {
        "stateful": False
    }
    with pytest.raises(ValueError, match="only for Burger"):
        experiments.planning_parameters(
            SimpleNamespace(name="waffle", coverage_width_m=0.5), "perimeter_stateless_headland"
        )


OPEN_PRESETS = {
    "waffle": "perimeter_stateless_overlap_boundary_tracking_open_segments",
    "burger": "perimeter_stateless_clearance_boundary_tracking_open_segments",
}
ORIGINAL_SHA256 = "bccb78a1f06cea2a88dd86b028c0e2c7c167ac1ab3b0b799f87099b5181a2876"
BOUNDARY_SHA256 = "2f4d3fd0e3fcfa38f0f16fcd1000fdb1b2edd7f2399f404d2ea9fd74cca8b88b"


def open_protocol():
    return {
        "pilot_seeds": [112002],
        "open_boundary_requalification": {
            "selected_presets": OPEN_PRESETS,
            "repair_strategy": "existing_repair_with_precise_waypoint_bt",
            "source_commit": "a" * 40,
            "image_id": "sha256:" + "a" * 64,
            "candidate_boundary_strategy": "through_poses_tracking_inset_open_segments",
            "candidate_boundary_corner_inset_cells": 1,
            "candidate_boundary_segment_count": 2,
            "candidate_boundary_stage_budget_sec": 180,
            "candidate_boundary_waypoint_count": 9,
            "candidate_boundary_tracking_prune_radius_m": 0.1,
            "candidate_boundary_tracking_bt_original_sha256": ORIGINAL_SHA256,
            "candidate_boundary_tracking_bt_sha256": BOUNDARY_SHA256,
        },
    }


@pytest.mark.parametrize("name,width", [("waffle", 0.5), ("burger", 0.3)])
def test_open_segment_candidates_bind_planner_and_controller_to_known_profiles(name, width):
    profile = SimpleNamespace(name=name, coverage_width_m=width)
    preset = OPEN_PRESETS[name]
    expected = experiments.planning_parameters(profile)
    expected["default_headland_width"] = 0.50
    if name == "waffle":
        expected["operation_width"] = 0.35
    assert experiments.planning_parameters(profile, preset) == expected
    assert experiments.controller_parameters(profile, preset) == {"stateful": False}
    other_preset = next(value for key, value in OPEN_PRESETS.items() if key != name)
    with pytest.raises(ValueError, match="registered.*profile"):
        experiments.planning_parameters(profile, other_preset)


@pytest.mark.parametrize(
    "key,value",
    [
        ("candidate_boundary_segment_count", 2.0),
        ("candidate_boundary_corner_inset_cells", True),
        ("candidate_boundary_stage_budget_sec", 181),
        ("candidate_boundary_waypoint_count", 8),
        ("candidate_boundary_tracking_prune_radius_m", 0.11),
        ("candidate_boundary_tracking_bt_original_sha256", "A" * 64),
        ("repair_strategy", "pose_aware_robust_tracking_sequence"),
        ("selected_presets", {"waffle": OPEN_PRESETS["waffle"]}),
    ],
)
def test_open_segments_refuse_mutated_preregistration(key, value):
    protocol = open_protocol()
    protocol["open_boundary_requalification"][key] = value
    with pytest.raises(ValueError):
        experiments.open_boundary_registration(protocol, "waffle", OPEN_PRESETS["waffle"], 112002)


def test_open_boundary_evidence_requires_registered_seed_and_both_bt_hashes(monkeypatch, tmp_path):
    runner = ROOT / "integrations/ros_probe/acceptance"
    monkeypatch.syspath_prepend(str(runner))
    spec = importlib.util.spec_from_file_location(
        "coverage_boundary_experiments", runner / "experiments.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    protocol = open_protocol()
    preset = OPEN_PRESETS["waffle"]
    with pytest.raises(ValueError, match="seed"):
        module.open_boundary_registration(protocol, "waffle", preset, 112003)
    registration = module.open_boundary_registration(protocol, "waffle", preset, 112002)
    original = (ROOT / "tests/fixtures/ros_expert/nav2/installed-through-poses.xml").read_bytes()
    fields = module.prepare_open_boundary(
        tmp_path,
        original,
        {
            "FollowPath": {"lookahead_dist": 0.1},
            "general_goal_checker": {"xy_goal_tolerance": 0.025},
        },
        registration,
    )
    assert fields["boundary_tracking_bt_sha256"] == BOUNDARY_SHA256
    assert (tmp_path / "repair-through-poses.xml").is_file()
    assert module.boundary_executor_kwargs(
        {"profile": "waffle", "preset": preset, "seed": 112002, **fields},
        protocol,
    ) == {
        "boundary_pass": True,
        "boundary_strategy": "through_poses_tracking_inset_open_segments",
        "boundary_segment_count": 2,
        "boundary_tracking_bt_sha256": BOUNDARY_SHA256,
    }
    fields["boundary_tracking_bt_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="registration"):
        module.boundary_executor_kwargs(
            {"profile": "waffle", "preset": preset, "seed": 112002, **fields},
            protocol,
        )
    with pytest.raises(ValueError, match="installed"):
        module.prepare_open_boundary(tmp_path, original + b"\n", {}, registration)
    changed_goal = tmp_path / "changed-goal-tolerance"
    changed_goal.mkdir()
    with pytest.raises(ValueError, match="25 mm"):
        module.prepare_open_boundary(
            changed_goal,
            original,
            {
                "FollowPath": {"lookahead_dist": 0.1},
                "general_goal_checker": {"xy_goal_tolerance": 0.05},
            },
            registration,
        )


def test_pair_rejects_mismatched_registered_image_before_container_creation(monkeypatch, tmp_path):
    runner = ROOT / "integrations/ros_probe/acceptance"
    monkeypatch.syspath_prepend(str(runner))
    spec = importlib.util.spec_from_file_location(
        "open_boundary_pairs", runner / "paired_efficiency.py"
    )
    pairs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pairs)
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(open_protocol()))
    pair_path = tmp_path / "pair"
    commands = []

    def fake_command(args, **kwargs):
        commands.append(args[:2])
        return {
            ("git", "status"): "",
            ("git", "rev-parse"): "a" * 40,
            ("docker", "image"): "sha256:" + "b" * 64,
        }[tuple(args[:2])]

    monkeypatch.setattr(pairs, "command", fake_command)
    monkeypatch.setattr(pairs.signal, "signal", lambda *_: None)
    monkeypatch.setattr(
        pairs.sys,
        "argv",
        [
            "paired_efficiency.py",
            "--profile",
            "waffle",
            "--candidate",
            OPEN_PRESETS["waffle"],
            "--directory",
            str(pair_path),
            "--protocol",
            str(protocol_path),
            "--seed",
            "112002",
        ],
    )
    with pytest.raises(SystemExit) as stopped:
        pairs.main()
    assert stopped.value.code == 2
    assert commands == [["git", "status"], ["git", "rev-parse"], ["docker", "image"]]
    assert not pair_path.exists()


@pytest.mark.parametrize(
    "boundary",
    [
        None,
        {"status": "SKIPPED", "reason": "upstream main goal did not succeed"},
        {
            "status": "SUCCEEDED",
            "segment_count": 2,
            "waypoint_count": 9,
            "nav_goal_results": [{"status": 4}],
        },
        {
            "status": "SUCCEEDED",
            "segment_count": 2,
            "waypoint_count": 9,
            "nav_goal_results": [{"status": 4}, {"status": 4, "timed_out": True}],
        },
    ],
)
def test_open_boundary_pilot_requires_two_successful_goal_results(boundary):
    assert not experiments.completed_open_boundary(boundary)
    assert experiments.completed_open_boundary(
        {
            "status": "SUCCEEDED",
            "segment_count": 2,
            "waypoint_count": 9,
            "nav_goal_results": [{"status": 4}, {"status": 4}],
        }
    )


def open_tracking_protocol():
    protocol = open_protocol()
    protocol["open_boundary_requalification"].update(
        repair_strategy="pose_aware_robust_tracking_sequence",
        candidate_repair_tracking_prune_radius_m=0.1,
        candidate_repair_tracking_bt_sha256=BOUNDARY_SHA256,
        candidate_repair_shared_sequence_overhead=True,
    )
    return protocol


@pytest.mark.parametrize(
    "key,bad_value",
    [
        ("candidate_repair_tracking_prune_radius_m", True),
        ("candidate_repair_tracking_prune_radius_m", None),
        ("candidate_repair_tracking_bt_sha256", "f" * 63),
        ("candidate_repair_shared_sequence_overhead", 1),
        ("repair_strategy", "existing_repair_with_precise_waypoint_bt"),
    ],
)
def test_repair_tracking_parameters_refuse_unfrozen_or_legacy_metadata(key, bad_value):
    protocol = open_tracking_protocol()
    protocol["open_boundary_requalification"][key] = bad_value
    with pytest.raises(ValueError, match="repair tracking"):
        experiments.open_boundary_registration(protocol, "waffle", OPEN_PRESETS["waffle"], 112002)


def test_open_boundary_tracking_prepares_separate_bound_repair_source(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "integrations/ros_probe/acceptance"))
    protocol = open_tracking_protocol()
    preset = OPEN_PRESETS["waffle"]
    registration = experiments.open_boundary_registration(protocol, "waffle", preset, 112002)
    original = (ROOT / "tests/fixtures/ros_expert/nav2/installed-through-poses.xml").read_bytes()
    controller = {
        "FollowPath": {"lookahead_dist": 0.1},
        "general_goal_checker": {"xy_goal_tolerance": 0.025},
    }
    fields = experiments.prepare_open_boundary(tmp_path, original, controller, registration)
    experiment = {"profile": "waffle", "preset": preset, "seed": 112002, **fields}
    assert (tmp_path / "repair-tracking-through-poses.xml").read_bytes() == (
        tmp_path / "boundary-through-poses.xml"
    ).read_bytes()
    assert (tmp_path / "repair-through-poses.xml").read_bytes() != (
        tmp_path / "repair-tracking-through-poses.xml"
    ).read_bytes()
    runtime = experiments.boundary_executor_kwargs(experiment, protocol)
    assert runtime["repair_strategy"] == "pose_aware_robust_tracking_sequence"
    assert runtime["repair_tracking_bt_sha256"] == BOUNDARY_SHA256
    for field in (
        "repair_tracking_prune_radius_m",
        "repair_tracking_bt_sha256",
        "repair_shared_sequence_overhead",
    ):
        without = {key: value for key, value in experiment.items() if key != field}
        with pytest.raises(ValueError, match="registration"):
            experiments.boundary_executor_kwargs(without, protocol)
    with pytest.raises(ValueError, match="repair tracking"):
        experiments.boundary_executor_kwargs({**experiment, "preset": "baseline"}, open_protocol())
    registration["candidate_repair_tracking_bt_sha256"] = "f" * 64
    new_output = tmp_path / "new"
    new_output.mkdir()
    with pytest.raises(ValueError, match="repair tracking"):
        experiments.prepare_open_boundary(new_output, original, controller, registration)
