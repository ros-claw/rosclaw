"""Explicit repair tracking predictions/BTs never grant physical coverage."""

import importlib
from pathlib import Path

import pytest

from rosclaw.connectors.ros.mission import repair_optimizer


@pytest.fixture
def fixture_modules(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "integrations/ros_probe/acceptance")
    )
    return importlib.import_module("precise_through_poses_bt"), importlib.import_module(
        "experiments"
    )


def test_one_action_overhead_is_shared_only_by_explicit_continuous_candidate():
    grid = {
        "width": 3,
        "height": 1,
        "resolution": 0.1,
        "origin": [0, 0],
        "accessible_cells": [0, 1, 2],
        "cleaning_polygon": [[-0.04, -0.04], [0.04, -0.04], [0.04, 0.04], [-0.04, 0.04]],
    }
    args = (
        grid,
        [(0.05, 0.05), (0.15, 0.05), (0.25, 0.05)],
        {1, 2},
        {"x": 0.05, "y": 0.05, "yaw": 0.0},
    )
    legacy = repair_optimizer.rank_repair_poses(*args, goal_overhead_sec=10)
    candidate = repair_optimizer.rank_repair_poses(
        *args, goal_overhead_sec=10, shared_sequence_overhead=True
    )
    assert legacy.status == candidate.status == "READY"
    assert len(legacy.poses) == 1 and len(candidate.poses) == 2
    assert (
        candidate.cost_model == "STATIC_LEGAL_CENTER_GRID_SHARED_SEQUENCE_OVERHEAD_PREDICTION_ONLY"
    )
    assert legacy.cost_model == "STATIC_LEGAL_CENTER_GRID_PREDICTION_ONLY"
    assert candidate.predicted_dispatch_cost_sec == pytest.approx(11.0)
    assert legacy.predicted_dispatch_cost_sec is None
    assert {c for p in candidate.poses for c in p.predicted_new_cells} == {1, 2}


def test_separate_repair_checkpoint_bt_preserves_global_precise_and_boundary_bytes(
    fixture_modules, tmp_path
):
    bt, _ = fixture_modules
    original = (
        Path(__file__).resolve().parents[3]
        / "tests/fixtures/ros_expert/nav2/installed-through-poses.xml"
    ).read_bytes()
    bt.prepare_precise_through_poses_bt(tmp_path, original, xy_goal_tolerance=0.025)
    bt.prepare_boundary_tracking_through_poses_bt(
        tmp_path,
        original,
        xy_goal_tolerance=0.025,
        controller_lookahead_m=0.1,
        tracking_radius_m=0.1,
    )
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    report = bt.prepare_repair_tracking_through_poses_bt(
        tmp_path,
        original,
        xy_goal_tolerance=0.025,
        controller_lookahead_m=0.1,
        tracking_radius_m=0.1,
    )
    assert all((tmp_path / name).read_bytes() == raw for name, raw in before.items())
    assert (tmp_path / "repair-tracking-through-poses.xml").read_bytes() == before[
        "boundary-through-poses.xml"
    ]
    assert report["scope"] == "REPAIR_INTERMEDIATE_CHECKPOINTS_ONLY"
    assert report["unchanged_final_goal_xy_tolerance_m"] == 0.025
    assert report["global_precise_repair_bt_changed"] is False
    assert report["actual_waypoint_reached"] == "NOT_MEASURED"


@pytest.mark.parametrize("value", [None, 1, 0, "true", 0.1])
def test_shared_overhead_requires_boolean(value):
    with pytest.raises(ValueError, match="boolean"):
        repair_optimizer.rank_repair_poses({}, [], [], {}, shared_sequence_overhead=value)
