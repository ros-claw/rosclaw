"""Boundary coordination cannot invent legal targets or grant predicted credit."""

import copy
import time
from types import SimpleNamespace

import pytest

from rosclaw.connectors.ros.mission.boundary_pass import rectangular_boundary_targets


def _coverage_executor(tmp_path, client, fresh, strategy="through_poses"):
    from rosclaw.connectors.ros.mission.executor import RosCoverageSimulationExecutor

    return RosCoverageSimulationExecutor(
        owner="daemon_test",
        client=client,
        control=None,
        witness=SimpleNamespace(fresh=fresh),
        output=tmp_path,
        body_id="fixture",
        body_snapshot_hash="body",
        grid={"frame_id": "map"},
        recovery_centers=[(-1, -1), (-1, 1), (1, -1), (1, 1), (0, -1), (0, 1), (-1, 0), (1, 0)],
        boundary_pass=True,
        boundary_strategy=strategy,
    )


def _leased_pose():
    return {"x": 1, "y": 1, "cleaning_enabled": True, "lease_remaining_sec": 2.0}


def test_ring_uses_existing_corners_closes_and_starts_near_observed_pose():
    centers = [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0), (0.0, 0.0)]
    current = {"x": 0.8, "y": 0.9}
    before = copy.deepcopy((centers, current))
    targets = rectangular_boundary_targets(centers, current)
    assert len(targets) == 5
    assert (targets[0]["x"], targets[0]["y"]) == (1.0, 1.0)
    assert targets[0] == targets[-1]
    assert all((p["x"], p["y"]) in centers for p in targets)
    assert (centers, current) == before


def test_missing_corner_or_degenerate_map_produces_no_boundary_action():
    assert rectangular_boundary_targets([(-1, -1), (-1, 1), (1, -1)], {"x": 0, "y": 0}) == ()
    assert rectangular_boundary_targets([(0, 0), (0, 1)], {"x": 0, "y": 0}) == ()
    assert rectangular_boundary_targets([], {"x": 0, "y": 0}) == ()
    with pytest.raises(ValueError, match="finite"):
        rectangular_boundary_targets([(float("nan"), 0), (1, 1)], {"x": 0, "y": 0})


@pytest.mark.parametrize("nav_status, expected", [(4, "SUCCEEDED"), (6, "FAILED")])
def test_boundary_dispatch_is_daemon_owned_bounded_and_never_grants_credit(
    tmp_path, nav_status, expected
):
    from types import SimpleNamespace

    from rosclaw.connectors.ros.mission.executor import RosCoverageSimulationExecutor

    witness = SimpleNamespace(fresh=lambda: {"x": 0.9, "y": 0.9})
    executor = RosCoverageSimulationExecutor(
        owner="daemon_test",
        client=None,
        control=None,
        witness=witness,
        output=tmp_path,
        body_id="fixture",
        body_snapshot_hash="body",
        grid={"frame_id": "map"},
        recovery_centers=[(-1, -1), (-1, 1), (1, -1), (1, 1)],
        boundary_pass=True,
    )
    calls = []
    executor._run_goal = lambda *args, **kwargs: (
        calls.append((args, kwargs)) or {"status": nav_status}
    )
    result = executor._boundary({"status": 4}, "root", 123)
    assert result["status"] == expected
    args, kwargs = calls[0]
    assert args[:2] == ("/navigate_through_poses", "nav2_msgs/action/NavigateThroughPoses")
    assert args[3:] == ("root:boundary", 123)
    assert kwargs == {"goal_timeout_sec": 180, "stage": "BOUNDARY_PASS", "stage_deadline": 123}
    assert len(args[2]["poses"]) == result["waypoint_count"] == 5
    assert "coverage_ratio" not in result
    assert executor._boundary({"status": 6}, "root", 123)["status"] == "SKIPPED"
    assert len(calls) == 1
    executor.boundary_pass = False
    assert executor._boundary({"status": 4}, "root", 123)["status"] == "DISABLED"
    assert len(calls) == 1


def test_midpoints_remain_existing_legal_centers_and_require_every_edge():
    centers = [(-1, -1), (-1, 1), (1, -1), (1, 1), (0, -1), (0, 1), (-1, 0), (1, 0)]
    targets = rectangular_boundary_targets(centers, {"x": 1, "y": 1}, edge_midpoints=True)
    assert len(targets) == 9
    assert targets[0] == targets[-1]
    assert all((p["x"], p["y"]) in centers for p in targets)
    assert rectangular_boundary_targets(centers[:-1], {"x": 0, "y": 0}, edge_midpoints=True) == ()


@pytest.mark.parametrize("failure", [False, True, "budget"])
def test_sequential_boundary_audits_each_goal_and_stops_on_failure_or_budget(
    tmp_path, monkeypatch, failure
):
    from types import SimpleNamespace

    from rosclaw.connectors.ros.mission import executor as module

    executor = module.RosCoverageSimulationExecutor(
        owner="daemon_test",
        client=None,
        control=None,
        witness=SimpleNamespace(fresh=lambda: {"x": 1, "y": 1}),
        output=tmp_path,
        body_id="fixture",
        body_snapshot_hash="body",
        grid={"frame_id": "map"},
        recovery_centers=[(-1, -1), (-1, 1), (1, -1), (1, 1), (0, -1), (0, 1), (-1, 0), (1, 0)],
        boundary_pass=True,
        boundary_strategy="sequential",
    )
    calls = []
    executor._run_goal = lambda *args, **kwargs: (
        calls.append((args, kwargs)) or {"status": 6 if failure is True else 4}
    )
    if failure == "budget":
        process_clock = time.monotonic
        stamps = iter([0, 0, 181])
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: next(stamps)))
        assert time.monotonic is process_clock
    result = executor._boundary({"status": 4}, "root", 1000)
    assert result["status"] == ("FAILED" if failure else "SUCCEEDED")
    assert result["waypoint_count"] == 9
    assert len(calls) == (1 if failure else 9)
    for index, (args, kwargs) in enumerate(calls):
        assert args[:2] == ("/navigate_to_pose", "nav2_msgs/action/NavigateToPose")
        assert args[3:] == (f"root:boundary:{index}", 1000)
        assert kwargs["stage"] == "BOUNDARY_PASS"
        assert 0 < kwargs["goal_timeout_sec"] <= 45
    assert len({kwargs["stage_deadline"] for _, kwargs in calls}) == 1
    assert "coverage_ratio" not in result


@pytest.mark.parametrize("strategy", ["through_poses", "sequential"])
def test_boundary_cannot_dispatch_after_witness_uses_remaining_action_time(
    tmp_path, monkeypatch, strategy
):
    from types import SimpleNamespace

    from rosclaw.connectors.ros.mission import executor as module

    now = 10.0
    sent = []

    def fresh():
        nonlocal now
        now += 1.0
        return {"x": 1, "y": 1, "cleaning_enabled": True, "lease_remaining_sec": 2.0}

    def send_goal(**kwargs):
        sent.append(kwargs["goal_id"])
        kwargs["on_result"](4, {})

    monkeypatch.setattr(module.time, "monotonic", lambda: now)
    executor = module.RosCoverageSimulationExecutor(
        owner="daemon_test",
        client=SimpleNamespace(send_goal=send_goal),
        control=None,
        witness=SimpleNamespace(fresh=fresh),
        output=tmp_path,
        body_id="fixture",
        body_snapshot_hash="body",
        grid={"frame_id": "map"},
        recovery_centers=[(-1, -1), (-1, 1), (1, -1), (1, 1), (0, -1), (0, 1), (-1, 0), (1, 0)],
        boundary_pass=True,
        boundary_strategy=strategy,
    )

    with pytest.raises(RuntimeError, match="stopped before dispatch"):
        executor._boundary({"status": 4}, "root", 12.0)

    assert now == 12.0
    assert sent == []
    assert executor.goal_id is None


def test_sequential_preflight_cannot_extend_the_shared_stage(tmp_path, monkeypatch):
    from rosclaw.connectors.ros.mission import executor as module

    now = 100.0
    sent = []

    def fresh():
        nonlocal now
        if len(sent) == 1:
            now = 280.0
        return _leased_pose()

    def send(**kwargs):
        nonlocal now
        sent.append(kwargs["goal_id"])
        if len(sent) == 1:
            now = 130.0
        kwargs["on_result"](4, {"observed": True})

    monkeypatch.setattr(module.time, "monotonic", lambda: now)
    executor = _coverage_executor(tmp_path, SimpleNamespace(send_goal=send), fresh, "sequential")

    result = executor._boundary({"status": 4}, "root", 999)

    assert sent == ["root:boundary:0"]
    assert result["status"] == "FAILED"
    assert result["reason"] == "boundary stage budget exhausted"
    assert [goal["status"] for goal in result["nav_goal_results"]] == [4]
    assert "coverage_ratio" not in result


@pytest.mark.parametrize("parent_deadline", [130.0, 999.0])
def test_late_terminal_result_is_not_boundary_success(tmp_path, monkeypatch, parent_deadline):
    from rosclaw.connectors.ros.mission import executor as module

    now = 100.0
    cancelled = []

    def send(**kwargs):
        nonlocal now
        now = min(parent_deadline, 280.0)
        kwargs["on_result"](4, {"observed": True})

    monkeypatch.setattr(module.time, "monotonic", lambda: now)
    client = SimpleNamespace(send_goal=send, cancel_goal=cancelled.append)
    executor = _coverage_executor(tmp_path, client, _leased_pose)
    if parent_deadline == 130.0:
        with pytest.raises(RuntimeError, match="timed out"):
            executor._boundary({"status": 4}, "root", parent_deadline)
    else:
        result = executor._boundary({"status": 4}, "root", parent_deadline)
        assert result["status"] == "FAILED"
        assert result["nav_goal_result"]["status"] == 4  # Preserve the late terminal reply.
        assert result["nav_goal_result"]["timed_out"] is True
    assert cancelled == []  # The goal has already returned a terminal result.


def test_pending_boundary_cancels_at_the_stage_deadline(tmp_path, monkeypatch):
    from rosclaw.connectors.ros.mission import executor as module

    now = 100.0
    callback = None
    cancelled = []

    def fresh():
        nonlocal now
        if callback is not None:
            now += 0.25
        return _leased_pose()

    def send(**kwargs):
        nonlocal callback, now
        callback = kwargs["on_result"]
        now = 280.0

    def cancel(goal_id):
        cancelled.append((goal_id, now))
        callback(5, {})

    monkeypatch.setattr(module.time, "monotonic", lambda: now)
    executor = _coverage_executor(
        tmp_path, SimpleNamespace(send_goal=send, cancel_goal=cancel), fresh
    )

    result = executor._boundary({"status": 4}, "root", 999)

    assert cancelled == [("root:boundary", 280.0)]
    assert result["status"] == "FAILED"
    assert result["nav_goal_result"]["status"] == 5
    assert result["nav_goal_result"]["timed_out"] is True
