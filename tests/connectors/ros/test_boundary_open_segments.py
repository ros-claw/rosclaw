"""Original inset fixture, mounted tree, and bounded two-goal dispatch."""

import hashlib
import json
import os
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from rosclaw.connectors.ros.mission import executor as mission

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "tests/fixtures/ros_expert/nav2/installed-through-poses.xml"
STRATEGY = "through_poses_tracking_inset_open_segments"


@pytest.fixture
def prepared(tmp_path):
    prepare = runpy.run_path(
        str(ROOT / "integrations/ros_probe/acceptance/precise_through_poses_bt.py")
    )
    original = SOURCE.read_bytes()
    provenance = json.loads(SOURCE.with_suffix(".provenance.json").read_text())
    assert hashlib.sha256(original).hexdigest() == provenance["original_sha256"]
    report = prepare["prepare_boundary_tracking_through_poses_bt"](
        tmp_path,
        original,
        xy_goal_tolerance=0.025,
        controller_lookahead_m=0.1,
        tracking_radius_m=0.1,
    )
    return report["source_output_sha256"]


def make_executor(tmp_path, client, fresh, **changes):
    return mission.RosCoverageSimulationExecutor(
        **{
            "owner": "daemon_test",
            "client": client,
            "control": None,
            "witness": SimpleNamespace(fresh=fresh),
            "output": tmp_path / "actions",
            "body_id": "fixture",
            "body_snapshot_hash": "body",
            "grid": {"frame_id": "map", "resolution": 0.1},
            "recovery_centers": [(x / 10, y / 10) for x in range(-3, 4) for y in range(-3, 4)],
            "boundary_pass": True,
            "boundary_strategy": STRATEGY,
            "boundary_segment_count": 2,
            **changes,
        }
    )


def fresh():
    return {"x": 0.29, "y": 0.29, "cleaning_enabled": True, "lease_remaining_sec": 2.0}


@pytest.mark.parametrize("invalid", [None, True, 1, 3, 2.0, "2"])
def test_strategy_requires_exact_two_segment_registration(tmp_path, invalid):
    with pytest.raises(ValueError, match="exactly two"):
        make_executor(
            tmp_path,
            None,
            fresh,
            boundary_tracking_bt_sha256="a" * 64,
            boundary_segment_count=invalid,
        )


def test_strategy_requires_frozen_sha_and_existing_inset_grid(tmp_path):
    with pytest.raises(ValueError, match="SHA256"):
        make_executor(tmp_path, None, fresh)
    with pytest.raises(ValueError, match="grid resolution"):
        make_executor(
            tmp_path,
            None,
            fresh,
            boundary_tracking_bt_sha256="a" * 64,
            grid={"frame_id": "map", "resolution": False},
        )


def test_exact_inset_targets_dispatch_as_two_open_halves(tmp_path, monkeypatch, prepared):
    now = [100.0]
    calls = []

    def send_goal(**goal):
        calls.append(goal)
        now[0] += 70
        goal["on_result"](4, {"actual": len(calls)})

    monkeypatch.setattr(mission.time, "monotonic", lambda: now[0])
    executor = make_executor(
        tmp_path, SimpleNamespace(send_goal=send_goal), fresh, boundary_tracking_bt_sha256=prepared
    )
    result = executor._boundary({"status": 4}, "root", 300)
    assert [g["goal_id"] for g in calls] == ["root:boundary:0", "root:boundary:1"]
    for goal in calls:
        assert goal["action"] == "/navigate_through_poses"
        assert goal["action_type"] == "nav2_msgs/action/NavigateThroughPoses"
        assert goal["args"]["behavior_tree"] == "/evidence/boundary-through-poses.xml"
    segments = [
        [(p["pose"]["position"]["x"], p["pose"]["position"]["y"]) for p in g["args"]["poses"]]
        for g in calls
    ]
    assert segments == [
        [(0.2, 0.2), (0.3, 0), (0.2, -0.2), (0, -0.3), (-0.2, -0.2)],
        [(-0.2, -0.2), (-0.3, 0), (-0.2, 0.2), (0, 0.3), (0.2, 0.2)],
    ]
    assert result == {
        "status": "SUCCEEDED",
        "waypoint_count": 9,
        "segment_count": 2,
        "nav_goal_results": [
            {"status": 4, "result": {"actual": 1}},
            {"status": 4, "result": {"actual": 2}},
        ],
    }


@pytest.mark.parametrize(
    "fault", ["first_canceled", "first_aborted", "stage_expired", "changed_tree"]
)
def test_no_second_dispatch_after_previous_failure_or_changed_source(
    tmp_path, monkeypatch, prepared, fault
):
    now = [100.0]
    sends = []
    tree = tmp_path / "boundary-through-poses.xml"

    def send_goal(**goal):
        sends.append(goal["goal_id"])
        goal["on_result"]({"first_canceled": 5, "first_aborted": 6}.get(fault, 4), {})

    def observe():
        if sends:
            if fault == "changed_tree":
                tree.write_bytes(b"changed after the first segment")
            elif fault == "stage_expired":
                now[0] = 280.0
        return fresh()

    monkeypatch.setattr(mission.time, "monotonic", lambda: now[0])
    executor = make_executor(
        tmp_path,
        SimpleNamespace(send_goal=send_goal),
        observe,
        boundary_tracking_bt_sha256=prepared,
    )
    if fault == "changed_tree":
        with pytest.raises(RuntimeError, match="SHA256 mismatch"):
            executor._boundary({"status": 4}, "root", 300)
    else:
        result = executor._boundary({"status": 4}, "root", 300)
        assert result["status"] == "FAILED"
        assert len(result["nav_goal_results"]) == 1
        assert "coverage_ratio" not in result
    assert sends == ["root:boundary:0"]


def test_pending_first_segment_requires_cancel_ack_at_shared_deadline(
    tmp_path, monkeypatch, prepared
):
    now = [100.0]
    active = {}
    canceled = []

    def send_goal(**goal):
        active[goal["goal_id"]] = goal["on_result"]
        now[0] = 280.0

    def cancel_goal(goal_id):
        canceled.append(goal_id)
        active[goal_id](5, {"observed_cancel": True})

    monkeypatch.setattr(mission.time, "monotonic", lambda: now[0])
    client = SimpleNamespace(send_goal=send_goal, cancel_goal=cancel_goal)
    executor = make_executor(tmp_path, client, fresh, boundary_tracking_bt_sha256=prepared)
    result = executor._boundary({"status": 4}, "root", 700)
    assert list(active) == canceled == ["root:boundary:0"]
    assert result["status"] == "FAILED"
    assert result["nav_goal_results"] == [
        {
            "status": 5,
            "result": {"observed_cancel": True},
            "timed_out": True,
            "goal_timeout_sec": 180.0,
        }
    ]


def test_missing_legal_inset_corner_skips_before_dispatch(tmp_path, prepared):
    def unexpected_goal(**goal):
        pytest.fail(f"no goal authorized for missing corner: {goal['goal_id']}")

    client = SimpleNamespace(send_goal=unexpected_goal)
    executor = make_executor(tmp_path, client, fresh, boundary_tracking_bt_sha256=prepared)
    executor.boundary_centers = tuple(p for p in executor.boundary_centers if p != (0.2, 0.2))
    result = executor._boundary({"status": 4}, "root", float("inf"))
    assert result == {"status": "SKIPPED", "reason": "legal inset corners unavailable"}


@pytest.mark.parametrize("present", [False, True])
def test_admission_rejects_missing_or_redirected_behavior_tree(tmp_path, prepared, present):
    path = tmp_path / "boundary-through-poses.xml"
    redirected = path.rename(tmp_path / "redirected.xml")
    if present:
        path.symlink_to(redirected)
    with pytest.raises(RuntimeError, match="missing or redirected"):
        make_executor(tmp_path, None, fresh, boundary_tracking_bt_sha256=prepared)


def test_matching_bytes_at_redirected_behavior_tree_are_refused(tmp_path, prepared):
    executor = make_executor(tmp_path, None, fresh, boundary_tracking_bt_sha256=prepared)
    path = tmp_path / "boundary-through-poses.xml"
    redirected = path.rename(tmp_path / "redirected.xml")
    path.symlink_to(redirected)
    with pytest.raises(RuntimeError, match="missing or redirected"):
        executor._boundary({"status": 4}, "root", float("inf"))


def test_admission_rejects_redirected_behavior_tree_directory(tmp_path, prepared):
    owned = tmp_path / "owned"
    owned.mkdir()
    (tmp_path / "boundary-through-poses.xml").rename(owned / "boundary-through-poses.xml")
    redirected = tmp_path / "redirected"
    redirected.symlink_to(owned, target_is_directory=True)
    with pytest.raises(RuntimeError, match="missing or redirected"):
        make_executor(redirected, None, fresh, boundary_tracking_bt_sha256=prepared)


@pytest.mark.parametrize("size", [0, 128_001])
def test_admission_rejects_behavior_tree_size_outside_bound(tmp_path, monkeypatch, size):
    raw = b"x" * size
    (tmp_path / "boundary-through-poses.xml").write_bytes(raw)

    def unexpected_open(*args, **kwargs):
        pytest.fail("invalid-size behavior tree was opened")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", unexpected_open)
        patch.setattr(os, "open", unexpected_open)
        with pytest.raises(RuntimeError, match="size out of bounds"):
            make_executor(
                tmp_path, None, fresh, boundary_tracking_bt_sha256=hashlib.sha256(raw).hexdigest()
            )


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO creation requires POSIX")
def test_fifo_replacement_at_final_dispatch_open_does_not_block(tmp_path, monkeypatch, prepared):
    def unexpected_goal(**goal):
        pytest.fail(f"no goal authorized after tree replacement: {goal['goal_id']}")

    client = SimpleNamespace(send_goal=unexpected_goal)
    executor = make_executor(tmp_path, client, fresh, boundary_tracking_bt_sha256=prepared)
    path = tmp_path / "boundary-through-poses.xml"
    path_open, descriptor_open = Path.open, os.open
    final_check = False
    replaced = False

    def arm_final_check():
        nonlocal final_check
        final_check = True

    def replace_with_fifo():
        nonlocal replaced
        path.unlink()
        os.mkfifo(path)
        replaced = True

    def reject_blocking_open(candidate, *args, **kwargs):
        if final_check and candidate == path:
            replace_with_fifo()
            pytest.fail("ordinary file open would block on the replacement FIFO")
        return path_open(candidate, *args, **kwargs)

    def guarded_descriptor_open(name, flags, *args, **kwargs):
        if final_check and name == path.name and kwargs.get("dir_fd") is not None:
            replace_with_fifo()
            assert flags & os.O_NONBLOCK
            assert flags & os.O_NOFOLLOW
        return descriptor_open(name, flags, *args, **kwargs)

    monkeypatch.setattr(executor, "_check_navigation_supervision", arm_final_check)
    monkeypatch.setattr(Path, "open", reject_blocking_open)
    monkeypatch.setattr(os, "open", guarded_descriptor_open)
    with pytest.raises(RuntimeError, match="missing or redirected"):
        executor._boundary({"status": 4}, "root", float("inf"))
    assert replaced
    assert executor.goal_id is None
