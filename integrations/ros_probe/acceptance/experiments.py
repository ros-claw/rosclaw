"""Predeclared SIM planning candidates; predictions grant no execution credit."""

import hashlib
import math
import re

OPEN_BOUNDARY_PRESETS = {
    "waffle": "perimeter_stateless_overlap_boundary_tracking_open_segments",
    "burger": "perimeter_stateless_clearance_boundary_tracking_open_segments",
}
COVERAGE_PRESETS = (
    "baseline",
    "diagonal",
    "headland",
    "perimeter",
    "perimeter_sequential",
    "perimeter_stateless",
    "perimeter_stateless_headland",
    *OPEN_BOUNDARY_PRESETS.values(),
)
_OPEN_BOUNDARY_FIELDS = {
    "boundary_strategy": "through_poses_tracking_inset_open_segments",
    "boundary_corner_inset_cells": 1,
    "boundary_segment_count": 2,
    "boundary_stage_budget_sec": 180,
    "boundary_waypoint_count": 9,
    "boundary_tracking_prune_radius_m": 0.1,
}
_BOUNDARY_HASH_FIELDS = (
    "boundary_tracking_bt_original_sha256",
    "boundary_tracking_bt_sha256",
)
_REPAIR_STRATEGY = "existing_repair_with_precise_waypoint_bt"
TRACKING_REPAIR_STRATEGY = "pose_aware_robust_tracking_sequence"
_TRACKING_REPAIR_FIELDS = {
    "repair_tracking_prune_radius_m": 0.1,
    "repair_shared_sequence_overhead": True,
}
_TRACKING_REPAIR_HASH = "repair_tracking_bt_sha256"
_ROS_GOAL_SUCCEEDED = 4  # action_msgs/msg/GoalStatus.STATUS_SUCCEEDED


def planning_parameters(profile, preset="baseline"):
    """Keep Body dimensions and original profile-specific baseline unchanged."""
    params = {
        "default_headland_width": profile.coverage_width_m,
        "default_swath_angle_type": "SET_ANGLE",
        "default_swath_angle": 0.0,
        "default_route_type": "BOUSTROPHEDON",
    }
    if preset == "diagonal":
        if profile.name != "waffle":
            raise ValueError("diagonal candidate lacks safe offline clearance for this profile")
        params["default_swath_angle"] = math.pi / 4
    elif preset == "headland":
        # Offline-screened known fixtures, not a claim of generic Body adaptation.
        params["default_headland_width"] = {"waffle": 0.45, "burger": 0.35}[profile.name]
    elif preset == "perimeter_stateless_headland":
        # Burger's baseline planned turns have only24mm conservative clearance;
        # use the already screened35cm headland without changing any controller guard.
        if profile.name != "burger":
            raise ValueError("safe-headland combination is preregistered only for Burger")
        params["default_headland_width"] = 0.35
    elif preset in OPEN_BOUNDARY_PRESETS.values():
        if OPEN_BOUNDARY_PRESETS.get(profile.name) != preset:
            raise ValueError("open boundary candidate requires its registered known profile")
        params["default_headland_width"] = 0.50
        if profile.name == "waffle":
            params["operation_width"] = 0.35
    elif preset not in ("baseline", "perimeter", "perimeter_sequential", "perimeter_stateless"):
        raise ValueError("unknown predeclared coverage preset")
    return params


def controller_parameters(profile, preset="baseline"):
    """Only goal-rotation statefulness differs; speed/stop guards stay original."""
    planning_parameters(profile, preset)
    return (
        {"stateful": False}
        if preset
        in ("perimeter_stateless", "perimeter_stateless_headland", *OPEN_BOUNDARY_PRESETS.values())
        else {}
    )


def validate_seed(seed):
    if seed is not None and (type(seed) is not int or not 0 <= seed <= 2**31 - 1):
        raise ValueError("SIM seed must be an integer from 0 through 2147483647")
    return seed


def open_boundary_registration(protocol, profile, preset, seed):
    """Require a separate pilot freeze for the explicit boundary and repair recipe."""
    if preset not in OPEN_BOUNDARY_PRESETS.values() or OPEN_BOUNDARY_PRESETS.get(profile) != preset:
        raise ValueError("open boundary registration requires its known SIM profile and preset")
    seeds = protocol.get("pilot_seeds") if isinstance(protocol, dict) else None
    if (
        validate_seed(seed) is None
        or not isinstance(seeds, list)
        or any(type(registered) is not int for registered in seeds)
        or seed not in seeds
    ):
        raise ValueError("open boundary seed must be preregistered for the pilot")
    freeze = protocol.get("open_boundary_requalification")
    if (
        not isinstance(freeze, dict)
        or freeze.get("selected_presets") != OPEN_BOUNDARY_PRESETS
        or freeze.get("repair_strategy") not in (_REPAIR_STRATEGY, TRACKING_REPAIR_STRATEGY)
    ):
        raise ValueError(
            "open boundary registration requires both known presets and bounded repair"
        )
    for field, expected in _OPEN_BOUNDARY_FIELDS.items():
        observed = freeze.get(f"candidate_{field}")
        if type(observed) is not type(expected) or observed != expected:
            raise ValueError(f"open boundary registration requires {field}={expected}")
    for field, pattern in {
        "source_commit": r"[a-f0-9]{40}",
        "image_id": r"sha256:[a-f0-9]{64}",
        **{f"candidate_{field}": r"[a-f0-9]{64}" for field in _BOUNDARY_HASH_FIELDS},
    }.items():
        value = freeze.get(field)
        if not isinstance(value, str) or not re.fullmatch(pattern, value):
            raise ValueError(f"open boundary registration requires the frozen {field}")
    if freeze["repair_strategy"] == TRACKING_REPAIR_STRATEGY:
        for field, expected in _TRACKING_REPAIR_FIELDS.items():
            observed = freeze.get(f"candidate_{field}")
            if type(observed) is not type(expected) or observed != expected:
                raise ValueError(f"repair tracking registration requires {field}={expected}")
        digest = freeze.get(f"candidate_{_TRACKING_REPAIR_HASH}")
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("repair tracking registration requires its frozen BT SHA256")
    elif any(
        f"candidate_{field}" in freeze
        for field in (*_TRACKING_REPAIR_FIELDS, _TRACKING_REPAIR_HASH)
    ):
        raise ValueError("repair tracking metadata requires its explicit strategy")
    return freeze


def prepare_open_boundary(output, original, controller, registration):
    from precise_through_poses_bt import (
        prepare_boundary_tracking_through_poses_bt,
        prepare_precise_through_poses_bt,
        prepare_repair_tracking_through_poses_bt,
    )

    original_sha256 = hashlib.sha256(original).hexdigest()
    if original_sha256 != registration["candidate_boundary_tracking_bt_original_sha256"]:
        raise ValueError("installed Nav2 through-poses BT does not match the pilot registration")
    tolerance = controller["general_goal_checker"]["xy_goal_tolerance"]
    if tolerance != 0.025:
        raise ValueError("open boundary pilot requires the existing 25 mm final goal tolerance")
    report = prepare_boundary_tracking_through_poses_bt(
        output,
        original,
        xy_goal_tolerance=tolerance,
        controller_lookahead_m=controller["FollowPath"]["lookahead_dist"],
        tracking_radius_m=registration["candidate_boundary_tracking_prune_radius_m"],
    )
    if report["source_output_sha256"] != registration["candidate_boundary_tracking_bt_sha256"]:
        raise ValueError("derived boundary tracking BT does not match the pilot registration")
    prepare_precise_through_poses_bt(output, original, xy_goal_tolerance=tolerance)
    repair_fields = {}
    if registration["repair_strategy"] == TRACKING_REPAIR_STRATEGY:
        repair = prepare_repair_tracking_through_poses_bt(
            output,
            original,
            xy_goal_tolerance=tolerance,
            controller_lookahead_m=controller["FollowPath"]["lookahead_dist"],
            tracking_radius_m=registration["candidate_repair_tracking_prune_radius_m"],
        )
        if repair["source_output_sha256"] != registration[f"candidate_{_TRACKING_REPAIR_HASH}"]:
            raise ValueError("derived repair tracking BT does not match the pilot registration")
        repair_fields = {
            **_TRACKING_REPAIR_FIELDS,
            _TRACKING_REPAIR_HASH: repair["source_output_sha256"],
        }
    return {
        **_OPEN_BOUNDARY_FIELDS,
        "boundary_pass": True,
        "boundary_tracking_bt_original_sha256": original_sha256,
        "boundary_tracking_bt_sha256": report["source_output_sha256"],
        "repair_strategy": registration["repair_strategy"],
        **repair_fields,
    }


def boundary_executor_kwargs(experiment, protocol):
    fields = {
        "boundary_pass": experiment.get("boundary_pass", False),
        "boundary_strategy": experiment.get("boundary_strategy", "through_poses"),
    }
    tracking_metadata = experiment.get("repair_strategy") == TRACKING_REPAIR_STRATEGY or any(
        field in experiment for field in (*_TRACKING_REPAIR_FIELDS, _TRACKING_REPAIR_HASH)
    )
    if experiment.get("preset") not in OPEN_BOUNDARY_PRESETS.values():
        if tracking_metadata:
            raise ValueError("repair tracking metadata requires its registered candidate preset")
        if fields["boundary_strategy"] == _OPEN_BOUNDARY_FIELDS["boundary_strategy"]:
            raise ValueError("open boundary strategy requires its registered candidate preset")
        return fields
    freeze = open_boundary_registration(
        protocol, experiment["profile"], experiment["preset"], experiment["seed"]
    )
    expected = {
        **_OPEN_BOUNDARY_FIELDS,
        **{field: freeze[f"candidate_{field}"] for field in _BOUNDARY_HASH_FIELDS},
        "boundary_pass": True,
        "repair_strategy": freeze["repair_strategy"],
    }
    repair = {}
    if freeze["repair_strategy"] == TRACKING_REPAIR_STRATEGY:
        digest = freeze[f"candidate_{_TRACKING_REPAIR_HASH}"]
        expected.update(_TRACKING_REPAIR_FIELDS, **{_TRACKING_REPAIR_HASH: digest})
        repair = {"repair_strategy": TRACKING_REPAIR_STRATEGY, _TRACKING_REPAIR_HASH: digest}
    elif tracking_metadata:
        raise ValueError("repair tracking metadata differs from open boundary registration")
    for key, value in expected.items():
        observed = experiment.get(key)
        if type(observed) is not type(value) or observed != value:
            raise ValueError(f"prepared {key} differs from open boundary registration")
    return {
        **fields,
        **{
            key: experiment[key]
            for key in ("boundary_segment_count", "boundary_tracking_bt_sha256")
        },
        **repair,
    }


def completed_open_boundary(result):
    """Canonical cleaning can complete through repair after a skipped boundary."""
    if not isinstance(result, dict) or result.get("status") != "SUCCEEDED":
        return False
    goals = result.get("nav_goal_results")
    return (
        result.get("segment_count") == _OPEN_BOUNDARY_FIELDS["boundary_segment_count"]
        and result.get("waypoint_count") == _OPEN_BOUNDARY_FIELDS["boundary_waypoint_count"]
        and isinstance(goals, list)
        and len(goals) == result["segment_count"]
        and all(
            isinstance(goal, dict)
            and goal.get("status") == _ROS_GOAL_SUCCEEDED
            and not goal.get("timed_out")
            for goal in goals
        )
    )


def gazebo_arguments(world, seed=None):
    validate_seed(seed)
    args = ["gz", "sim", "-r", "-s", "--headless-rendering"]
    if seed is not None:
        args.extend(["--seed", str(seed)])
    return args + [str(world)]
