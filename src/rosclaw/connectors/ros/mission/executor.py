"""Daemon-owned simulation adapter using the existing ROS action client.

It is deliberately unavailable in REAL/SHADOW. Simulation evidence must come
from an independently configured witness, never from agent-supplied poses.
"""

import hashlib
import json
import logging
import math
import stat
import threading
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from rosclaw.connectors.ros.action_client import STATUS_CANCELED, STATUS_SUCCEEDED
from rosclaw.connectors.ros.diagnosis.coverage_audit import CoverageAuditLog, digest
from rosclaw.connectors.ros.mission.boundary_pass import (
    inset_corner_boundary_targets,
    rectangular_boundary_targets,
)
from rosclaw.connectors.ros.mission.navigation_binding import SimulationNavigationBinding
from rosclaw.connectors.ros.mission.navigation_supervision import NavigationExecutionSupervision
from rosclaw.connectors.ros.mission.recovery import MissedRegionRecovery
from rosclaw.connectors.ros.mission.repair_optimizer import RepairPose, rank_repair_poses
from rosclaw.connectors.ros.verification.coverage import (
    CleaningPose,
    CoverageVerifier,
    point_in_polygon,
)
from rosclaw.contracts.common import content_hash
from rosclaw.kernel import (
    ActionExecutionResult,
    ActionState,
    EvidenceDomain,
    EvidenceLevel,
    ExecutionMode,
)
from rosclaw.task_kernel.artifact_payload import read_regular_file

logger = logging.getLogger(__name__)
_OPEN_BOUNDARY_STRATEGY = "through_poses_tracking_inset_open_segments"
_BOUNDARY_BT_MOUNT = "/evidence/boundary-through-poses.xml"
_REPAIR_TRACKING_STRATEGY = "pose_aware_robust_tracking_sequence"
_REPAIR_SEQUENCE_STRATEGIES = ("pose_aware_robust_sequence", _REPAIR_TRACKING_STRATEGY)
_REPAIR_BT_MOUNT = "/evidence/repair-tracking-through-poses.xml"


class _BoundaryStageTimeoutError(TimeoutError):
    """The boundary budget ran out before a goal was dispatched."""


class SimulationWitness:
    """Read-only receiver on a separate connection from the action client."""

    def __init__(self, transport, *, navigation_binding=None):
        if navigation_binding is not None and not isinstance(
            navigation_binding, SimulationNavigationBinding
        ):
            raise ValueError("immutable SIM navigation binding required")
        self.navigation_binding = navigation_binding
        self.topic = (
            navigation_binding.observation_topic
            if navigation_binding
            else "/rosclaw_sim/observation"
        )
        self.transport = transport
        self.latest = None
        self.samples = []
        self.tracking = False
        self.action_fault = None
        self.lock = threading.Lock()
        self.closed = threading.Event()
        result = transport.send(
            {
                "op": "subscribe",
                "id": "ros-expert-witness",
                "topic": self.topic,
                "type": "std_msgs/msg/String",
            }
        )
        if not result.ok:
            raise ConnectionError(result.error)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        while not self.closed.is_set():
            result = self.transport.receive(timeout_sec=0.2)
            if not result.ok:
                continue
            data = result.data or {}
            if data.get("topic") != self.topic:
                continue
            try:
                sample = json.loads(data["msg"]["data"])
                if (
                    not isinstance(sample, dict)
                    or sample.get("evidence_domain") != "GAZEBO_PHYSICS"
                ):
                    continue
                captured = datetime.fromisoformat(sample["captured_at"])
                if (
                    captured.tzinfo is None
                    or not -0.1 <= (datetime.now(UTC) - captured).total_seconds() <= 1
                ):
                    continue
                if not all(
                    type(sample[k]) in (int, float) and math.isfinite(sample[k])
                    for k in ["x", "y", "yaw", "time_sec"]
                ):
                    continue
                if (
                    (
                        self.navigation_binding is None
                        and type(sample.get("cleaning_enabled")) is not bool
                    )
                    or type(sample.get("observation_complete")) is not bool
                    or type(sample.get("collision_count")) is not int
                    or sample["collision_count"] < 0
                ):
                    continue
            except (KeyError, TypeError, ValueError):
                continue
            self._record(sample)

    def _record(self, sample):
        with self.lock:
            self.latest = (time.monotonic(), sample)
            self.samples.append(sample)
            if self.tracking and self.action_fault is None:
                if sample["observation_complete"] is not True:
                    self.action_fault = "independent simulation witness is incomplete during action"
                elif sample["collision_count"]:
                    self.action_fault = (
                        "independent simulation witness detected collision during action"
                    )
                elif getattr(self, "navigation_binding", None):
                    try:
                        self.navigation_binding.validate_observation(sample)
                    except ValueError as exc:
                        self.action_fault = str(exc)

    def fresh(self):
        with self.lock:
            if self.action_fault:
                # A short bad sample must not disappear between 100ms action
                # polls, permitting motion until the next repair batch.
                raise RuntimeError(self.action_fault)
            if not self.latest or time.monotonic() - self.latest[0] > 1:
                raise RuntimeError("independent simulation witness is stale")
            sample = dict(self.latest[1])
            if sample["observation_complete"] is not True:
                raise RuntimeError("independent simulation witness is incomplete")
            if sample["collision_count"]:
                raise RuntimeError("independent simulation witness detected collision")
            if getattr(self, "navigation_binding", None):
                try:
                    self.navigation_binding.validate_observation(sample)
                except ValueError as exc:
                    raise RuntimeError(str(exc)) from exc
            return sample

    def mark(self):
        with self.lock:
            self.tracking = True
            self.action_fault = None
            return len(self.samples)

    def since(self, offset):
        with self.lock:
            return [dict(x) for x in self.samples[offset:]]

    def close(self):
        self.closed.set()
        self.transport.close()
        self.thread.join(timeout=1)


class RosCoverageSimulationExecutor:
    """Configured inside rosclawd; action intents cannot select ROS endpoints.

    The optional boundary tree digest pins file contents. Fixture qualification
    and evidence-mount verification belong to the caller that enables the mode.
    """

    def __init__(
        self,
        *,
        owner,
        client,
        control,
        witness,
        output,
        body_id,
        body_snapshot_hash,
        grid,
        recovery_centers=(),
        lease_control=None,
        audit_metadata=None,
        boundary_pass=False,
        boundary_strategy="through_poses",
        boundary_centers=None,
        boundary_segment_count=None,
        boundary_tracking_bt_sha256=None,
        repair_strategy="greedy",
        repair_swath_yaw=0.0,
        repair_budget_ms=500.0,
        repair_tracking_bt_sha256=None,
        navigation_binding=None,
        navigation_supervision=None,
    ):
        if not owner.startswith("daemon_"):
            raise ValueError("daemon ownership is required")
        if repair_strategy not in (
            "greedy",
            "pose_aware",
            "pose_aware_robust",
            *_REPAIR_SEQUENCE_STRATEGIES,
        ):
            raise ValueError("unknown configured SIM repair strategy")
        if (
            type(repair_swath_yaw) not in (int, float)
            or not math.isfinite(repair_swath_yaw)
            or type(repair_budget_ms) not in (int, float)
            or not 0 < repair_budget_ms <= 1000
        ):
            raise ValueError("configured repair yaw/budget must be finite and bounded")
        if navigation_binding is not None and (
            not isinstance(navigation_binding, SimulationNavigationBinding)
            or navigation_binding.body_id != body_id
            or navigation_binding.body_snapshot_hash != body_snapshot_hash
            or getattr(witness, "navigation_binding", None) != navigation_binding
            or grid is not None
            or recovery_centers
            or boundary_pass
            or boundary_centers
            or repair_strategy != "greedy"
            or repair_tracking_bt_sha256 is not None
        ):
            raise ValueError(
                "navigation-only executor requires a matching immutable Body/witness binding without coverage configuration"
            )
        if navigation_supervision is not None and (
            navigation_binding is None
            or not isinstance(navigation_supervision, NavigationExecutionSupervision)
            or navigation_supervision.binding != navigation_binding
        ):
            raise ValueError(
                "daemon SIM supervision requires the same immutable navigation binding"
            )
        self.navigation_binding = navigation_binding
        self.navigation_supervision = navigation_supervision
        self._supervised_action_id = None
        self.lease_service = (
            navigation_binding.lease_service if navigation_binding else "/rosclaw_sim/lease"
        )
        self.shutdown_services = (
            (self.lease_service,)
            if navigation_binding
            else ("/rosclaw_sim/cleaning", self.lease_service)
        )
        self.owner, self.client, self.control, self.witness = owner, client, control, witness
        self.output, self.body_id, self.grid = Path(output), body_id, grid
        self.body_snapshot_hash = body_snapshot_hash
        self.stopping = threading.Event()
        self.goal_id = None
        self.lock = threading.Lock()
        self.execution_lock = threading.Lock()
        self.control_lock = threading.Lock()
        self.lease_enable_lock = threading.RLock()
        self.recovery_centers = tuple(recovery_centers)
        self.lease_control = lease_control or control
        self.lease_lock = self.control_lock if self.lease_control is control else threading.Lock()
        self.audit = None
        self.audit_start = 0
        self.audit_metadata = dict(audit_metadata or {})
        if type(boundary_pass) is not bool:
            raise ValueError("boundary pass must be a configured boolean")
        if boundary_strategy not in ("through_poses", "sequential", _OPEN_BOUNDARY_STRATEGY):
            raise ValueError("unknown configured boundary strategy")
        if boundary_strategy == _OPEN_BOUNDARY_STRATEGY:
            if (
                not boundary_pass
                or type(boundary_segment_count) is not int
                or boundary_segment_count != 2
            ):
                raise ValueError("open boundary requires exactly two registered segments")
            if (
                type(boundary_tracking_bt_sha256) is not str
                or len(boundary_tracking_bt_sha256) != 64
                or any(c not in "0123456789abcdef" for c in boundary_tracking_bt_sha256)
            ):
                raise ValueError("open boundary requires the frozen tracking BT SHA256")
            resolution = grid.get("resolution") if grid is not None else None
            if (
                type(resolution) not in (int, float)
                or not math.isfinite(resolution)
                or resolution <= 0
            ):
                raise ValueError(
                    "open boundary requires an existing finite positive grid resolution"
                )
        elif boundary_segment_count is not None or boundary_tracking_bt_sha256 is not None:
            raise ValueError("boundary segment metadata requires its registered strategy")
        self.boundary_pass = boundary_pass
        self.boundary_strategy = boundary_strategy
        self.boundary_tracking_bt_sha256 = boundary_tracking_bt_sha256
        self.repair_strategy = repair_strategy
        self.repair_swath_yaw = repair_swath_yaw
        self.repair_budget_ms = repair_budget_ms
        self.repair_tracking_bt_sha256 = repair_tracking_bt_sha256
        self.boundary_centers = tuple(
            recovery_centers if boundary_centers is None else boundary_centers
        )
        if boundary_strategy == _OPEN_BOUNDARY_STRATEGY:
            self._verify_boundary_tracking_bt()
        if repair_strategy == _REPAIR_TRACKING_STRATEGY:
            if (
                not boundary_pass
                or boundary_strategy != _OPEN_BOUNDARY_STRATEGY
                or type(repair_tracking_bt_sha256) is not str
                or len(repair_tracking_bt_sha256) != 64
                or any(c not in "0123456789abcdef" for c in repair_tracking_bt_sha256)
            ):
                raise ValueError("repair tracking requires an enabled source-bound inset fixture")
            self._verified_repair_tracking_bt()
        elif repair_tracking_bt_sha256 is not None:
            raise ValueError("repair tracking BT is unavailable to other repair strategies")

    def _verify_boundary_tracking_bt(self):
        self._verify_tracking_bt(_BOUNDARY_BT_MOUNT, "boundary", self.boundary_tracking_bt_sha256)

    def _verified_repair_tracking_bt(self):
        self._verify_tracking_bt(_REPAIR_BT_MOUNT, "repair", self.repair_tracking_bt_sha256)
        return _REPAIR_BT_MOUNT

    def _verify_tracking_bt(self, mount, role, expected_sha256):
        path = (self.output.parent / Path(mount).name).absolute()
        try:
            metadata = path.lstat()
            if not stat.S_ISREG(metadata.st_mode):
                raise RuntimeError(f"owned {role} tracking BT is missing or redirected")
            if not 0 < metadata.st_size <= 128_000:
                raise RuntimeError(f"owned {role} tracking BT size out of bounds")
            # The descriptor checks protect against replacement after lstat.
            raw = read_regular_file(path, size_bytes=metadata.st_size)
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"owned {role} tracking BT is missing or redirected, or changed during read"
            ) from exc
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise RuntimeError(f"owned {role} tracking BT source SHA256 mismatch")

    def _audit_event(self, kind, payload):
        if self.audit is not None:
            latest = getattr(self.witness, "latest", None)
            sample = latest[1] if isinstance(latest, tuple) else latest or {}
            self.audit.emit(
                kind,
                {
                    **payload,
                    "sample_offset": len(getattr(self.witness, "samples", ())) - self.audit_start,
                },
                sim_time=sample.get("time_sec"),
            )

    def _service(self, name, arguments):
        # One response consumer per connection: concurrent RPC loops would
        # otherwise consume and discard each other's request IDs.
        with self.lease_enable_lock, self.control_lock:
            if arguments.get("data") is True and self.stopping.is_set():
                raise RuntimeError("simulation execution is stopping")
            if arguments.get("data") is True:
                self._check_navigation_supervision()
            return self.control.call_service(
                name, arguments, service_type="std_srvs/srv/SetBool", timeout_sec=0.5
            )

    def _renew_service(self, name, *, timeout_sec):
        with self.lease_enable_lock, self.lease_lock:
            if self.stopping.is_set():
                raise RuntimeError("simulation execution is stopping")
            self._check_navigation_supervision(renewal=True)
            return self.lease_control.call_service(
                name, {"data": True}, service_type="std_srvs/srv/SetBool", timeout_sec=timeout_sec
            )

    def _send_navigation_goal(self, **kwargs):
        with self.lease_enable_lock:
            if self.stopping.is_set():
                raise RuntimeError("simulation execution stopped before goal dispatch")
            self._check_navigation_supervision()
            self.client.send_goal(**kwargs)

    def _check_navigation_supervision(self, *, renewal=False):
        if self.navigation_supervision is not None:
            try:
                if self._supervised_action_id is None:
                    raise RuntimeError("no admitted navigation supervision action")
                if renewal:
                    self.navigation_supervision.check_renewal(self._supervised_action_id)
                else:
                    self.navigation_supervision.check(self._supervised_action_id)
            except Exception:
                self.stopping.set()
                raise

    def _coverage_goal(self, arguments):
        """Bind the rectangular fixture's approved area to its fixed denominator.

        Repair covers the configured whole room. A caller must not authorize a
        smaller polygon and then cause repairs outside that approved area, nor
        shrink the verification denominator to claim whole-room completion.
        """
        frame = self.grid["frame_id"]
        if arguments.get("frame_id", frame) != frame:
            raise ValueError("coverage frame differs from the configured mission frame")
        cells, width, resolution = (
            self.grid["accessible_cells"],
            self.grid["width"],
            self.grid["resolution"],
        )
        left = self.grid["origin"][0] + min(i % width for i in cells) * resolution
        right = self.grid["origin"][0] + (max(i % width for i in cells) + 1) * resolution
        bottom = self.grid["origin"][1] + min(i // width for i in cells) * resolution
        top = self.grid["origin"][1] + (max(i // width for i in cells) + 1) * resolution
        expected = {(left, bottom), (right, bottom), (right, top), (left, top)}
        polygons = arguments.get("polygons", [])
        if len(polygons) != 1:
            raise ValueError("the configured rectangular mission requires one coverage polygon")
        points = [dict(p) for p in polygons[0]["points"]]
        if points and points[0] == points[-1]:
            points.pop()
        if (
            len(points) != 4
            or not all(
                type(p.get(k)) in (int, float) and math.isfinite(p[k])
                for p in points
                for k in ("x", "y", "z")
            )
            or any(p["z"] != 0 for p in points)
        ):
            raise ValueError("coverage requires four finite planar mission corners")
        matched = []
        for p in points:
            corner = next(
                (
                    c
                    for c in expected
                    if math.isclose(p["x"], c[0], rel_tol=0, abs_tol=1e-6)
                    and math.isclose(p["y"], c[1], rel_tol=0, abs_tol=1e-6)
                ),
                None,
            )
            if corner is None:
                raise ValueError("coverage polygon differs from the configured whole-room area")
            matched.append(corner)
        if len(set(matched)) != 4 or any(
            a[0] != b[0] and a[1] != b[1]
            for a, b in zip(matched, matched[1:] + matched[:1], strict=True)
        ):
            raise ValueError("coverage corners are repeated or self-intersecting")
        return {"polygons": [{"points": points + [dict(points[0])]}], "frame_id": frame}

    def _run_goal(
        self,
        name,
        action_type,
        args,
        goal_id,
        deadline,
        *,
        goal_timeout_sec=45,
        stage="REPAIR",
        stage_deadline=None,
    ):
        def check_pre_dispatch():
            now = time.monotonic()
            if self.stopping.is_set() or now >= deadline:
                raise RuntimeError("simulation recovery stopped before dispatch")
            if stage_deadline is not None and now >= stage_deadline:
                raise _BoundaryStageTimeoutError
            return now

        check_pre_dispatch()
        tracked_boundary_goal = (
            stage == "BOUNDARY_PASS" and self.boundary_strategy == _OPEN_BOUNDARY_STRATEGY
        )
        if tracked_boundary_goal:
            self._verify_boundary_tracking_bt()
        tracked_repair_goal = (
            stage == "REPAIR"
            and name == "/navigate_through_poses"
            and self.repair_strategy == _REPAIR_TRACKING_STRATEGY
        )
        if tracked_repair_goal:
            if args.get("behavior_tree") != _REPAIR_BT_MOUNT:
                raise ValueError("repair tracking requires its owned container BT path")
            self._verified_repair_tracking_bt()
        observed = self.witness.fresh()
        remaining = observed.get("lease_remaining_sec")
        # The active mission heartbeat already maintains these states. Require
        # actual fresh actuator/lease evidence rather than repeatedly toggling
        # the same services at every repair goal (and racing the heartbeat).
        enabled_and_leased = (
            observed.get("cleaning_enabled") is True
            and type(remaining) in (int, float)
            and math.isfinite(remaining)
            and remaining > 0.5
        )
        if not enabled_and_leased:
            with self.lease_enable_lock:
                for service in ("/rosclaw_sim/lease", "/rosclaw_sim/cleaning"):
                    check_pre_dispatch()
                    response = self._service(service, {"data": True})
                    if (
                        not response.ok
                        or response.data.get("values", {}).get("success") is not True
                    ):
                        raise RuntimeError(
                            "simulation recovery actuator did not acknowledge enable"
                        )
        done, result = threading.Event(), {}
        # Witness sampling and service acknowledgements consume action time.
        prepared_at = check_pre_dispatch()
        goal_deadline = min(deadline, prepared_at + goal_timeout_sec)
        if stage_deadline is not None:
            goal_deadline = min(goal_deadline, stage_deadline)
        terminal_at = None

        def on_result(status, values):
            nonlocal terminal_at
            terminal_at = time.monotonic()
            result.update(status=status, result=values)
            done.set()

        self._audit_event("goal_started", {"nav_goal_id": goal_id, "stage": stage, "goal": args})
        # Audit and lock acquisition can also consume the remaining budget.
        # Serialize publishing the new goal with emergency_stop's cancellation
        # so a concurrent stop cannot cancel its ID before it is sent.
        with self.lease_enable_lock:
            self._check_navigation_supervision()
            if tracked_boundary_goal:
                self._verify_boundary_tracking_bt()
            if tracked_repair_goal:
                self._verified_repair_tracking_bt()
            with self.lock:
                if check_pre_dispatch() >= goal_deadline:
                    raise RuntimeError("simulation recovery stopped before dispatch")
                self.goal_id = goal_id
            self.client.send_goal(
                action=name,
                action_type=action_type,
                args=args,
                goal_id=goal_id,
                on_feedback=lambda data: self._audit_event(
                    "nav_feedback", {"nav_goal_id": goal_id, "stage": stage, "values": data}
                ),
                on_result=on_result,
            )
        timeout_cancelled = False
        while not done.wait(max(0.0, min(0.1, goal_deadline - time.monotonic()))):
            now = time.monotonic()
            if done.is_set():
                break
            if self.stopping.is_set() or now >= deadline:
                self.client.cancel_goal(goal_id)
                done.wait(3)
                raise RuntimeError("simulation action lost lease, interrupted or timed out")
            if now >= goal_deadline:
                self.client.cancel_goal(goal_id)
                if not done.wait(3):
                    raise RuntimeError("timed-out repair goal cancellation was not acknowledged")
                timeout_cancelled = True
                break
            self.witness.fresh()
        # A terminal callback can win the wait after expiry. Retain the actual
        # result while recording that it arrived outside the allowed budget.
        assert terminal_at is not None
        if terminal_at >= goal_deadline:
            result.update(timed_out=True, goal_timeout_sec=goal_deadline - prepared_at)
        self._audit_event("goal_ended", {"nav_goal_id": goal_id, "result": result})
        if timeout_cancelled and result.get("status") != STATUS_CANCELED:
            raise RuntimeError("timed-out repair goal cancellation did not return CANCELED")
        if self.stopping.is_set() or terminal_at >= deadline:
            raise RuntimeError("simulation action lost lease, interrupted or timed out")
        return result

    def _boundary(self, initial_result, action_id, deadline):
        """Optional legal targets; Nav2 owns paths and the witness owns credit."""
        if not self.boundary_pass:
            return {"status": "DISABLED"}
        if initial_result.get("status") != STATUS_SUCCEEDED:
            result = {"status": "SKIPPED", "reason": "upstream main goal did not succeed"}
            self._audit_event("boundary_decision", result)
            return result
        until = min(deadline, time.monotonic() + 180)
        entry = self.witness.fresh()
        open_segments = self.boundary_strategy == _OPEN_BOUNDARY_STRATEGY
        geometry = {}
        if open_segments:
            resolution = self.grid["resolution"]
            targets = inset_corner_boundary_targets(
                self.boundary_centers, entry, resolution=resolution
            )
            geometry = {
                "boundary_segment_count": 2,
                "boundary_corner_inset_cells": 1,
                "boundary_grid_resolution_m": resolution,
                "boundary_tracking_bt_sha256": self.boundary_tracking_bt_sha256,
                "original_targets": rectangular_boundary_targets(
                    self.boundary_centers, entry, edge_midpoints=True
                ),
            }
        else:
            targets = rectangular_boundary_targets(
                self.boundary_centers, entry, edge_midpoints=self.boundary_strategy == "sequential"
            )
        if not targets:
            result = {
                "status": "SKIPPED",
                "reason": "legal inset corners unavailable"
                if open_segments
                else "legal rectangular corners unavailable",
            }
            self._audit_event("boundary_decision", result)
            return result
        self._audit_event(
            "boundary_decision",
            {
                "status": "DISPATCH",
                "targets": targets,
                "waypoint_count": len(targets),
                "strategy": self.boundary_strategy,
                "evidence_role": "Nav2 targets, no predicted coverage credit",
                **geometry,
            },
        )
        poses = [
            {
                "header": {"frame_id": self.grid["frame_id"]},
                "pose": {
                    "position": {"x": p["x"], "y": p["y"], "z": 0.0},
                    "orientation": {"z": math.sin(p["yaw"] / 2), "w": math.cos(p["yaw"] / 2)},
                },
            }
            for p in targets
        ]

        def run_boundary_goal(name, action_type, args, goal_id, goal_timeout_sec):
            try:
                return self._run_goal(
                    name,
                    action_type,
                    args,
                    goal_id,
                    deadline,
                    goal_timeout_sec=goal_timeout_sec,
                    stage="BOUNDARY_PASS",
                    stage_deadline=until,
                )
            except _BoundaryStageTimeoutError:
                return None

        if self.boundary_strategy == "sequential" or open_segments:
            summary = {"waypoint_count": len(targets)}
            if open_segments:
                if len(poses) != 9 or poses[0] != poses[-1] or poses[0] == poses[4]:
                    raise RuntimeError(
                        "two open boundary segments require nine closed route targets"
                    )
                name = "/navigate_through_poses"
                action_type = "nav2_msgs/action/NavigateThroughPoses"
                # Nav2 resolves the tree inside the fixture's owned evidence mount.
                goal_args = [
                    {"poses": segment, "behavior_tree": _BOUNDARY_BT_MOUNT}
                    for segment in (poses[:5], poses[4:])
                ]
                goal_timeout_sec = 180
                summary["segment_count"] = 2
            else:
                name = "/navigate_to_pose"
                action_type = "nav2_msgs/action/NavigateToPose"
                goal_args = [{"pose": pose} for pose in poses]
                goal_timeout_sec = 45
            results = []
            for index, args in enumerate(goal_args):
                if until < deadline and time.monotonic() >= until:
                    result = None
                else:
                    result = run_boundary_goal(
                        name,
                        action_type,
                        args,
                        f"{action_id}:boundary:{index}",
                        goal_timeout_sec,
                    )
                if result is None:
                    return {
                        "status": "FAILED",
                        "reason": "boundary stage budget exhausted",
                        **summary,
                        "nav_goal_results": results,
                    }
                results.append(result)
                if result.get("status") != STATUS_SUCCEEDED or result.get("timed_out"):
                    return {
                        "status": "FAILED",
                        **summary,
                        "nav_goal_results": results,
                    }
            return {
                "status": "SUCCEEDED",
                **summary,
                "nav_goal_results": results,
            }
        result = run_boundary_goal(
            "/navigate_through_poses",
            "nav2_msgs/action/NavigateThroughPoses",
            {"poses": poses},
            f"{action_id}:boundary",
            180,
        )
        if result is None:
            return {
                "status": "FAILED",
                "reason": "boundary stage budget exhausted",
                "waypoint_count": len(targets),
            }
        return {
            "status": "SUCCEEDED"
            if result.get("status") == STATUS_SUCCEEDED and not result.get("timed_out")
            else "FAILED",
            "waypoint_count": len(targets),
            "nav_goal_result": result,
        }

    def _repair(self, verifier, started, action_id, deadline):
        """Bounded missed-cell goals; every connecting path is planned by Nav2."""
        recovery = MissedRegionRecovery(verifier)
        records, consumed = [], started
        width, resolution = verifier.width, verifier.resolution
        radius = math.ceil(verifier.radius / resolution)
        cosine, sine = math.cos(math.pi / 4), math.sin(math.pi / 4)
        polygon = [
            (px * cosine - py * sine, px * sine + py * cosine) for px, py in verifier.polygon
        ]
        offsets = [
            (dx, dy)
            for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1)
            if point_in_polygon(dx * resolution, dy * resolution, polygon)
        ]
        # Keep the existing minimum for wide cleaners, but allow two footprint
        # passes for smaller configured cleaners. The immutable action deadline
        # and per-cell retry limit still bound every mission.
        goal_budget = min(
            240, max(60, 2 * math.ceil(len(verifier.accessible) / max(1, len(offsets))))
        )
        dispatched_targets = 0
        tracking = self.repair_strategy == _REPAIR_TRACKING_STRATEGY
        sequence = self.repair_strategy in _REPAIR_SEQUENCE_STRATEGIES

        def repair_pose(x, y, heading):
            return {
                "header": {"frame_id": "map"},
                "pose": {
                    "position": {"x": x, "y": y, "z": 0.0},
                    "orientation": {"z": math.sin(heading / 2), "w": math.cos(heading / 2)},
                },
            }

        for index in range(goal_budget):
            samples = self.witness.since(consumed)
            consumed += len(samples)
            for sample in samples:
                if not sample["observation_complete"] or sample["collision_count"]:
                    raise RuntimeError(
                        "recovery independent observer is incomplete or saw collision"
                    )
                verifier.observe(
                    CleaningPose(
                        **{k: sample[k] for k in ["x", "y", "yaw", "time_sec", "cleaning_enabled"]}
                    ),
                    frame_id="map",
                )
            if verifier.result()["coverage_ratio"] >= 0.98:
                break
            self._audit_event(
                "coverage_progress",
                {
                    "stage": "REPAIR",
                    "next_goal_index": index,
                    "coverage_ratio": verifier.result()["coverage_ratio"],
                    "covered_cells": len(verifier.visits),
                    "consumed_samples": consumed - started,
                },
            )
            proposals = recovery.propose()
            if (
                dispatched_targets >= goal_budget
                or not proposals["ready"]
                or not self.recovery_centers
            ):
                break
            # Repair the largest measured hole before spending the bounded
            # budget on isolated boundary cells. Nav2 still owns every path.
            region = max(proposals["ready"], key=lambda row: len(row["cells"]))
            missed = region["cells"]
            if not missed:
                break
            cell = min(missed, key=lambda i: (recovery.attempts.get(i, 0), i))
            x = self.grid["origin"][0] + (cell % self.grid["width"] + 0.5) * self.grid["resolution"]
            y = (
                self.grid["origin"][1]
                + (cell // self.grid["width"] + 0.5) * self.grid["resolution"]
            )
            center = min(self.recovery_centers, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)
            # Select a stopped cleaning footprint with the highest remaining
            # utility. This selects one repair goal, never a coverage path;
            # predicted cells do not enter the measured coverage accumulator.
            remaining = set(missed)
            current = self.witness.fresh()
            best = (-1, -math.inf)
            for candidate in self.recovery_centers:
                col = round((candidate[0] - verifier.origin[0]) / resolution - 0.5)
                row = round((candidate[1] - verifier.origin[1]) / resolution - 0.5)
                score = sum(
                    3 - recovery.attempts.get((row + dy) * width + col + dx, 0)
                    for dx, dy in offsets
                    if 0 <= col + dx < width
                    and 0 <= row + dy < verifier.height
                    and (row + dy) * width + col + dx in remaining
                )
                ranking = (
                    score,
                    -math.hypot(candidate[0] - current["x"], candidate[1] - current["y"]),
                )
                if ranking > best:
                    best, center = ranking, candidate
            heading = math.pi / 4
            planned: tuple[RepairPose, ...] = ()
            goal_polygon = polygon
            if self.repair_strategy != "greedy":
                ready_cells = {c for proposal in proposals["ready"] for c in proposal["cells"]}
                selection = rank_repair_poses(
                    self.grid,
                    self.recovery_centers,
                    ready_cells,
                    current,
                    attempts=recovery.attempts,
                    swath_yaw=self.repair_swath_yaw,
                    budget_ms=self.repair_budget_ms,
                    robust_footprint=self.repair_strategy != "pose_aware",
                    shared_sequence_overhead=tracking,
                    intermediate_tracking_radius_m=0.1 if tracking else None,
                )
                self._audit_event(
                    "repair_candidate_selection",
                    {
                        "strategy": self.repair_strategy,
                        "status": selection.status,
                        "elapsed_ms": selection.elapsed_ms,
                        "evaluated_poses": selection.evaluated_poses,
                        "cost_model": selection.cost_model,
                        **(
                            {"predicted_dispatch_cost_sec": selection.predicted_dispatch_cost_sec}
                            if tracking
                            else {}
                        ),
                        "reward_model": selection.reward_model,
                        "predicted_sequence": [asdict(pose) for pose in selection.poses],
                        "credit_role": "prediction_only_never_measured_credit",
                        "fallback": selection.status != "READY",
                    },
                )
                if selection.status == "READY":
                    selected = selection.poses[0]
                    center, heading = (selected.x, selected.y), selected.yaw
                    missed = sorted(ready_cells)
                    cosine_goal, sine_goal = math.cos(heading), math.sin(heading)
                    goal_polygon = [
                        (px * cosine_goal - py * sine_goal, px * sine_goal + py * cosine_goal)
                        for px, py in verifier.polygon
                    ]
                    if sequence:
                        planned = selection.poses[: min(2, goal_budget - dispatched_targets)]
                    if len(planned) == 2:
                        shared = set(planned[0].predicted_new_cells) & set(
                            planned[1].predicted_new_cells
                        )
                        if any(
                            recovery.attempts.get(c, 0) + 2 > recovery.max_attempts for c in shared
                        ):
                            planned = planned[:1]
            goal_id = f"{action_id}:repair:{index}"
            if len(planned) == 2:
                # These are requested targets. Only later witness samples enter the verifier.
                goal: dict[str, object] = {"poses": [repair_pose(p.x, p.y, p.yaw) for p in planned]}
                if tracking:
                    goal["behavior_tree"] = self._verified_repair_tracking_bt()
                result = self._run_goal(
                    "/navigate_through_poses",
                    "nav2_msgs/action/NavigateThroughPoses",
                    goal,
                    goal_id,
                    deadline,
                )
                recovery.record_attempt_sequence(
                    [p.predicted_new_cells for p in planned], action_id=goal_id
                )
            else:
                result = self._run_goal(
                    "/navigate_to_pose",
                    "nav2_msgs/action/NavigateToPose",
                    {"pose": repair_pose(*center, heading)},
                    goal_id,
                    deadline,
                )
                nearby = [
                    i
                    for i in missed
                    if point_in_polygon(
                        self.grid["origin"][0]
                        + (i % self.grid["width"] + 0.5) * self.grid["resolution"]
                        - center[0],
                        self.grid["origin"][1]
                        + (i // self.grid["width"] + 0.5) * self.grid["resolution"]
                        - center[1],
                        goal_polygon,
                    )
                ]
                recovery.record_attempt(nearby or [cell], action_id=goal_id)
            waypoint_count = max(1, len(planned))
            dispatched_targets += waypoint_count
            records.append(
                {
                    "goal_id": goal_id,
                    "target": center,
                    **(
                        {
                            "planned_targets": [(p.x, p.y, p.yaw) for p in planned]
                            if planned
                            else [(*center, heading)],
                            "waypoint_count": waypoint_count,
                        }
                        if self.repair_strategy != "greedy"
                        else {}
                    ),
                    "result": result,
                    "coverage_before": verifier.result()["coverage_ratio"],
                }
            )
            logger.warning(
                "Measured missed-cell repair %s: coverage %.4f",
                goal_id,
                verifier.result()["coverage_ratio"],
            )
        return records

    def emergency_stop(self):
        self.stopping.set()
        cancel_error = None
        with self.lease_enable_lock, self.lock:
            if self.goal_id:
                try:
                    self.client.cancel_goal(self.goal_id)
                except Exception as exc:
                    cancel_error = str(exc)
        # Cancellation transport failure must not skip actuator disable or lease
        # revocation. These are the existing SIM-only services, never raw motion.
        responses = []
        errors = [cancel_error] if cancel_error else []
        for service in self.shutdown_services:
            try:
                response = self._service(service, {"data": False})
                responses.append(
                    response.ok and response.data.get("values", {}).get("success") is True
                )
            except Exception as exc:
                responses.append(False)
                errors.append(str(exc))
        physical_stop_verified = False
        if self.navigation_binding and all(responses):
            physical_stop_verified = self._observe_navigation_stop(datetime.now(UTC))
        return {
            "acknowledged": all(responses) and not errors,
            "physical_stop_verified": physical_stop_verified,
            "physical_stop_observed": physical_stop_verified,
            "verification_source": "gazebo_ground_truth_and_revoked_sim_lease"
            if physical_stop_verified
            else None,
            "execution_mode": "SIMULATION",
            "cancel_error": cancel_error,
            "errors": errors,
        }

    def __call__(self, action):
        if (
            action.execution_mode is ExecutionMode.SIMULATION
            and action.body_id == self.body_id
            and action.body_snapshot_hash != self.body_snapshot_hash
        ):
            return self._result(
                ActionState.BLOCKED,
                errors=[
                    {
                        "code": "BODY_SNAPSHOT_MISMATCH",
                        "message": "action Body snapshot differs from the immutable SIM executor binding",
                    }
                ],
            )
        if (
            action.execution_mode is not ExecutionMode.SIMULATION
            or action.body_id != self.body_id
            or action.body_snapshot_hash != self.body_snapshot_hash
            or action.capability_id
            not in {
                "coverage.execute",
                "navigation.navigate_to_pose",
                "localization.set_initial_pose",
            }
            or (
                self.navigation_binding is not None
                and (
                    action.capability_id != "navigation.navigate_to_pose" or self.stopping.is_set()
                )
            )
        ):
            return self._result(ActionState.BLOCKED, errors=[{"code": "SIMULATION_ONLY"}])
        if not self.execution_lock.acquire(blocking=False):
            return self._result(ActionState.BLOCKED, errors=[{"code": "ROS_SIMULATION_BUSY"}])
        try:
            try:
                self.audit = CoverageAuditLog(
                    self.output
                    / f"coverage-audit-{digest(action.action_id)}-{time.time_ns()}.jsonl",
                    context={
                        **self.audit_metadata,
                        "action_id": action.action_id,
                        "body_id": action.body_id,
                        "body_snapshot_hash": self.body_snapshot_hash,
                        "denominator_hash": digest(self.grid),
                    },
                )
                self._audit_event("action_admitted", {"capability_id": action.capability_id})
            except Exception:
                logger.exception(
                    "Passive audit unavailable; canonical verification remains authoritative"
                )
            if action.capability_id == "localization.set_initial_pose":
                return self._localize(action)
            return self._execute(action)
        finally:
            if self.audit is not None:
                try:
                    summary = self.audit.close()
                    Path(summary["path"] + ".summary.json").write_text(json.dumps(summary) + "\n")
                except Exception:
                    logger.exception("Passive audit summary failed")
                finally:
                    self.audit = None
            self.execution_lock.release()

    def _localize(self, action):
        """Initialize only the fixture's configured spawn through rosclawd.

        This is a known startup pose, never a ground-truth feedback controller.
        Refuse initialization after the robot has left the configured spawn.
        """
        try:
            observed = self.witness.fresh()
            if action.arguments:
                raise ValueError("fixture localization accepts only the configured spawn")
            if (
                observed["cleaning_enabled"]
                or observed.get("lease_remaining_sec", 0) > 0
                or math.hypot(observed["x"], observed["y"]) > 0.02
                or abs((observed["yaw"] + math.pi) % (2 * math.pi) - math.pi) > 0.02
            ):
                raise RuntimeError("initial localization requires the stationary configured spawn")
            time.sleep(0.2)
            stationary = self.witness.fresh()
            if (
                math.hypot(stationary["x"] - observed["x"], stationary["y"] - observed["y"]) > 0.001
                or abs(stationary["yaw"] - observed["yaw"]) > 0.001
            ):
                raise RuntimeError("fixture moved during initial localization precheck")
            covariance = [0.0] * 36
            for index in (0, 7, 35):
                covariance[index] = 0.0001
            requested_at = datetime.now(UTC)
            with self.control_lock:
                response = self.control.call_service(
                    "/set_initial_pose",
                    {
                        "pose": {
                            "header": {"frame_id": "map"},
                            "pose": {
                                "pose": {
                                    "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                                    "orientation": {"w": 1.0},
                                },
                                "covariance": covariance,
                            },
                        }
                    },
                    service_type="nav2_msgs/srv/SetInitialPose",
                    timeout_sec=2,
                )
            if not response.ok:
                raise RuntimeError("Nav2 initial localization service did not acknowledge")
            deadline = time.monotonic() + min(8, action.verification_policy.timeout_sec)
            while time.monotonic() < deadline:
                observed = self.witness.fresh()
                if self.stopping.is_set():
                    raise RuntimeError("initial localization interrupted")
                localized = observed.get("localization") or {}
                captured = datetime.fromisoformat(
                    localized.get("captured_at", "1970-01-01T00:00:00+00:00")
                )
                if captured >= requested_at and localized.get("frame_id") == "map":
                    distance = math.hypot(localized["x"], localized["y"])
                    if distance <= 0.03 and all(
                        localized["covariance"][i] <= 0.002 for i in (0, 7, 35)
                    ):
                        return self._result(
                            ActionState.COMPLETED,
                            accepted=True,
                            verification={
                                "initial_pose_source": "configured_fixture_spawn",
                                "localization_error_m": distance,
                            },
                            observations=[observed],
                        )
                time.sleep(0.05)
            raise RuntimeError("initial localization was not independently observed")
        except Exception as exc:
            return self._result(
                ActionState.FAILED,
                errors=[{"code": "INITIAL_LOCALIZATION_FAILED", "message": str(exc)}],
            )

    def _execute(self, action):
        coverage = action.capability_id == "coverage.execute"
        try:
            coverage_goal = self._coverage_goal(action.arguments) if coverage else None
            navigation_goal = (
                self._navigation_goal(action.arguments) if self.navigation_binding else None
            )
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            return self._result(
                ActionState.BLOCKED,
                errors=[
                    {
                        "code": "NAVIGATION_SCOPE_REJECTED"
                        if self.navigation_binding
                        else "COVERAGE_SCOPE_REJECTED",
                        "message": str(exc),
                    }
                ],
            )
        if not self.navigation_binding:
            self.stopping.clear()
        started = self.witness.mark()
        self.audit_start = started
        completed, box = threading.Event(), {}
        goal_id = action.action_id
        dispatched = False
        heartbeat_stop = threading.Event()
        heartbeat_ready = threading.Event()
        deadline = time.monotonic() + action.verification_policy.timeout_sec
        if self.navigation_binding:
            deadline = min(deadline, time.monotonic() + self.navigation_binding.max_duration_sec)

        def maintain_lease():
            last_log = time.monotonic()
            count = 0
            wait_sec = 0 if self.navigation_supervision else 0.2
            next_renewal = time.monotonic() + wait_sec
            while not heartbeat_stop.wait(max(0, next_renewal - time.monotonic())):
                # Include supervision and RPC work in the guarded 50 ms period.
                # A full extra sleep after each ACK can exhaust the unchanged
                # SDK lease. Missed periods never extend a deadline or replay
                # accumulated renewals; the next check still requires live facts.
                next_renewal = time.monotonic() + 0.05
                try:
                    observed = self.witness.fresh()
                    response = self._renew_service(
                        self.lease_service,
                        timeout_sec=0.15 if self.navigation_supervision else 0.5,
                    )
                    count += 1
                    if time.monotonic() - last_log >= 5:
                        logger.info("Simulation daemon lease renewed %s times", count)
                        last_log = time.monotonic()
                    if (
                        not response.ok
                        and self.navigation_supervision is None
                        and not self.stopping.is_set()
                        and time.monotonic() < deadline
                    ):
                        remaining = self.witness.fresh().get("lease_remaining_sec", 0)
                        if remaining > 0.8:
                            logger.warning(
                                "Transient lease RPC timeout; independent lease remains valid %.3fs",
                                remaining,
                            )
                            continue
                    if (
                        not response.ok
                        or (
                            self.navigation_binding
                            and response.data.get("values", {}).get("success") is not True
                        )
                        or time.monotonic() > deadline
                        or self.stopping.is_set()
                    ):
                        logger.error(
                            "Simulation heartbeat stopped: ok=%s error=%s deadline=%s stopping=%s",
                            response.ok,
                            response.error,
                            time.monotonic() > deadline,
                            self.stopping.is_set(),
                        )
                        self.stopping.set()
                        heartbeat_ready.set()
                        break
                    heartbeat_ready.set()
                    if (
                        coverage
                        and not observed["cleaning_enabled"]
                        and not heartbeat_stop.is_set()
                    ):
                        enabled = self._renew_service("/rosclaw_sim/cleaning", timeout_sec=0.3)
                        if not enabled.ok or not enabled.data.get("values", {}).get("success"):
                            raise RuntimeError("active simulation cleaning re-enable rejected")
                except Exception:
                    logger.exception("Simulation heartbeat observer/service failure")
                    self.stopping.set()
                    heartbeat_ready.set()
                    break
                finally:
                    if self.navigation_supervision is None:
                        next_renewal = time.monotonic() + 0.2

        heartbeat_thread = threading.Thread(target=maintain_lease, daemon=True)
        try:
            if self.navigation_supervision is not None:
                try:
                    self._supervised_action_id = action.action_id
                    self.navigation_supervision.begin(
                        action.action_id, duration_sec=max(0.0, deadline - time.monotonic())
                    )
                except Exception:
                    self.stopping.set()
                    raise
            self.witness.fresh()
            enabled = self._service(self.lease_service, {"data": True})
            if self.navigation_binding and (
                not enabled.ok or enabled.data.get("values", {}).get("success") is not True
            ):
                raise RuntimeError("simulation navigation lease enable was not acknowledged")
            heartbeat_thread.start()
            if self.navigation_supervision is not None and (
                not heartbeat_ready.wait(0.5) or self.stopping.is_set()
            ):
                raise RuntimeError(
                    "first supervised lease renewal was not acknowledged before dispatch"
                )
            if coverage:
                response = self._service("/rosclaw_sim/cleaning", {"data": True})
                if not response.ok or not response.data.get("values", {}).get("success"):
                    raise RuntimeError("simulated cleaning actuator rejected enable")
                name, action_type = (
                    "/navigate_complete_coverage",
                    "opennav_coverage_msgs/action/NavigateCompleteCoverage",
                )
                args = coverage_goal
            else:
                name = (
                    self.navigation_binding.action_name
                    if self.navigation_binding
                    else "/navigate_to_pose"
                )
                action_type = "nav2_msgs/action/NavigateToPose"
                args = (
                    navigation_goal
                    if self.navigation_binding
                    else {"pose": action.arguments["pose"]}
                )
            with self.lock:
                self.goal_id = goal_id
            self._audit_event(
                "goal_started",
                {
                    "nav_goal_id": goal_id,
                    "stage": "MAIN_COVERAGE" if coverage else "NAVIGATION",
                    "goal": args,
                },
            )
            self._send_navigation_goal(
                action=name,
                action_type=action_type,
                args=args,
                goal_id=goal_id,
                on_feedback=lambda data: self._audit_event(
                    "nav_feedback",
                    {
                        "nav_goal_id": goal_id,
                        "stage": "MAIN_COVERAGE" if coverage else "NAVIGATION",
                        "values": data,
                    },
                ),
                on_result=lambda status, result: (
                    box.update(status=status, result=result),
                    completed.set(),
                ),
            )
            dispatched = True
            while not completed.wait(0.1):
                self._check_navigation_supervision()
                self.witness.fresh()
                if self.stopping.is_set() or time.monotonic() > deadline:
                    self.client.cancel_goal(goal_id)
                    completed.wait(3)
                    raise RuntimeError("simulation action interrupted or timed out")
            time.sleep(0.2)
            self._check_navigation_supervision()
            if self.navigation_binding and (self.stopping.is_set() or time.monotonic() > deadline):
                raise RuntimeError("simulation navigation interrupted or timed out")
            samples = self.witness.since(started)
            final = self.witness.fresh()
            if box.get("status") != STATUS_SUCCEEDED and not coverage:
                raise RuntimeError(f"ROS action did not succeed: {box}")
            if not samples or not all(s.get("observation_complete") is True for s in samples):
                raise RuntimeError("independent observation is incomplete")
            collision_count = max(s["collision_count"] for s in samples)
            if collision_count != 0:
                raise RuntimeError("independent observer detected a collision")
            if coverage:
                self._audit_event(
                    "goal_ended",
                    {"nav_goal_id": goal_id, "result": box, "consumed_samples": len(samples)},
                )
                boundary_result = self._boundary(box, action.action_id, deadline)
                if self.boundary_pass:
                    self._audit_event(
                        "primary_completed",
                        {
                            "consumed_samples": len(self.witness.since(started)),
                            "boundary_result": boundary_result,
                        },
                    )
                verifier = CoverageVerifier(**self.grid)
                repairs = self._repair(verifier, started, action.action_id, deadline)
                samples = self.witness.since(started)
                final = self.witness.fresh()
                collision_count = max(s["collision_count"] for s in samples)
                if collision_count or not all(s["observation_complete"] for s in samples):
                    raise RuntimeError(
                        "final independent evidence is incomplete or contains collision"
                    )
                evidence = {
                    "mission_id": action.arguments["mission_id"],
                    "body_id": action.body_id,
                    "action_ids": [action.action_id],
                    "grid": self.grid,
                    "frame_id": "map",
                    "trajectory": [
                        {k: s[k] for k in ["x", "y", "yaw", "time_sec", "cleaning_enabled"]}
                        for s in samples
                    ],
                    "collision": {
                        "collision_count": collision_count,
                        "observation_complete": True,
                        "source": final.get("collision_source", "gazebo_ground_truth_geometry"),
                    },
                }
                verifier = CoverageVerifier(**self.grid)
                for pose in evidence["trajectory"]:
                    verifier.observe(CleaningPose(**pose), frame_id="map")
                ratio = verifier.result()["coverage_ratio"]
                self._audit_event(
                    "coverage_final", {"coverage_ratio": ratio, "sample_count": len(samples)}
                )
                if verifier.result()["trace_gaps"]:
                    raise RuntimeError("independent cleaning trajectory contains unverified gaps")
                self.output.mkdir(parents=True, exist_ok=True)
                filename = content_hash("rosevidence", action.action_id) + ".json"
                path = self.output / filename
                path.write_text(json.dumps(evidence, indent=2) + "\n")
                verification = {
                    "mission_id": evidence["mission_id"],
                    "coverage_ratio": ratio,
                    "recovery_attempts": repairs,
                    "initial_action_result": box,
                    "boundary_action_result": boundary_result,
                    "independent_evidence_hashes": [content_hash("rosmissionevidence", evidence)],
                    "evidence_artifact": {
                        "path": str(path),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    },
                }
            else:
                target = args["pose"]["pose"]["position"]
                distance = math.hypot(final["x"] - target["x"], final["y"] - target["y"])
                tolerance = (
                    self.navigation_binding.goal_position_tolerance_m
                    if self.navigation_binding
                    else 0.15
                )
                if distance > tolerance:
                    raise RuntimeError("ground truth did not reach navigation goal")
                verification = {"goal_distance_m": distance, "collision_count": collision_count}
                if self.navigation_binding:
                    for sample in samples:
                        self.navigation_binding.validate_observation(sample)
                    orientation = args["pose"]["pose"]["orientation"]
                    yaw = 2 * math.atan2(orientation["z"], orientation["w"])
                    error = abs((final["yaw"] - yaw + math.pi) % (2 * math.pi) - math.pi)
                    if error > self.navigation_binding.goal_yaw_tolerance_rad:
                        raise RuntimeError("ground truth did not reach navigation orientation")
                    verification["goal_yaw_error_rad"] = error
            heartbeat_stop.set()
            heartbeat_thread.join(timeout=2)
            if self.navigation_binding:
                verification["physical_stop_verified"] = self._stop_navigation()
                self._check_navigation_supervision()
                if (
                    self.stopping.is_set()
                    or time.monotonic() > deadline
                    or not verification["physical_stop_verified"]
                ):
                    raise RuntimeError("independent navigation stop was not verified")
            else:
                disabled = self._service("/rosclaw_sim/cleaning", {"data": False})
                if not disabled.ok or not disabled.data.get("values", {}).get("success"):
                    raise RuntimeError("simulated cleaning disable was not acknowledged")
            return self._result(
                ActionState.DEGRADED if coverage and ratio < 0.98 else ActionState.COMPLETED,
                verification=verification,
                observations=[final],
                accepted=dispatched,
            )
        except Exception as exc:
            cancel_error = None
            failure_cleanup = None
            if self.navigation_binding:
                # Failure is terminal. Stop renewals before the existing bounded
                # SIM shutdown/independent stop review; this grants no new action
                # budget and does not require localization health to recover.
                self.stopping.set()
                heartbeat_stop.set()
                failure_cleanup = self.emergency_stop()
                cancel_error = failure_cleanup["cancel_error"]
                self._audit_event("failed_navigation_cleanup", failure_cleanup)
            else:
                with self.lock:
                    if self.goal_id:
                        try:
                            self.client.cancel_goal(self.goal_id)
                        except Exception as error:
                            cancel_error = str(error)
                            self._audit_event("cancel_dispatch_failed", {"error": cancel_error})
            physical_stop_verified = bool(
                failure_cleanup and failure_cleanup["physical_stop_verified"]
            )
            # Preserve failed physical observations for diagnosis; this artifact
            # carries no verification claim and cannot authorize memory success.
            failure_artifact = None
            try:
                self.output.mkdir(parents=True, exist_ok=True)
                failure_path = self.output / (
                    content_hash("rosevidence", action.action_id) + ".failed.json"
                )
                failure_path.write_text(
                    json.dumps(
                        {
                            "action_id": action.action_id,
                            "body_id": action.body_id,
                            "verification_status": "NOT_VERIFIED",
                            "error": str(exc),
                            "cancel_dispatch_error": cancel_error,
                            "physical_stop_verified": physical_stop_verified,
                            "physical_stop_status": "CONFIRMED"
                            if physical_stop_verified
                            else "NOT_CONFIRMED",
                            "failure_cleanup": failure_cleanup,
                            "observations": self.witness.since(started),
                        },
                        indent=2,
                    )
                    + "\n"
                )
                failure_artifact = {
                    "path": str(failure_path),
                    "sha256": hashlib.sha256(failure_path.read_bytes()).hexdigest(),
                }
            except Exception:
                logger.exception("Could not persist failed simulation observations")
            return self._result(
                ActionState.FAILED,
                accepted=dispatched,
                verification={
                    "failure_artifact": failure_artifact,
                    "cancel_dispatch_error": cancel_error,
                    "physical_stop_verified": physical_stop_verified,
                    "physical_stop_status": "CONFIRMED"
                    if physical_stop_verified
                    else "NOT_CONFIRMED",
                    "failure_cleanup": failure_cleanup,
                },
                errors=[{"code": "ROS_SIMULATION_FAILED", "message": str(exc)}],
            )
        finally:
            heartbeat_stop.set()
            if heartbeat_thread.is_alive():
                heartbeat_thread.join(timeout=2)
            for service in self.shutdown_services:
                try:
                    self._service(service, {"data": False})
                except Exception:
                    logger.exception(
                        "Simulation cleanup failed; deadman expires within 1.5 seconds"
                    )
            with self.lock:
                self.goal_id = None
            self._supervised_action_id = None
            self._audit_event("cleanup_attempted", {"stage": "CLEANUP"})

    def _navigation_goal(self, arguments):
        binding = self.navigation_binding
        if type(arguments) is not dict or set(arguments) != {"pose"}:
            raise ValueError("navigation arguments must contain only a pose")
        args = json.loads(json.dumps(arguments))
        goal = args["pose"]
        position, orientation = goal["pose"]["position"], goal["pose"]["orientation"]
        numbers = [position[k] for k in ("x", "y", "z")] + [
            orientation[k] for k in ("x", "y", "z", "w")
        ]
        if (
            goal["header"]["frame_id"] != binding.frame_id
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in numbers)
            or position["z"] != 0
            or orientation["x"] != 0
            or orientation["y"] != 0
            or abs(orientation["z"] ** 2 + orientation["w"] ** 2 - 1) > 1e-6
        ):
            raise ValueError("finite planar pose in the bound map frame required")
        start = self.witness.fresh()
        binding.validate_observation(start)
        if (
            math.hypot(position["x"] - start["x"], position["y"] - start["y"])
            > binding.max_goal_distance_m
        ):
            raise ValueError("navigation target exceeds the bound small-motion distance")
        return args

    def _observe_navigation_stop(self, requested_at):
        deadline, stationary_since = time.monotonic() + 2, None
        while time.monotonic() < deadline:
            try:
                sample = self.witness.fresh()
                captured = datetime.fromisoformat(sample["captured_at"])
                if captured >= requested_at and self.navigation_binding.stopped(sample):
                    if stationary_since is None:
                        stationary_since = sample["time_sec"]
                    elif sample["time_sec"] - stationary_since >= 0.1:
                        return True
                else:
                    stationary_since = None
            except (RuntimeError, ValueError, KeyError, TypeError):
                return False
            time.sleep(0.02)
        return False

    def _stop_navigation(self):
        requested_at = datetime.now(UTC)
        response = self._service(self.lease_service, {"data": False})
        if not response.ok or response.data.get("values", {}).get("success") is not True:
            return False
        return self._observe_navigation_stop(requested_at)

    def _result(self, state, *, verification=None, observations=None, errors=None, accepted=False):
        return ActionExecutionResult(
            final_state=state,
            evidence_level=EvidenceLevel.TASK_VERIFIED
            if state is ActionState.COMPLETED
            else EvidenceLevel.REQUESTED,
            evidence_domain=EvidenceDomain.SIMULATION,
            policy_decision={
                "allowed": state is not ActionState.BLOCKED,
                "reason": "configured_gazebo_only",
            },
            simulation_result={"has_physics": True, "engine": "gazebo"},
            dispatch_result={"accepted": accepted, "owner": self.owner},
            observations=observations or [],
            verification_result=verification or {},
            errors=errors or [],
        )
