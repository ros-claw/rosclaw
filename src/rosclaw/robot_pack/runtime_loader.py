"""Fail-closed daemon-side executors loaded from configured Robot Packs."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import ipaddress
import json
import math
import os
import socket
import stat
import struct
import subprocess
import tempfile
import threading
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

import yaml

from rosclaw.evidence.rgbd import capture_timestamp, rgbd_dimensions, verify_rgbd
from rosclaw.firstboot.workspace import resolve_home
from rosclaw.kernel import (
    ActionEnvelope,
    ActionExecutionResult,
    ActionState,
    EvidenceLevel,
    ExecutionMode,
)
from rosclaw.kernel.contracts import valid_goal_id
from rosclaw.kernel.preflight_evidence import PreflightEvidenceGuard
from rosclaw.robot_pack import limo_evidence
from rosclaw.robot_pack.instance import (
    RobotInstanceConfig,
    RobotInstanceError,
    require_bound_body,
    resolve_adapter_source,
)
from rosclaw.robot_pack.limo_dispatch import (
    LimoDispatchChannel,
    PublicationAuthority,
    decode_limo_json,
    locked_worker_source,
)
from rosclaw.robot_pack.schema import RobotPackManifest
from rosclaw.robot_pack.store import RobotPackStore
from rosclaw.robot_pack.verifier import verify_robot_pack
from rosclaw.utils.files import open_directory
from rosclaw.utils.local_schema import input_validator
from rosclaw.utils.yaml import load_unique_yaml


class RobotPackRuntimeError(RuntimeError):
    """Raised when daemon startup encounters a configured but unsafe Pack."""


_DAEMON_EXECUTOR_CONTRACTS: dict[str, tuple[str, frozenset[str], str]] = {
    "camera.capture_rgbd": ("read_only", frozenset({"REAL"}), "PHYSICALLY_OBSERVED"),
    "limo.navigate_to_pose": ("actuation", frozenset({"SHADOW", "REAL"}), "TASK_VERIFIED"),
    "limo.play_tone": ("actuation", frozenset({"SHADOW", "REAL"}), "TASK_VERIFIED"),
    "limo.speak_text": ("actuation", frozenset({"SHADOW", "REAL"}), "TASK_VERIFIED"),
    "limo.set_initial_pose": ("actuation", frozenset({"SHADOW", "REAL"}), "TASK_VERIFIED"),
}


# Only adapter revisions qualified with the controller and signed pack may
# publish via v2. A protocol declaration alone cannot grant this capability.
_QUALIFIED_LIMO_DISPATCH_REVISIONS: frozenset[str] = frozenset()


def validate_daemon_loader_contract(
    manifest: RobotPackManifest,
) -> tuple[bool, tuple[str, ...]]:
    """Validate that every declared capability has a matching daemon executor contract."""

    errors: list[str] = []
    for capability in manifest.capabilities:
        if (
            capability.active_cancel_protocol is not None
            and capability.id != "limo.navigate_to_pose"
        ):
            errors.append(f"active cancel protocol is unsupported for {capability.id}")
        expected = _DAEMON_EXECUTOR_CONTRACTS.get(capability.id)
        if expected is None:
            errors.append(f"no daemon executor is implemented for {capability.id}")
            continue
        expected_safety_class, required_modes, evidence = expected
        if capability.required_evidence != evidence:
            errors.append(f"{capability.id} requires required_evidence {evidence}")
        if capability.safety_class != expected_safety_class:
            errors.append(
                f"{capability.id} requires safety_class {expected_safety_class}, "
                f"got {capability.safety_class}"
            )
        missing_modes = required_modes.difference(capability.execution_modes)
        if missing_modes:
            errors.append(
                f"{capability.id} is missing execution modes: {', '.join(sorted(missing_modes))}"
            )
    return not errors, tuple(errors)


class _ArtifactDirectoryError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


class _LimoRosMasterMismatchError(RuntimeError):
    def __init__(self) -> None:
        super().__init__("Configure ROS_MASTER_URI to match the LIMO instance's bound ROS master")


class RealSenseCaptureExecutor:
    """Own one bounded capture and verify both planes before reporting an observation."""

    def __init__(self, instance: RobotInstanceConfig, *, home: Path) -> None:
        self.instance = instance
        self.home = home.resolve()
        self.artifacts_root = self.home / "artifacts" / "robot-packs"

    def __call__(self, action: ActionEnvelope) -> ActionExecutionResult:
        if action.body_id != self.instance.instance_id:
            return _failed_result(
                "ROBOT_PACK_BODY_MISMATCH",
                f"Action body {action.body_id!r} is not Pack instance {self.instance.instance_id!r}",
            )
        if action.body_snapshot_hash != self.instance.body_snapshot_hash:
            return _failed_result(
                "ROBOT_PACK_BODY_SNAPSHOT_MISMATCH",
                "Action Body snapshot does not match the configured Robot Pack instance",
            )
        if action.capability_id != "camera.capture_rgbd":
            return _failed_result(
                "ROBOT_PACK_CAPABILITY_MISMATCH",
                f"Unsupported RealSense Pack capability: {action.capability_id}",
            )
        if (
            not action.authorization.approved
            or not action.authorization.approval_id
            or action.capability_id not in action.authorization.scopes
        ):
            return _failed_result(
                "ROBOT_PACK_AUTHORIZATION_REQUIRED",
                "RealSense REAL execution requires daemon-authored capability authorization",
            )
        if (
            action.execution_mode is not ExecutionMode.REAL
            or action.capability_id not in self.instance.capabilities
            or set(action.arguments) - {"serial", "output_dir"}
            or not isinstance(action.arguments.get("output_dir", ""), str)
        ):
            return _failed_result(
                "ROBOT_PACK_CAPTURE_CONTRACT_INVALID",
                "Only bound REAL camera.capture_rgbd arguments are supported",
            )
        requested_serial = action.arguments.get("serial")
        if requested_serial is not None and requested_serial != self.instance.device.serial:
            return _failed_result(
                "ROBOT_PACK_DEVICE_IDENTITY_MISMATCH",
                "Action attempted to substitute a different device serial",
            )

        try:
            output_dir = self._output_directory(action)
        except _ArtifactDirectoryError as exc:
            return _failed_result(
                exc.code,
                str(exc),
            )
        capture_started_at = datetime.now(UTC)
        try:
            from rosclaw.robot_pack.realsense import capture

            result = capture(self.instance, self.home, output_dir, action)
        except Exception as exc:  # noqa: BLE001 - native/MCP failures become receipts
            return _failed_result("ROBOT_PACK_ADAPTER_ERROR", str(exc), output_dir=output_dir)
        capture_finished_at = datetime.now(UTC)

        if not isinstance(result, dict):
            return _failed_result(
                "ROBOT_PACK_ADAPTER_PROTOCOL_ERROR",
                "RealSense adapter returned a non-mapping response",
                output_dir=output_dir,
            )
        if result.get("status") != "success":
            return _failed_result(
                "ROBOT_PACK_CAPTURE_FAILED",
                str(result.get("reason") or "RealSense MCP capture failed"),
                output_dir=output_dir,
            )
        captured_at = str(result.get("timestamp") or "")
        captured_timestamp = capture_timestamp(captured_at)
        mcp_result = result.get("mcp_result")
        metadata_ok = bool(
            result.get("serial") == self.instance.device.serial
            and result.get("server_name") == self.instance.adapter.server_name
            and result.get("tool") == "capture_aligned_rgbd"
            and captured_timestamp is not None
            and capture_started_at - timedelta(seconds=5)
            <= captured_timestamp
            <= capture_finished_at + timedelta(seconds=5)
            and isinstance(mcp_result, dict)
            and rgbd_dimensions(mcp_result) is not None
            and mcp_result.get("serial", self.instance.device.serial) == self.instance.device.serial
            and mcp_result.get("success", True) is True
            and "error" not in mcp_result
        )
        if not metadata_ok:
            return _failed_result(
                "ROBOT_PACK_CAPTURE_METADATA_INVALID",
                "Capture must report the exact serial, timestamp, positive dimensions, and RGB-D alignment",
                output_dir=output_dir,
            )
        assert isinstance(mcp_result, dict)
        artifacts = {name: output_dir / f"{name}.png" for name in ("color", "depth")}
        reported = result.get("artifacts")
        if not isinstance(reported, dict) or any(
            reported.get(name) != str(path)
            or reported.get(f"{name}_path", str(path)) != str(path)
            or mcp_result.get(f"{name}_path", str(path)) != str(path)
            for name, path in artifacts.items()
        ):
            return _failed_result(
                "ROBOT_PACK_ARTIFACT_MISSING",
                "Expected both RGB-D paths in this action directory",
                output_dir=output_dir,
            )
        try:
            hashes = verify_rgbd(
                output_dir, mcp_result, window=(capture_started_at, capture_finished_at)
            )
        except (OSError, ValueError, OverflowError) as exc:
            return _failed_result("ROBOT_PACK_ARTIFACT_INVALID", str(exc), output_dir=output_dir)
        if result.get("artifact_hashes", hashes) != hashes:
            return _failed_result(
                "ROBOT_PACK_ARTIFACT_INVALID",
                "RGB-D files changed after capture",
                output_dir=output_dir,
            )
        artifact_uris = [path.as_uri() for path in artifacts.values()]
        observation = {
            "kind": "rgbd_capture",
            "device_identity": {
                "model": self.instance.device.model,
                "serial": self.instance.device.serial,
                "stable_uri": self.instance.device.stable_uri,
                "firmware": result.get("firmware") or self.instance.device.firmware_at_configure,
            },
            "captured_at": captured_at,
            "artifact_hashes": hashes,
            "artifacts": {name: path.as_uri() for name, path in artifacts.items()},
            "metrics": {
                **(result.get("metrics") if isinstance(result.get("metrics"), dict) else {}),
                "width": mcp_result["width"],
                "height": mcp_result["height"],
                "aligned": True,
            },
        }
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.PHYSICALLY_OBSERVED,
            policy_decision={
                "allowed": True,
                "policy": "robot-pack/perception-only",
                "reason": "read-only Pack capability",
            },
            authorization_decision={
                "authorized": action.authorization.approved,
                "approval_id": action.authorization.approval_id,
            },
            dispatch_result={
                "accepted": True,
                "adapter": self.instance.adapter.component_id,
                "server_name": result.get("server_name"),
                "tool": result.get("tool"),
            },
            driver_ack={"acknowledged": True, "captured_at": captured_at},
            observations=[observation],
            verification_result={
                "success": True,
                "predicate": "aligned RGB8 and depth16 PNGs decoded with matching dimensions and hashes",
                "artifact_hashes": hashes,
            },
            artifacts=artifact_uris,
            artifact_directory=str(output_dir),
        )

    def _output_directory(self, action: ActionEnvelope) -> Path:
        artifacts_parent = self.artifacts_root.parent
        if artifacts_parent.is_symlink() or self.artifacts_root.is_symlink():
            raise _ArtifactDirectoryError(
                "ROBOT_PACK_ARTIFACT_PATH_DENIED",
                "Robot Pack artifact path cannot contain a symbolic link",
            )
        artifacts_parent.mkdir(parents=True, exist_ok=True)
        self.artifacts_root.mkdir(exist_ok=True)
        if (
            artifacts_parent.is_symlink()
            or self.artifacts_root.is_symlink()
            or self.artifacts_root.resolve() != self.artifacts_root
        ):
            raise _ArtifactDirectoryError(
                "ROBOT_PACK_ARTIFACT_PATH_DENIED",
                "Robot Pack artifact path cannot contain a symbolic link",
            )
        configured = action.arguments.get("output_dir")
        candidate = (
            Path(str(configured)).expanduser()
            if configured
            else self.artifacts_root / action.action_id
        )
        if not candidate.is_absolute():
            candidate = self.artifacts_root / candidate
        if (
            not candidate.is_relative_to(self.artifacts_root)
            or candidate == self.artifacts_root
            or ".." in candidate.parts
        ):
            raise _ArtifactDirectoryError(
                "ROBOT_PACK_ARTIFACT_PATH_DENIED",
                "RealSense artifacts must remain under ROSCLAW_HOME/artifacts/robot-packs",
            )
        try:
            with open_directory(candidate.parent, create=True) as parent:
                os.mkdir(candidate.name, mode=0o700, dir_fd=parent)
        except FileExistsError as exc:
            raise _ArtifactDirectoryError(
                "ROBOT_PACK_ARTIFACT_COLLISION",
                "A fresh artifact directory is required for every action id",
            ) from exc
        except (OSError, ValueError) as exc:
            raise _ArtifactDirectoryError(
                "ROBOT_PACK_ARTIFACT_PATH_DENIED", "Unsafe or unavailable artifact directory"
            ) from exc
        return candidate


class LimoInitialPoseExecutor:
    """Daemon-owned adapter for one bounded ROS 1 AMCL initialization operation."""

    _CAPABILITY = "limo.set_initial_pose"
    _SCHEMA = "limo.initial-pose.v1"
    _PROTOCOL = "rosclaw.limo.worker.v1"
    _COVARIANCE = [0.25, 0.25, 0.0, 0.0, 0.0, 0.0685]
    _ARGUMENT_KEYS = {
        "schema_version",
        "target_pose",
        "route_policy_id",
        "route_policy_hash",
        "map_id",
        "map_image_hash",
        "covariance_diagonal",
        "expected_effect",
    }

    def __init__(
        self,
        instance: RobotInstanceConfig,
        *,
        adapter_source: Path,
        python_executable: str = "/usr/bin/python2",
    ) -> None:
        self.instance = instance
        self.adapter_source = adapter_source.resolve()
        self.python_executable = python_executable
        self.worker_path = self.adapter_source / "worker" / "limo_initial_pose_worker.py"

    def __call__(self, action: ActionEnvelope) -> ActionExecutionResult:
        contract_error = self._validate_action(action, require_authorization=True)
        if contract_error is not None:
            return _failed_result(contract_error[0], contract_error[1])
        if not self._trusted_worker_path():
            return _failed_result(
                "LIMO_WORKER_INTEGRITY_ERROR",
                "Revision-locked LIMO initial-pose worker is missing or unsafe",
            )

        request = {
            "protocol": self._PROTOCOL,
            "operation": "SET_INITIAL_POSE",
            "schema_version": self._SCHEMA,
            "action_id": action.action_id,
            "body_id": action.body_id,
            "body_snapshot_hash": action.body_snapshot_hash,
            "target_pose": action.arguments["target_pose"],
            "covariance_diagonal": self._COVARIANCE,
            "subscriber_timeout_sec": 3.0,
            "verification_timeout_sec": min(12.0, action.verification_policy.timeout_sec),
        }
        try:
            completed = subprocess.run(
                [self.python_executable, str(self.worker_path)],
                input=json.dumps(request, separators=(",", ":")),
                capture_output=True,
                text=True,
                check=False,
                timeout=min(20.0, action.verification_policy.timeout_sec + 5.0),
                env=self._worker_environment(self.instance.device.stable_uri),
            )
        except _LimoRosMasterMismatchError as exc:
            return _failed_result("LIMO_ROS_MASTER_MISMATCH", str(exc))
        except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
            return _failed_result("LIMO_WORKER_LAUNCH_FAILED", str(exc))
        try:
            result = decode_limo_json(completed.stdout)
        except (ValueError, TypeError) as exc:
            return _failed_result("LIMO_WORKER_PROTOCOL_ERROR", f"Invalid worker JSON: {exc}")
        if completed.returncode != 0 or result.get("ok") is not True:
            message = result.get("error")
            return _failed_result("LIMO_INITIAL_POSE_FAILED", str(message or "ROS 1 worker failed"))
        try:
            position_error, yaw_error = self._localization_error(action, result)
        except (KeyError, ValueError, TypeError, IndexError):
            return _failed_result(
                "LIMO_INITIAL_POSE_VERIFICATION_FAILED", "Invalid localization evidence"
            )
        if position_error > 1.0 or yaw_error > 1.0:
            return _failed_result(
                "LIMO_INITIAL_POSE_VERIFICATION_FAILED",
                "AMCL observation did not converge near the requested estimate",
            )

        target = action.arguments["target_pose"]
        observed = result["observed_amcl_pose"]
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            policy_decision={
                "allowed": True,
                "policy": "robot-pack/limo-initial-pose-v1",
                "reason": "map-frame pose and fixed covariance contract passed",
            },
            authorization_decision={
                "authorized": action.authorization.approved,
                "approval_id": action.authorization.approval_id,
            },
            dispatch_result={
                "accepted": True,
                "adapter": self.instance.adapter.component_id,
                "operation": "SET_INITIAL_POSE",
                "topic": "/initialpose",
            },
            driver_ack={
                "acknowledged": True,
                "subscriber_count": result["subscriber_count"],
                "dispatched_wall_time": result["dispatched_wall_time"],
            },
            observations=[
                {
                    "kind": "amcl_localization_initialized",
                    "target_pose": target,
                    "observed_amcl_pose": observed,
                    "map_to_odom": result["map_to_odom"],
                    "completed_wall_time": result["completed_wall_time"],
                }
            ],
            verification_result={
                "success": True,
                "predicate": "post-dispatch AMCL pose and map-to-odom transform observed",
                "position_error_m": position_error,
                "yaw_error_rad": yaw_error,
            },
        )

    def _validate_action(
        self, action: ActionEnvelope, *, require_authorization: bool
    ) -> tuple[str, str] | None:
        if action.body_id != self.instance.instance_id:
            return "ROBOT_PACK_BODY_MISMATCH", "Action Body does not match LIMO instance"
        if action.body_snapshot_hash != self.instance.body_snapshot_hash:
            return "ROBOT_PACK_BODY_SNAPSHOT_MISMATCH", "Action Body snapshot is stale"
        if action.capability_id != self._CAPABILITY:
            return "ROBOT_PACK_CAPABILITY_MISMATCH", "Unsupported LIMO capability"
        if require_authorization and (
            not action.authorization.approved
            or not action.authorization.approval_id
            or self._CAPABILITY not in action.authorization.scopes
        ):
            return (
                "ROBOT_PACK_AUTHORIZATION_REQUIRED",
                "LIMO REAL execution requires daemon-authored exact authorization",
            )
        arguments = action.arguments
        if set(arguments) != self._ARGUMENT_KEYS or arguments.get("schema_version") != self._SCHEMA:
            return "LIMO_INITIAL_POSE_CONTRACT_INVALID", "Initial-pose action fields are not exact"
        pose = arguments.get("target_pose")
        if not isinstance(pose, dict) or set(pose) != {"frame_id", "x", "y", "yaw"}:
            return "LIMO_INITIAL_POSE_CONTRACT_INVALID", "target_pose fields are not exact"
        if pose.get("frame_id") != "map":
            return "LIMO_INITIAL_POSE_CONTRACT_INVALID", "Only map-frame poses are accepted"
        values = (pose.get("x"), pose.get("y"), pose.get("yaw"))
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
            return "LIMO_INITIAL_POSE_CONTRACT_INVALID", "Pose values must be numbers"
        x = float(pose["x"])
        y = float(pose["y"])
        yaw = float(pose["yaw"])
        if not all(math.isfinite(value) for value in (x, y, yaw)):
            return "LIMO_INITIAL_POSE_CONTRACT_INVALID", "Pose values must be finite"
        if not (-50.0 <= x <= 50.0 and -50.0 <= y <= 50.0 and -math.pi <= yaw <= math.pi):
            return "LIMO_INITIAL_POSE_CONTRACT_INVALID", "Pose exceeds bounded map contract"
        if arguments.get("covariance_diagonal") != self._COVARIANCE:
            return "LIMO_INITIAL_POSE_CONTRACT_INVALID", "Covariance must match operator policy"
        expected = arguments.get("expected_effect")
        if expected != {
            "kind": "localization_initialized",
            "final_frame": "map",
            "map_to_odom_required": True,
        }:
            return "LIMO_INITIAL_POSE_CONTRACT_INVALID", "Expected effect is not exact"
        for name in ("route_policy_id", "route_policy_hash", "map_id", "map_image_hash"):
            if not isinstance(arguments.get(name), str) or not arguments[name].strip():
                return "LIMO_INITIAL_POSE_CONTRACT_INVALID", f"{name} is required"
        return None

    def _trusted_worker_path(self) -> bool:
        if self.adapter_source.is_symlink() or self.worker_path.is_symlink():
            return False
        try:
            self.worker_path.resolve().relative_to(self.adapter_source)
        except ValueError:
            return False
        return self.worker_path.is_file() and os.access(self.worker_path, os.R_OK)

    @staticmethod
    def _worker_environment(stable_ros_uri: str | None = None) -> dict[str, str]:
        allowed = {
            "PATH",
            "PYTHONPATH",
            "ROS_MASTER_URI",
            "ROS_HOSTNAME",
            "ROS_IP",
            "ROS_PACKAGE_PATH",
            "ROS_DISTRO",
            # Fixed allowlisted PulseAudio bridge used by the isolated LIMO
            # audio worker.  The worker independently rejects any other path.
            "ROSCLAW_LIMO_PULSE_SERVER",
        }
        environment = {key: value for key, value in os.environ.items() if key in allowed}
        if stable_ros_uri is not None:
            from rosclaw.robot_pack.limo_observation import observation_master_uri

            if observation_master_uri(stable_ros_uri, environment.get("ROS_MASTER_URI")) is None:
                raise _LimoRosMasterMismatchError()
        # Python 2 writes imported modules beside their source by default.  A
        # generated sibling .pyc would dirty the revision-locked MCP checkout
        # and make the next daemon start fail its adapter integrity check.
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        return environment

    def _localization_error(
        self, action: ActionEnvelope, result: dict[str, Any]
    ) -> tuple[float, float]:
        if (
            result.get("protocol") != self._PROTOCOL
            or result.get("action_id") != action.action_id
            or result.get("operation") != "SET_INITIAL_POSE"
            or result.get("topic") != "/initialpose"
            or result.get("accepted") is not True
        ):
            raise ValueError("Worker acknowledgement did not match the action")
        if type(result.get("subscriber_count")) is not int or result["subscriber_count"] < 1:
            raise ValueError("AMCL subscriber acknowledgement is missing")
        return limo_evidence.localization_error(action.arguments["target_pose"], result)


class LimoInitialPoseShadowExecutor:
    """Daemon-owned contract preview that performs no ROS or hardware operation."""

    def __init__(self, instance: RobotInstanceConfig, *, adapter_source: Path) -> None:
        self.instance = instance
        self.validator = LimoInitialPoseExecutor(instance, adapter_source=adapter_source)

    def __call__(self, action: ActionEnvelope) -> ActionExecutionResult:
        contract_error = self.validator._validate_action(action, require_authorization=False)
        if contract_error is not None:
            return _failed_result(contract_error[0], contract_error[1])
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            policy_decision={
                "allowed": True,
                "policy": "robot-pack/limo-initial-pose-v1",
                "reason": "bounded initial-pose contract is valid for SHADOW preview",
            },
            authorization_decision={"authorized": False, "required": False},
            dispatch_result={
                "accepted": True,
                "shadow": True,
                "operation": "VALIDATE_INITIAL_POSE",
                "hardware_dispatched": False,
            },
            driver_ack={"acknowledged": True, "shadow": True},
            observations=[
                {
                    "kind": "initial_pose_contract_preview",
                    "target_pose": action.arguments["target_pose"],
                    "hardware_observed": False,
                }
            ],
            verification_result={
                "success": True,
                "predicate": "exact initial-pose action contract validated without ROS dispatch",
            },
        )


class _LimoFixedWorkerExecutor:
    """Shared fail-closed launcher for revision-locked LIMO workers."""

    capability_id = ""
    schema = ""
    operation = ""
    worker_name = ""
    policy_name = ""
    evidence_level = EvidenceLevel.TASK_VERIFIED
    argument_keys: frozenset[str] = frozenset()

    def _worker_timeout_sec(self, action: ActionEnvelope) -> float:
        """Return the bounded subprocess deadline for this fixed worker."""

        return min(130.0, action.verification_policy.timeout_sec + 8.0)

    def __init__(
        self,
        instance: RobotInstanceConfig,
        *,
        adapter_source: Path,
        python_executable: str = "/usr/bin/python2",
    ) -> None:
        self.instance = instance
        self.adapter_source = adapter_source.resolve()
        self.python_executable = python_executable
        self.worker_path = self.adapter_source / "worker" / self.worker_name

    def __call__(self, action: ActionEnvelope) -> ActionExecutionResult:
        contract_error = self._validate_action(action, require_authorization=True)
        if contract_error is not None:
            return _failed_result(contract_error[0], contract_error[1])
        if not self._trusted_worker_path():
            return _failed_result(
                "LIMO_WORKER_INTEGRITY_ERROR",
                f"Revision-locked LIMO {self.operation} worker is missing or unsafe",
            )
        try:
            completed = self._run_worker(action)
        except _LimoRosMasterMismatchError as exc:
            return _failed_result("LIMO_ROS_MASTER_MISMATCH", str(exc))
        except _LimoNavigationStopError as exc:
            if exc.code == "ACTION_CANCELLED_BEFORE_DISPATCH":
                return ActionExecutionResult(
                    final_state=ActionState.CANCELLED,
                    evidence_level=EvidenceLevel.REQUESTED,
                    policy_decision={"allowed": True},
                    dispatch_result={"accepted": False},
                    verification_result={"success": False, "physical_stop_observed": False},
                    errors=[{"code": exc.code, "message": str(exc)}],
                )
            if not exc.worker_started:
                return _failed_result(exc.code, str(exc))
            if exc.result is not None:
                failed = self._worker_failure_result(
                    action, exc.result, str(exc), scoped_cancel=exc.scoped_cancel
                )
                if exc.recovery_stop is not None:
                    failed.verification_result = {
                        **(failed.verification_result or {}),
                        "recovery_stop_evidence": exc.recovery_stop,
                    }
                return failed
            return ActionExecutionResult(
                final_state=ActionState.FAILED,
                evidence_level=EvidenceLevel.REQUESTED,
                policy_decision={"allowed": True},
                dispatch_result={"accepted": None},
                verification_result={
                    "success": False,
                    "physical_stop_observed": False,
                    "recovery_stop_evidence": exc.recovery_stop,
                },
                errors=[{"code": exc.code, "message": str(exc)}],
            )
        except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
            return _failed_result("LIMO_WORKER_LAUNCH_FAILED", str(exc))
        try:
            result = decode_limo_json(completed.stdout)
        except (ValueError, TypeError) as exc:
            return _failed_result("LIMO_WORKER_PROTOCOL_ERROR", f"Invalid worker JSON: {exc}")
        if completed.returncode != 0 or result.get("ok") is not True:
            message = result.get("error")
            return self._worker_failure_result(
                action, result, str(message or "fixed-operation worker failed")
            )
        verification_error = self._validate_result(action, result)
        if verification_error is not None:
            return self._verification_failure_result(action, result, verification_error)
        return self._success_result(action, result)

    def _worker_failure_result(
        self,
        action: ActionEnvelope,
        result: object,
        message: str,
        *,
        scoped_cancel: bool = False,
    ) -> ActionExecutionResult:
        return _failed_result(f"LIMO_{self.operation}_FAILED", message)

    def _run_worker(self, action: ActionEnvelope) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [self.python_executable, str(self.worker_path)],
            input=json.dumps(self._worker_request(action), separators=(",", ":")),
            capture_output=True,
            text=True,
            check=False,
            timeout=self._worker_timeout_sec(action),
            env=LimoInitialPoseExecutor._worker_environment(),
        )

    def _validate_action(
        self, action: ActionEnvelope, *, require_authorization: bool
    ) -> tuple[str, str] | None:
        if action.body_id != self.instance.instance_id:
            return "ROBOT_PACK_BODY_MISMATCH", "Action Body does not match LIMO instance"
        if action.body_snapshot_hash != self.instance.body_snapshot_hash:
            return "ROBOT_PACK_BODY_SNAPSHOT_MISMATCH", "Action Body snapshot is stale"
        if action.capability_id != self.capability_id:
            return "ROBOT_PACK_CAPABILITY_MISMATCH", "Unsupported LIMO capability"
        if require_authorization and (
            not action.authorization.approved
            or not action.authorization.approval_id
            or self.capability_id not in action.authorization.scopes
        ):
            return (
                "ROBOT_PACK_AUTHORIZATION_REQUIRED",
                "LIMO REAL execution requires daemon-authored exact authorization",
            )
        if (
            set(action.arguments) != self.argument_keys
            or action.arguments.get("schema_version") != self.schema
        ):
            return (
                f"LIMO_{self.operation}_CONTRACT_INVALID",
                f"{self.operation} action fields are not exact",
            )
        return self._validate_arguments(action.arguments)

    def _trusted_worker_path(self) -> bool:
        if self.adapter_source.is_symlink() or self.worker_path.is_symlink():
            return False
        try:
            self.worker_path.resolve().relative_to(self.adapter_source)
        except ValueError:
            return False
        return self.worker_path.is_file() and os.access(self.worker_path, os.R_OK)

    def _validate_arguments(self, arguments: dict[str, Any]) -> tuple[str, str] | None:
        raise NotImplementedError

    def _worker_request(self, action: ActionEnvelope) -> dict[str, Any]:
        raise NotImplementedError

    def _validate_result(self, action: ActionEnvelope, result: dict[str, Any]) -> str | None:
        raise NotImplementedError

    def _success_result(
        self, action: ActionEnvelope, result: dict[str, Any]
    ) -> ActionExecutionResult:
        raise NotImplementedError

    def _verification_failure_result(
        self,
        action: ActionEnvelope,
        result: dict[str, Any],
        verification_error: str,
    ) -> ActionExecutionResult:
        del action, result
        return _failed_result(
            f"LIMO_{self.operation}_VERIFICATION_FAILED",
            verification_error,
        )


class _LimoNavigationStopError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        worker_started: bool = False,
        result: dict[str, Any] | None = None,
        scoped_cancel: bool = False,
        recovery_stop: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.worker_started = worker_started
        self.result = result
        self.scoped_cancel = scoped_cancel
        self.recovery_stop = recovery_stop


@dataclass
class _LimoNavigationProcess:
    action_id: str
    process: subprocess.Popen[str]
    supervision_fd: int | None = None
    stop_requested_at: float | None = None
    scoped_cancel: bool = False


class LimoNavigationExecutor(_LimoFixedWorkerExecutor):
    """Daemon-owned move_base executor with fresh ROS preflight and stop verification."""

    capability_id = "limo.navigate_to_pose"
    schema = "limo.navigation.v2"
    operation = "NAVIGATION"
    worker_name = "limo_navigation_worker.py"
    policy_name = "robot-pack/limo-navigation-v2"
    evidence_level = EvidenceLevel.TASK_VERIFIED
    argument_keys = frozenset(
        {
            "schema_version",
            "target_pose",
            "readiness_snapshot_hash",
            "route_policy_id",
            "route_policy_hash",
            "map_id",
            "map_image_hash",
            "goal_tolerance",
            "expected_effect",
        }
    )

    # Allow the pinned worker to cancel its own move_base goal before cleaning up.
    _STOP_GRACE_SEC = 3.0
    _STOP_POLL_SEC = 0.2

    def __init__(
        self,
        instance: RobotInstanceConfig,
        *,
        adapter_source: Path,
        python_executable: str = "/usr/bin/python2",
        active_cancel_supported: bool = False,
        recovery_record: Path | None = None,
        publication_revision: str | None = None,
    ) -> None:
        super().__init__(
            instance, adapter_source=adapter_source, python_executable=python_executable
        )
        self._worker_lock = threading.Lock()
        self._active_worker: _LimoNavigationProcess | None = None
        self._stop_latched = False
        self._active_cancel_supported = active_cancel_supported
        self._recovery_record = recovery_record if active_cancel_supported else None
        if publication_revision is not None and self._recovery_record is None:
            raise ValueError("LIMO publication admission requires a durable goal journal")
        self.requires_publication_barrier = publication_revision is not None
        self._worker_hashes: dict[Path, bytes] = {}
        if publication_revision is not None:
            for name in (self.worker_name, "limo_controller_lease.py"):
                relative = Path("worker") / name
                code = locked_worker_source(
                    self.adapter_source, publication_revision, relative, 131072
                )
                self._worker_hashes[self.adapter_source / relative] = hashlib.sha256(
                    code.encode()
                ).digest()
        self._publish_admission: tuple[str, PublicationAuthority] | None = None
        if self._recovery_record is not None:
            directory = self._recovery_record.parent
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            metadata = directory.lstat()
            if (
                not stat.S_ISDIR(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
                or stat.S_IMODE(metadata.st_mode) & 0o077
            ):
                raise RobotPackRuntimeError("LIMO goal recovery directory must be daemon-private")

    def _trusted_worker_path(self) -> bool:
        if not super()._trusted_worker_path():
            return False
        try:
            return all(
                path.is_file()
                and not path.is_symlink()
                and path.resolve() == path
                and path.stat().st_size <= 131072
                and hashlib.sha256(path.read_bytes()).digest() == digest
                for path, digest in self._worker_hashes.items()
            )
        except OSError:
            return False

    def bind_publication_authority(self, generation: str, grant: PublicationAuthority) -> None:
        with self._worker_lock:
            if not self.requires_publication_barrier or self._publish_admission is not None:
                raise RuntimeError("Cannot replace LIMO publication authority")
            self._publish_admission = (generation, grant)

    def reconcile_publications(self, interrupted: dict[str, str]) -> dict[str, Any] | None:
        """On restart, select a v2 goal only from the authenticated action ledger."""
        record = self._recovery_record
        if not self.requires_publication_barrier or record is None:
            raise RuntimeError("Missing v2 recovery journal")
        if not interrupted and not os.path.lexists(record):
            return None
        with self._worker_lock:
            self._stop_latched = True
        if len(interrupted) != 1 or not self._trusted_worker_path():
            return {
                "error": "LIMO goal requires manual reconciliation",
                "physical_stop_observed": False,
            }
        action_id, goal_id = next(iter(interrupted.items()))
        return self._recover_recorded_goal(action_id, goal_id, record)

    def reconcile_interrupted_goal(self) -> dict[str, Any] | None:
        """Cancel a previous daemon's exact goal and keep navigation latched for this boot."""
        record = self._recovery_record
        if record is None:
            return None
        with self._worker_lock:
            if self._active_worker is not None:
                return None
            try:
                metadata = record.lstat()
            except FileNotFoundError:
                return None
            self._stop_latched = True
            try:
                if (
                    not stat.S_ISREG(metadata.st_mode)
                    or metadata.st_uid != os.geteuid()
                    or stat.S_IMODE(metadata.st_mode) & 0o077
                ):
                    raise ValueError("LIMO goal recovery record is not daemon-private")
                if not self._trusted_worker_path():
                    raise ValueError("Revision-locked LIMO recovery worker is missing or unsafe")
                action_id, goal_id = self._read_goal_scope(record)
            except (OSError, ValueError) as exc:
                return {"error": str(exc)[:256], "physical_stop_observed": False}
        return self._recover_recorded_goal(action_id, goal_id, record)

    def request_cancel(self, action_id: str) -> bool:
        """Ask only the worker for this action to cancel its own goal."""
        if not self._active_cancel_supported:
            return False
        with self._worker_lock:
            worker = self._active_worker
            if worker is None or worker.action_id != action_id:
                return False
            if worker.scoped_cancel:
                return True
            worker.scoped_cancel = self._request_worker_stop(worker)
            return worker.scoped_cancel

    def emergency_stop(self) -> dict[str, Any]:
        """Signal the owned worker independently of its blocking action call."""
        with self._worker_lock:
            self._stop_latched = True
            worker = self._active_worker
            signal_sent = worker is not None and self._request_worker_stop(worker)
            return {
                "action_id": worker.action_id if worker else None,
                "worker_signal_sent": signal_sent,
                "acknowledged": False,
                "physical_stop_observed": False,
                "execution_mode": "REAL",
                "code": "STOP_UNVERIFIED",
            }

    def _request_worker_stop(self, worker: _LimoNavigationProcess) -> bool:
        if worker.stop_requested_at is not None or worker.process.poll() is not None:
            return False
        worker.stop_requested_at = time.monotonic()
        worker.process.terminate()
        return True

    def report_action_supervision(self, action_id: str, checked_at: float) -> None:
        """Forward a current safety check without blocking the daemon watchdog."""
        # Process creation and teardown own this lock. Drop a busy tick rather
        # than delay other actions or send an old check when the lock clears.
        if not self._worker_lock.acquire(blocking=False):
            return
        try:
            worker = self._active_worker
            if (
                worker is None
                or worker.action_id != action_id
                or worker.supervision_fd is None
                or worker.stop_requested_at is not None
                or self._stop_latched
            ):
                return
            # A non-reading worker cannot extend the previous timestamp.
            with contextlib.suppress(BlockingIOError, BrokenPipeError):
                os.write(worker.supervision_fd, struct.pack("!d", checked_at))
        finally:
            self._worker_lock.release()

    def _run_worker(self, action: ActionEnvelope) -> subprocess.CompletedProcess[str]:
        if not self._active_cancel_supported:
            return self._run_managed_worker(action, None)
        if self._recovery_record is not None:
            return self._run_recorded_worker(action, self._recovery_record)
        with tempfile.TemporaryDirectory(prefix="rosclaw-limo-goal-") as directory:
            return self._run_recorded_worker(action, Path(directory) / "goal.json")

    def _run_recorded_worker(
        self, action: ActionEnvelope, goal_record: Path
    ) -> subprocess.CompletedProcess[str]:
        try:
            return self._run_managed_worker(action, goal_record)
        except (OSError, UnicodeError, subprocess.SubprocessError) as exc:
            if self.requires_publication_barrier or not goal_record.is_file():
                raise
            raise _LimoNavigationStopError(
                "LIMO_NAVIGATION_STOP_UNVERIFIED",
                f"Navigation worker communication failed: {exc}",
                worker_started=True,
                recovery_stop=self._recover_owned_goal(action, goal_record),
            ) from exc

    def _run_managed_worker(
        self, action: ActionEnvelope, goal_record: Path | None
    ) -> subprocess.CompletedProcess[str]:
        request: str | None = json.dumps(self._worker_request(action), separators=(",", ":"))
        command = [self.python_executable, str(self.worker_path)]
        env = LimoInitialPoseExecutor._worker_environment(self.instance.device.stable_uri)
        env["ROSCLAW_LIMO_WORKER_PARENT_PID"] = str(os.getpid())
        if goal_record is not None:
            env["ROSCLAW_LIMO_GOAL_RECORD"] = str(goal_record)
        with self._worker_lock:
            if self._stop_latched:
                raise _LimoNavigationStopError(
                    "EMERGENCY_STOP_LATCHED", "LIMO navigation is locked"
                )
            if self._active_worker is not None:
                raise _LimoNavigationStopError(
                    "RESOURCE_BUSY", "LIMO navigation already has a worker"
                )
            if goal_record is not None and (goal_record.exists() or goal_record.is_symlink()):
                self._stop_latched = True
                raise _LimoNavigationStopError(
                    "LIMO_RECOVERY_REQUIRED", "A previous LIMO goal has not been reconciled"
                )
            if self.requires_publication_barrier and self._publish_admission is None:
                raise _LimoNavigationStopError(
                    "LIMO_PUBLICATION_NOT_ADMITTED", "No daemon publication authority is bound."
                )
            progress = os.pipe() if goal_record is not None else None
            channels = None
            try:
                if self._publish_admission is not None:
                    channels = socket.socketpair()
                    env["ROSCLAW_LIMO_DISPATCH_FD"] = str(channels[1].fileno())
                    env["ROSCLAW_LIMO_DISPATCH_GENERATION"] = self._publish_admission[0]
                if progress is not None:
                    read_fd, write_fd = progress
                    os.set_blocking(read_fd, False)
                    os.set_blocking(write_fd, False)
                    env["ROSCLAW_LIMO_SUPERVISION_FD"] = str(read_fd)
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    errors="replace",
                    env=env,
                    pass_fds=((progress[0],) if progress is not None else ())
                    + ((channels[1].fileno(),) if channels is not None else ()),
                )
            except BaseException:
                if progress is not None:
                    os.close(progress[1])
                if channels is not None:
                    channels[0].close()
                raise
            finally:
                if progress is not None:
                    os.close(progress[0])
                if channels is not None:
                    channels[1].close()
            worker = _LimoNavigationProcess(
                action_id=action.action_id,
                process=process,
                supervision_fd=progress[1] if progress is not None else None,
            )
            self._active_worker = worker

        deadline = time.monotonic() + self._worker_timeout_sec(action)
        dispatch = None
        if channels is not None:
            assert self._publish_admission is not None and goal_record is not None
            generation, grant = self._publish_admission
            dispatch = LimoDispatchChannel(channels[0], action.action_id, generation)
        try:
            while True:
                with self._worker_lock:
                    now = time.monotonic()
                    if now >= deadline and worker.stop_requested_at is None:
                        self._stop_latched = True
                        self._request_worker_stop(worker)
                    stop_at = worker.stop_requested_at
                    if stop_at is not None and now >= stop_at + self._STOP_GRACE_SEC:
                        process.kill()
                        break
                    if stop_at is None and now >= deadline and process.poll() is not None:
                        # A descendant could still hold the pipes after the worker exited.
                        break
                try:
                    stdout, stderr = process.communicate(input=request, timeout=self._STOP_POLL_SEC)
                except subprocess.TimeoutExpired:
                    if goal_record is not None and process.poll() is not None:
                        # Descendants may inherit the pipes even after the action worker dies.
                        break
                    if (
                        dispatch is not None
                        and goal_record is not None
                        and time.monotonic() < deadline
                    ):

                        def read_goal(journal: Path = goal_record) -> str:
                            return self._read_owned_goal(action, journal)

                        def send_if_active(send: Callable[[float], bool], expires: float) -> bool:
                            with self._worker_lock:
                                return (
                                    self._active_worker is worker
                                    and worker.stop_requested_at is None
                                    and not self._stop_latched
                                    and process.poll() is None
                                    and time.monotonic() < min(deadline, expires)
                                    and send(min(deadline, expires))
                                )

                        dispatch.poll(
                            read_goal,
                            lambda send, goal: grant(
                                action.action_id,
                                goal,
                                generation,
                                lambda expires: send_if_active(send, expires),
                            ),
                        )
                    request = None
                    continue
                with self._worker_lock:
                    stop_requested = worker.stop_requested_at is not None
                    scoped_cancel = worker.scoped_cancel
                result: Any = None
                with contextlib.suppress(ValueError):
                    result = decode_limo_json(stdout)
                terminal = isinstance(result, dict) and self._reports_terminal_goal(
                    action, result, process.returncode
                )
                if (
                    dispatch is not None
                    and goal_record is not None
                    and not dispatch.commit_possible
                ):
                    if goal_record.is_file():
                        # The only channel never produced a complete publish grant.
                        try:
                            self._read_owned_goal(action, goal_record)
                        except (ValueError, OSError):
                            with self._worker_lock:
                                self._stop_latched = True
                        else:
                            self._clear_recovery_record(goal_record)
                    if scoped_cancel:
                        raise _LimoNavigationStopError(
                            "ACTION_CANCELLED_BEFORE_DISPATCH",
                            "No LIMO publication admission was sent.",
                        )
                    if not stop_requested and process.returncode == 1:
                        self._raise_preflight_fault(action, result)
                    raise _LimoNavigationStopError(
                        "LIMO_PUBLICATION_NOT_ADMITTED", "No LIMO publication admission was sent."
                    )
                committed = dispatch.committed_goal if dispatch else None
                if terminal and goal_record is not None and (committed or goal_record.is_file()):
                    try:
                        recorded_goal = self._read_owned_goal(action, goal_record)
                    except (OSError, ValueError):
                        terminal = False
                    else:
                        stop_evidence = result.get("stop_evidence")
                        reported_goal = (
                            stop_evidence.get("ros_goal_id")
                            if isinstance(stop_evidence, dict)
                            else result.get("ros_goal_id")
                        )
                        terminal = reported_goal == recorded_goal and (
                            committed is None
                            or (
                                recorded_goal == committed
                                and result.get("ros_goal_id", committed) == committed
                            )
                        )
                        if terminal:
                            self._clear_recovery_record(goal_record)
                if (
                    not terminal
                    and goal_record is not None
                    and (committed or goal_record.is_file())
                ):
                    recovery_stop = self._recover_owned_goal(action, goal_record, committed)
                    raise _LimoNavigationStopError(
                        "LIMO_NAVIGATION_STOP_UNVERIFIED",
                        "The worker exited without a terminal goal result. Recovery was requested.",
                        worker_started=True,
                        result=result
                        if committed is None
                        and isinstance(result, dict)
                        and self._is_dispatched_failure(action, result)
                        else None,
                        recovery_stop=recovery_stop,
                    )
                if not stop_requested or (scoped_cancel and process.returncode == 0 and terminal):
                    assert process.returncode is not None
                    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
                if (
                    scoped_cancel
                    and goal_record is not None
                    and process.returncode == 1
                    and not goal_record.exists()
                    and not goal_record.is_symlink()
                    and self._reports_preflight_cancellation(result)
                ):
                    # An exact preflight interruption from the owned worker,
                    # together with its absent write-ahead goal journal.
                    raise _LimoNavigationStopError(
                        "ACTION_CANCELLED_BEFORE_DISPATCH",
                        "Navigation was cancelled before recording a ROS goal.",
                    )
                if isinstance(result, dict) and self._is_dispatched_failure(action, result):
                    raise _LimoNavigationStopError(
                        "LIMO_NAVIGATION_STOP_UNVERIFIED",
                        "LIMO navigation worker was interrupted.",
                        worker_started=True,
                        result=result,
                        scoped_cancel=scoped_cancel,
                    )
                break
            raise _LimoNavigationStopError(
                "LIMO_NAVIGATION_STOP_UNVERIFIED",
                "LIMO navigation worker was interrupted or timed out without verified stop evidence.",
                worker_started=True,
                recovery_stop=(
                    self._recover_owned_goal(
                        action, goal_record, dispatch.committed_goal if dispatch else None
                    )
                    if goal_record is not None
                    and (dispatch.commit_possible if dispatch else goal_record.is_file())
                    else None
                ),
            )
        except (OSError, UnicodeError, subprocess.SubprocessError) as exc:
            if dispatch and dispatch.committed_goal and goal_record is not None:
                raise _LimoNavigationStopError(
                    "LIMO_NAVIGATION_STOP_UNVERIFIED",
                    "Worker communication failed after publication admission.",
                    worker_started=True,
                    recovery_stop=self._recover_owned_goal(
                        action, goal_record, dispatch.committed_goal
                    ),
                ) from exc
            with self._worker_lock:
                if goal_record is not None and goal_record.is_file():
                    self._stop_latched = True
            raise
        finally:
            try:
                if process.poll() is None:
                    # An unexpected I/O failure must also give the worker a chance to cancel.
                    with self._worker_lock:
                        self._stop_latched = True
                        self._request_worker_stop(worker)
                    try:
                        process.wait(timeout=self._STOP_GRACE_SEC)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=1.0)
            finally:
                if channels is not None:
                    channels[0].close()
                for pipe in (process.stdin, process.stdout, process.stderr):
                    if pipe is not None:
                        pipe.close()
                with self._worker_lock:
                    if worker.supervision_fd is not None:
                        os.close(worker.supervision_fd)
                        worker.supervision_fd = None
                    if self._active_worker is worker and process.poll() is not None:
                        self._active_worker = None

    @staticmethod
    def _reports_terminal_goal(
        action: ActionEnvelope, result: dict[str, Any], returncode: int | None
    ) -> bool:
        if returncode == 0:
            return LimoNavigationExecutor._reports_success(action, result)
        evidence = result.get("stop_evidence")
        return (
            returncode == 1
            and LimoNavigationExecutor._is_dispatched_failure(action, result)
            and "terminal_state" not in result
            and isinstance(evidence, dict)
            and limo_evidence.terminal_goal(evidence)
        )

    @staticmethod
    def _raise_preflight_fault(action: ActionEnvelope, result: object) -> None:
        """Preserve only known preflight diagnostics before any publish grant."""
        if (
            not isinstance(result, dict)
            or result.get("protocol") != "rosclaw.limo.worker.v1"
            or result.get("operation") != "NAVIGATE_TO_POSE"
            or result.get("action_id") != action.action_id
            or result.get("dispatch_phase") != "PRE_DISPATCH"
            or result.get("ok") is not False
            or result.get("accepted") is not False
            or result.get("ros_goal_id") is not None
        ):
            return
        code, sensor = result.get("error_code"), result.get("sensor")
        if sensor not in ("scan", "odometry", "map_transform", "chassis"):
            return
        if code in ("CAPABILITY_READINESS_UNAVAILABLE", "PREFLIGHT_EVIDENCE_STALE"):
            reason = "stale" if code == "PREFLIGHT_EVIDENCE_STALE" else "unavailable"
            raise _LimoNavigationStopError(
                code, f"LIMO preflight {sensor} is {reason}. No goal was published."
            )

    @staticmethod
    def _reports_preflight_cancellation(result: object) -> bool:
        # v1's preflight error has no action_id. These bytes come from the
        # single managed child bound to the action, never from a shared RPC.
        return (
            isinstance(result, dict)
            and result.get("ok") is False
            and result
            == {
                "protocol": "rosclaw.limo.worker.v1",
                "ok": False,
                "error_code": "LIMO_NAVIGATION_WORKER_FAILED",
                "error": "navigation worker interrupted before move_base dispatch",
            }
        )

    def _recover_owned_goal(
        self, action: ActionEnvelope, goal_record: Path, committed: str | None = None
    ) -> dict[str, Any]:
        with self._worker_lock:
            self._stop_latched = True
        try:
            goal_id = committed or self._read_owned_goal(action, goal_record)
        except (OSError, ValueError) as exc:
            return {"error": str(exc)[:256], "physical_stop_observed": False}
        return self._recover_recorded_goal(action.action_id, goal_id, goal_record)

    def _recover_recorded_goal(
        self, action_id: str, goal_id: str, goal_record: Path
    ) -> dict[str, Any]:
        try:
            completed = subprocess.run(
                [self.python_executable, str(self.worker_path), "--recover-goal"],
                input=json.dumps({"action_id": action_id, "ros_goal_id": goal_id}),
                capture_output=True,
                text=True,
                check=True,
                timeout=self._STOP_GRACE_SEC,
                env=LimoInitialPoseExecutor._worker_environment(self.instance.device.stable_uri),
            )
            result = decode_limo_json(completed.stdout)
            evidence = result.get("recovered_stop")
            if (
                not isinstance(evidence, dict)
                or evidence.get("action_id") != action_id
                or evidence.get("ros_goal_id") != goal_id
                or result.get("protocol") != "rosclaw.limo.worker.v1"
                or result.get("ok") is not True
            ):
                raise ValueError("Recovery reply did not match the owned goal")
            if (
                evidence.get("cancel_requested") is True
                and limo_evidence.terminal_goal(evidence)
                and self._read_goal_scope(goal_record) == (action_id, goal_id)
            ):
                self._clear_recovery_record(goal_record)
            return limo_evidence.stop_evidence(evidence)
        except (
            _LimoRosMasterMismatchError,
            OSError,
            ValueError,
            subprocess.SubprocessError,
        ) as exc:
            return {"error": str(exc)[:256], "physical_stop_observed": False}

    @staticmethod
    def _read_goal_scope(goal_record: Path) -> tuple[str, str]:
        descriptor = os.open(goal_record, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, encoding="utf-8") as record_file:
            if not stat.S_ISREG(os.fstat(record_file.fileno()).st_mode):
                raise ValueError("Invalid LIMO navigation goal record file")
            encoded = record_file.read(2049)
        record = decode_limo_json(encoded, limit=2048)
        action_id = record.get("action_id")
        goal_id = record.get("ros_goal_id")
        if (
            set(record) != {"action_id", "ros_goal_id"}
            or not isinstance(action_id, str)
            or not 0 < len(action_id) <= 256
            or not valid_goal_id(goal_id)
        ):
            raise ValueError("Invalid LIMO navigation goal identity")
        return action_id, goal_id

    def _read_owned_goal(self, action: ActionEnvelope, goal_record: Path) -> str:
        action_id, goal_id = self._read_goal_scope(goal_record)
        if action_id != action.action_id:
            raise ValueError("Recorded goal does not belong to the active action")
        return goal_id

    def _clear_recovery_record(self, goal_record: Path) -> None:
        if goal_record == self._recovery_record:
            goal_record.unlink()
            directory = os.open(goal_record.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)

    @staticmethod
    def _is_dispatched_failure(action: ActionEnvelope, result: dict[str, Any]) -> bool:
        return (
            result.get("protocol") == "rosclaw.limo.worker.v1"
            and result.get("action_id") == action.action_id
            and result.get("operation") == "NAVIGATE_TO_POSE"
            and result.get("ok") is False
            and result.get("accepted") is True
        )

    def _worker_failure_result(
        self,
        action: ActionEnvelope,
        result: object,
        message: str,
        *,
        scoped_cancel: bool = False,
    ) -> ActionExecutionResult:
        if not isinstance(result, dict) or not self._is_dispatched_failure(action, result):
            return super()._worker_failure_result(action, result, message)
        stop = limo_evidence.stop_evidence(result.get("stop_evidence"))
        goal_id = stop.get("ros_goal_id")
        cancelled = (
            scoped_cancel
            and stop["ros_goal_cancel_confirmed"]
            and stop.get("stopped_odometry") is not None
        )
        code = "LIMO_NAVIGATION_FAILED"
        if scoped_cancel:
            code = "LIMO_NAVIGATION_CANCELLED" if cancelled else "LIMO_NAVIGATION_STOP_UNVERIFIED"
        return ActionExecutionResult(
            final_state=ActionState.CANCELLED if cancelled else ActionState.FAILED,
            evidence_level=EvidenceLevel.DISPATCH_CONFIRMED,
            policy_decision={"allowed": True},
            dispatch_result={"accepted": True, "ros_goal_id": goal_id},
            verification_result={
                "success": False,
                "physical_stop_observed": False,
                "stop_evidence": stop,
            },
            errors=[
                {
                    "code": code,
                    "message": str(result.get("error") or message),
                }
            ],
        )

    def _validate_arguments(self, arguments: dict[str, Any]) -> tuple[str, str] | None:
        code = "LIMO_NAVIGATION_CONTRACT_INVALID"
        pose = arguments.get("target_pose")
        if not isinstance(pose, dict) or set(pose) != {"frame_id", "x", "y", "yaw"}:
            return code, "target_pose fields are not exact"
        if pose.get("frame_id") != "map":
            return code, "Only map-frame navigation goals are accepted"
        values = (pose.get("x"), pose.get("y"), pose.get("yaw"))
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
            return code, "Navigation pose values must be numbers"
        x, y, yaw = (float(cast(int | float, value)) for value in values)
        if not all(math.isfinite(value) for value in (x, y, yaw)):
            return code, "Navigation pose values must be finite"
        if not (-50.0 <= x <= 50.0 and -50.0 <= y <= 50.0 and -math.pi <= yaw <= math.pi):
            return code, "Navigation pose exceeds bounded map contract"
        tolerance = arguments.get("goal_tolerance")
        if not isinstance(tolerance, dict) or set(tolerance) != {"xy_m", "yaw_rad"}:
            return code, "goal_tolerance fields are not exact"
        xy_m = tolerance.get("xy_m")
        yaw_rad = tolerance.get("yaw_rad")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in (xy_m, yaw_rad)
        ):
            return code, "Goal tolerances must be numbers"
        if (
            not 0.05 <= float(cast(int | float, xy_m)) <= 0.5
            or not 0.05 <= float(cast(int | float, yaw_rad)) <= 0.8
        ):
            return code, "Goal tolerances exceed daemon bounds"
        expected = arguments.get("expected_effect")
        if expected != {
            "kind": "navigate_to_pose",
            "final_frame": "map",
            "stop_required": True,
        }:
            return code, "Expected navigation effect is not exact"
        for name in (
            "readiness_snapshot_hash",
            "route_policy_id",
            "route_policy_hash",
            "map_id",
            "map_image_hash",
        ):
            if not isinstance(arguments.get(name), str) or not arguments[name].strip():
                return code, f"{name} is required"
        return None

    def _worker_request(self, action: ActionEnvelope) -> dict[str, Any]:
        return {
            "protocol": "rosclaw.limo.worker.v1",
            "operation": "NAVIGATE_TO_POSE",
            "schema_version": self.schema,
            "action_id": action.action_id,
            "body_id": action.body_id,
            "body_snapshot_hash": action.body_snapshot_hash,
            "target_pose": action.arguments["target_pose"],
            "goal_tolerance": action.arguments["goal_tolerance"],
            "server_timeout_sec": 3.0,
            "navigation_timeout_sec": min(
                100.0, max(5.0, action.verification_policy.timeout_sec - 10.0)
            ),
            "verification_timeout_sec": 5.0,
        }

    @staticmethod
    def _reports_success(action: ActionEnvelope, result: dict[str, Any]) -> bool:
        return (
            result.get("protocol") == "rosclaw.limo.worker.v1"
            and result.get("action_id") == action.action_id
            and result.get("operation") == "NAVIGATE_TO_POSE"
            and result.get("action_server") == "/move_base"
            and result.get("ok") is True
            and result.get("accepted") is True
            and "stop_evidence" not in result
            and type(result.get("terminal_state")) is int
            and result["terminal_state"] == 3
        )

    def _validate_result(self, action: ActionEnvelope, result: dict[str, Any]) -> str | None:
        if not self._reports_success(action, result):
            return "Worker acknowledgement did not match the navigation action"
        if self._active_cancel_supported and not valid_goal_id(result.get("ros_goal_id")):
            return "Navigation worker did not identify the exact ROS goal"
        return limo_evidence.navigation_error(
            action.arguments, result, require_timestamps=self._active_cancel_supported
        )

    def _success_result(
        self, action: ActionEnvelope, result: dict[str, Any]
    ) -> ActionExecutionResult:
        motion = result["motion_evidence"]
        movement_expected = motion["movement_expected"]
        motion_observed = motion["motion_observed"]
        observation_kind = (
            "navigation_motion_observed"
            if movement_expected
            else "navigation_goal_already_satisfied"
        )
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            policy_decision={
                "allowed": True,
                "policy": self.policy_name,
                "reason": (
                    "fresh ROS preflight, bounded goal, and odometry motion checks passed"
                    if movement_expected
                    else "goal was already inside the active planner tolerance before dispatch"
                ),
            },
            authorization_decision={
                "authorized": action.authorization.approved,
                "approval_id": action.authorization.approval_id,
            },
            dispatch_result={
                "accepted": True,
                "adapter": self.instance.adapter.component_id,
                "operation": "NAVIGATE_TO_POSE",
                "action_server": "/move_base",
                "ros_goal_id": result.get("ros_goal_id"),
                "terminal_state": result["terminal_state"],
                "terminal_text": result["terminal_text"],
                "movement_expected": movement_expected,
                "motion_observed": motion_observed,
            },
            driver_ack={
                "acknowledged": True,
                "dispatched_wall_time": result["dispatched_wall_time"],
            },
            observations=[
                {
                    "kind": observation_kind,
                    "dispatched_ros_time_sec": result.get("dispatched_ros_time_sec"),
                    "target_pose": action.arguments["target_pose"],
                    "observed_final_pose": result["observed_final_pose"],
                    "preflight": result["preflight"],
                    "stopped_odometry": result["stopped_odometry"],
                    "final_transform_observation": result.get("final_transform_observation"),
                    "map_to_base_after": result["map_to_base_after"],
                    "motion_evidence": motion,
                    "completed_wall_time": result["completed_wall_time"],
                }
            ],
            verification_result={
                "success": True,
                "predicate": (
                    "move_base SUCCEEDED, final pose reached tolerance, and odometry "
                    "reported movement followed by a stop"
                    if movement_expected
                    else "goal was already inside active tolerance, move_base SUCCEEDED without "
                    "required motion, and odometry reported a stop"
                ),
                "position_error_m": result["position_error_m"],
                "yaw_error_rad": result["yaw_error_rad"],
                "movement_expected": movement_expected,
                "motion_observed": motion_observed,
                "physical_motion_independently_observed": False,
                "physical_stop_observed": False,
                "odom_translation_m": motion["odom_translation_m"],
                "odom_rotation_rad": motion["odom_rotation_rad"],
            },
        )

    def _verification_failure_result(
        self,
        action: ActionEnvelope,
        result: dict[str, Any],
        verification_error: str,
    ) -> ActionExecutionResult:
        # A task-level verification failure does not erase a valid worker ACK.
        # Preserve the fact that move_base accepted and completed the hardware
        # dispatch, while still failing closed on the requested task predicate.
        if (
            result.get("protocol") != "rosclaw.limo.worker.v1"
            or result.get("action_id") != action.action_id
            or result.get("operation") != "NAVIGATE_TO_POSE"
            or result.get("action_server") != "/move_base"
            or result.get("accepted") is not True
            or not isinstance(result.get("terminal_state"), int)
            or isinstance(result.get("terminal_state"), bool)
            or not isinstance(result.get("dispatched_wall_time"), (int, float))
            or isinstance(result.get("dispatched_wall_time"), bool)
        ):
            return super()._verification_failure_result(action, result, verification_error)

        motion = result.get("motion_evidence")
        motion = motion if isinstance(motion, dict) else {}
        motion = {**motion, "physical_motion_independently_observed": False}
        observation = {
            "kind": "navigation_verification_failed",
            "dispatched_ros_time_sec": result.get("dispatched_ros_time_sec"),
            "final_transform_observation": result.get("final_transform_observation"),
            "target_pose": action.arguments["target_pose"],
            "observed_final_pose": result.get("observed_final_pose"),
            "preflight": result.get("preflight"),
            "stopped_odometry": result.get("stopped_odometry"),
            "map_to_base_after": result.get("map_to_base_after"),
            "motion_evidence": motion,
            "completed_wall_time": result.get("completed_wall_time"),
        }
        return ActionExecutionResult(
            final_state=ActionState.FAILED,
            evidence_level=EvidenceLevel.DRIVER_CONFIRMED,
            policy_decision={
                "allowed": True,
                "policy": self.policy_name,
                "reason": "bounded navigation dispatch was allowed; task verification failed",
            },
            authorization_decision={
                "authorized": action.authorization.approved,
                "approval_id": action.authorization.approval_id,
            },
            dispatch_result={
                "accepted": True,
                "adapter": self.instance.adapter.component_id,
                "operation": "NAVIGATE_TO_POSE",
                "action_server": "/move_base",
                "terminal_state": result["terminal_state"],
                "terminal_text": result.get("terminal_text"),
                **({"ros_goal_id": result["ros_goal_id"]} if result.get("ros_goal_id") else {}),
                "movement_expected": motion.get("movement_expected"),
                "motion_observed": motion.get("motion_observed"),
            },
            driver_ack={
                "acknowledged": True,
                "dispatched_wall_time": result["dispatched_wall_time"],
            },
            observations=[observation],
            verification_result={
                "success": False,
                "predicate": verification_error,
                "position_error_m": result.get("position_error_m"),
                "yaw_error_rad": result.get("yaw_error_rad"),
                "movement_expected": motion.get("movement_expected"),
                "motion_observed": motion.get("motion_observed"),
                "physical_motion_independently_observed": False,
                "physical_stop_observed": False,
                "odom_translation_m": motion.get("odom_translation_m"),
                "odom_rotation_rad": motion.get("odom_rotation_rad"),
            },
            errors=[
                {
                    "code": "LIMO_NAVIGATION_VERIFICATION_FAILED",
                    "message": verification_error,
                }
            ],
        )


class LimoToneExecutor(_LimoFixedWorkerExecutor):
    """Daemon-owned bounded tone executor with microphone loopback verification."""

    capability_id = "limo.play_tone"
    schema = "limo.tone.v1"
    operation = "TONE"
    worker_name = "limo_tone_worker.py"
    policy_name = "robot-pack/limo-tone-v1"
    evidence_level = EvidenceLevel.TASK_VERIFIED
    argument_keys = frozenset(
        {
            "schema_version",
            "frequency_hz",
            "duration_sec",
            "volume_percent",
            "expected_effect",
        }
    )

    def _validate_arguments(self, arguments: dict[str, Any]) -> tuple[str, str] | None:
        code = "LIMO_TONE_CONTRACT_INVALID"
        frequency = arguments.get("frequency_hz")
        duration = arguments.get("duration_sec")
        volume = arguments.get("volume_percent")
        if isinstance(frequency, bool) or frequency not in {440, 660, 880}:
            return code, "frequency_hz must be one of 440, 660, or 880"
        if (
            isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not 0.2 <= float(duration) <= 1.0
        ):
            return code, "duration_sec must be within [0.2, 1.0]"
        if isinstance(volume, bool) or not isinstance(volume, int) or not 5 <= volume <= 25:
            return code, "volume_percent must be an integer within [5, 25]"
        if arguments.get("expected_effect") != {
            "kind": "speaker_tone",
            "playback_required": True,
            "mixer_restore_required": True,
            "microphone_loopback_required": True,
        }:
            return code, "Expected tone effect is not exact"
        return None

    def _worker_request(self, action: ActionEnvelope) -> dict[str, Any]:
        return {
            "protocol": "rosclaw.limo.worker.v1",
            "operation": "PLAY_TONE",
            "schema_version": self.schema,
            "action_id": action.action_id,
            "body_id": action.body_id,
            "body_snapshot_hash": action.body_snapshot_hash,
            "frequency_hz": action.arguments["frequency_hz"],
            "duration_sec": action.arguments["duration_sec"],
            "volume_percent": action.arguments["volume_percent"],
        }

    def _validate_result(self, action: ActionEnvelope, result: dict[str, Any]) -> str | None:
        if (
            result.get("protocol") != "rosclaw.limo.worker.v1"
            or result.get("action_id") != action.action_id
            or result.get("operation") != "PLAY_TONE"
            or result.get("accepted") is not True
            or result.get("mixer_restored") is not True
        ):
            return "Worker acknowledgement did not match the tone action"
        if (
            result.get("frequency_hz") != action.arguments["frequency_hz"]
            or result.get("duration_sec") != action.arguments["duration_sec"]
            or result.get("volume_percent") != action.arguments["volume_percent"]
        ):
            return "Tone playback acknowledgement parameters do not match"
        backend = result.get("playback_backend")
        device = result.get("device")
        if (
            backend not in {"alsa", "pulseaudio"}
            or not isinstance(device, str)
            or (backend == "alsa" and not device.startswith("plughw:"))
            or (backend == "pulseaudio" and not device.startswith("pulse:alsa_output.usb-"))
        ):
            return "Audio playback backend acknowledgement is missing or invalid"
        if not isinstance(result.get("frame_count"), int) or result["frame_count"] < 1:
            return "ALSA playback frame acknowledgement is missing"
        expected_peak = 0.9 * action.arguments["volume_percent"] / 100.0
        try:
            digital_peak = float(result["digital_peak_scale"])
        except (KeyError, TypeError, ValueError):
            return "Tone PCM peak acknowledgement is malformed"
        if (
            result.get("volume_mapping") != "pcm_linear_percent"
            or result.get("reference_output_gain_percent") != 100
            or not math.isclose(digital_peak, expected_peak, rel_tol=1e-9, abs_tol=1e-9)
            or not isinstance(result.get("original_output_state"), dict)
        ):
            return "Tone output-gain acknowledgement is missing or invalid"
        loopback = result.get("acoustic_loopback")
        if result.get("acoustic_loopback_detected") is not True or not isinstance(loopback, dict):
            return "Onboard microphone did not observe the requested speaker tone"
        if (
            loopback.get("detected") is not True
            or loopback.get("sensor") != "onboard_usb_microphone"
            or loopback.get("target_frequency_hz") != action.arguments["frequency_hz"]
            or loopback.get("audio_retained") is not False
            or loopback.get("audio_content_returned") is not False
            or not isinstance(loopback.get("baseline"), dict)
            or not isinstance(loopback.get("during_playback"), dict)
            or not isinstance(loopback.get("thresholds"), dict)
        ):
            return "Microphone loopback acknowledgement is missing or invalid"
        try:
            target_gain_db = float(loopback["target_gain_db"])
            observed_target_dbfs = float(loopback["during_playback"]["target_dbfs"])
            observed_prominence_db = float(loopback["during_playback"]["target_prominence_db"])
            minimum_target_dbfs = float(loopback["thresholds"]["minimum_target_dbfs"])
            minimum_gain_db = float(loopback["thresholds"]["minimum_gain_db"])
            minimum_prominence_db = float(loopback["thresholds"]["minimum_prominence_db"])
        except (KeyError, TypeError, ValueError):
            return "Microphone loopback metrics are malformed"
        if not all(
            math.isfinite(value)
            for value in (
                target_gain_db,
                observed_target_dbfs,
                observed_prominence_db,
                minimum_target_dbfs,
                minimum_gain_db,
                minimum_prominence_db,
            )
        ):
            return "Microphone loopback metrics are not finite"
        if (
            minimum_target_dbfs != -45.0
            or minimum_gain_db != 10.0
            or minimum_prominence_db != 8.0
            or observed_target_dbfs < minimum_target_dbfs
            or target_gain_db < minimum_gain_db
            or observed_prominence_db < minimum_prominence_db
        ):
            return "Microphone loopback evidence does not satisfy the fixed thresholds"
        return None

    def _success_result(
        self, action: ActionEnvelope, result: dict[str, Any]
    ) -> ActionExecutionResult:
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            policy_decision={
                "allowed": True,
                "policy": self.policy_name,
                "reason": "bounded synthesized tone and mixer-restore contract passed",
            },
            authorization_decision={
                "authorized": action.authorization.approved,
                "approval_id": action.authorization.approval_id,
            },
            dispatch_result={
                "accepted": True,
                "adapter": self.instance.adapter.component_id,
                "operation": "PLAY_TONE",
                "device": result["device"],
            },
            driver_ack={
                "acknowledged": True,
                "playback_backend": result["playback_backend"],
                "frame_count": result["frame_count"],
                "sample_rate_hz": result["sample_rate_hz"],
                "mixer_restored": True,
                "volume_mapping": result["volume_mapping"],
                "digital_peak_scale": result["digital_peak_scale"],
                "reference_output_gain_percent": result["reference_output_gain_percent"],
                "acoustic_loopback_detected": True,
            },
            observations=[
                {
                    "kind": "speaker_tone_driver_ack",
                    "frequency_hz": result["frequency_hz"],
                    "duration_sec": result["duration_sec"],
                    "volume_percent": result["volume_percent"],
                    "volume_mapping": result["volume_mapping"],
                    "digital_peak_scale": result["digital_peak_scale"],
                    "reference_output_gain_percent": result["reference_output_gain_percent"],
                    "started_wall_time": result["started_wall_time"],
                    "completed_wall_time": result["completed_wall_time"],
                    "human_hearing_confirmed": False,
                    "acoustic_loopback": result["acoustic_loopback"],
                }
            ],
            verification_result={
                "success": True,
                "predicate": (
                    "the fixed backend accepted single-stage PCM playback, the onboard "
                    "microphone observed the requested frequency above fixed thresholds, and "
                    "the prior output state was restored"
                ),
                "acoustic_output_independently_observed": True,
                "observer": "onboard_usb_microphone",
                "target_gain_db": result["acoustic_loopback"]["target_gain_db"],
                "target_dbfs": result["acoustic_loopback"]["during_playback"]["target_dbfs"],
                "target_prominence_db": result["acoustic_loopback"]["during_playback"][
                    "target_prominence_db"
                ],
                "human_hearing_confirmed": False,
            },
        )


class LimoSpeechExecutor(_LimoFixedWorkerExecutor):
    """Daemon-owned bounded TTS executor with microphone energy verification."""

    capability_id = "limo.speak_text"
    schema = "limo.speech.v1"
    operation = "SPEECH"
    worker_name = "limo_speech_worker.py"
    policy_name = "robot-pack/limo-speech-v1"
    evidence_level = EvidenceLevel.TASK_VERIFIED
    argument_keys = frozenset(
        {
            "schema_version",
            "text",
            "language",
            "volume_percent",
            "rate_wpm",
            "expected_effect",
        }
    )

    def _worker_timeout_sec(self, action: ActionEnvelope) -> float:
        # eSpeak's Mandarin voice can synthesize the bounded 80-character input
        # into substantially more than 23 seconds of PCM at the minimum allowed
        # rate.  Keep a speech-specific hard deadline that covers baseline
        # capture, worst-case bounded playback, loopback capture, and mixer
        # restoration without widening the other fixed workers.
        del action
        return 90.0

    def _validate_arguments(self, arguments: dict[str, Any]) -> tuple[str, str] | None:
        code = "LIMO_SPEECH_CONTRACT_INVALID"
        text = arguments.get("text")
        if (
            not isinstance(text, str)
            or not 1 <= len(text) <= 80
            or text != text.strip()
            or any(unicodedata.category(character).startswith("C") for character in text)
        ):
            return code, "Speech text must contain 1-80 bounded characters without controls"
        if arguments.get("language") not in {"cmn", "en"}:
            return code, "Speech language must be cmn or en"
        volume = arguments.get("volume_percent")
        rate = arguments.get("rate_wpm")
        if isinstance(volume, bool) or not isinstance(volume, int) or not 10 <= volume <= 25:
            return code, "volume_percent must be an integer within [10, 25]"
        if isinstance(rate, bool) or not isinstance(rate, int) or not 120 <= rate <= 200:
            return code, "rate_wpm must be an integer within [120, 200]"
        if arguments.get("expected_effect") != {
            "kind": "speaker_speech",
            "playback_required": True,
            "mixer_restore_required": True,
            "microphone_loopback_required": True,
            "content_recognition_required": False,
        }:
            return code, "Expected speech effect is not exact"
        return None

    def _worker_request(self, action: ActionEnvelope) -> dict[str, Any]:
        return {
            "protocol": "rosclaw.limo.worker.v1",
            "operation": "SPEAK_TEXT",
            "schema_version": self.schema,
            "action_id": action.action_id,
            "body_id": action.body_id,
            "body_snapshot_hash": action.body_snapshot_hash,
            "text": action.arguments["text"],
            "language": action.arguments["language"],
            "volume_percent": action.arguments["volume_percent"],
            "rate_wpm": action.arguments["rate_wpm"],
        }

    def _validate_result(self, action: ActionEnvelope, result: dict[str, Any]) -> str | None:
        if (
            result.get("protocol") != "rosclaw.limo.worker.v1"
            or result.get("action_id") != action.action_id
            or result.get("operation") != "SPEAK_TEXT"
            or result.get("accepted") is not True
            or result.get("mixer_restored") is not True
        ):
            return "Worker acknowledgement did not match the speech action"
        if (
            result.get("language") != action.arguments["language"]
            or result.get("volume_percent") != action.arguments["volume_percent"]
            or result.get("rate_wpm") != action.arguments["rate_wpm"]
            or result.get("text_character_count") != len(action.arguments["text"])
            or result.get("text_sha256")
            != "sha256:" + hashlib.sha256(action.arguments["text"].encode("utf-8")).hexdigest()
        ):
            return "Speech synthesis acknowledgement parameters do not match"
        backend = result.get("playback_backend")
        device = result.get("device")
        if (
            backend not in {"alsa", "pulseaudio"}
            or not isinstance(device, str)
            or (backend == "alsa" and not device.startswith("plughw:"))
            or (backend == "pulseaudio" and not device.startswith("pulse:alsa_output.usb-"))
        ):
            return "Speech audio backend acknowledgement is missing or invalid"
        if (
            not isinstance(result.get("frame_count"), int)
            or result["frame_count"] < 1
            or not isinstance(result.get("sample_rate_hz"), int)
            or result["sample_rate_hz"] < 8000
        ):
            return "Speech PCM acknowledgement is missing"
        expected_peak = round(0.9 * action.arguments["volume_percent"] / 100.0, 4)
        try:
            digital_peak = float(result["digital_peak_scale"])
        except (KeyError, TypeError, ValueError):
            return "Speech PCM peak acknowledgement is malformed"
        if (
            result.get("volume_mapping") != "normalized_pcm_linear_percent"
            or result.get("reference_output_gain_percent") != 100
            or not math.isclose(digital_peak, expected_peak, rel_tol=1e-6, abs_tol=1e-6)
            or not isinstance(result.get("original_output_state"), dict)
        ):
            return "Speech output-gain acknowledgement is missing or invalid"
        loopback = result.get("acoustic_loopback")
        if result.get("acoustic_loopback_detected") is not True or not isinstance(loopback, dict):
            return "Onboard microphone did not observe synthesized speech"
        if (
            loopback.get("detected") is not True
            or loopback.get("sensor") != "onboard_usb_microphone"
            or loopback.get("content_recognition_performed") is not False
            or loopback.get("audio_retained") is not False
            or loopback.get("audio_content_returned") is not False
            or not isinstance(loopback.get("baseline"), dict)
            or not isinstance(loopback.get("during_playback"), dict)
            or not isinstance(loopback.get("thresholds"), dict)
        ):
            return "Speech microphone loopback acknowledgement is missing or invalid"
        try:
            rms_gain = float(loopback["rms_gain_db"])
            observed_rms = float(loopback["during_playback"]["rms_dbfs"])
            minimum_rms = float(loopback["thresholds"]["minimum_rms_dbfs"])
            minimum_gain = float(loopback["thresholds"]["minimum_gain_db"])
        except (KeyError, TypeError, ValueError):
            return "Speech microphone metrics are malformed"
        if not all(
            math.isfinite(value) for value in (rms_gain, observed_rms, minimum_rms, minimum_gain)
        ):
            return "Speech microphone metrics are not finite"
        if (
            minimum_rms != -45.0
            or minimum_gain != 8.0
            or observed_rms < minimum_rms
            or rms_gain < minimum_gain
        ):
            return "Speech microphone evidence does not satisfy the fixed thresholds"
        return None

    def _success_result(
        self, action: ActionEnvelope, result: dict[str, Any]
    ) -> ActionExecutionResult:
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            policy_decision={
                "allowed": True,
                "policy": self.policy_name,
                "reason": "bounded TTS, acoustic loopback, and mixer-restore contract passed",
            },
            authorization_decision={
                "authorized": action.authorization.approved,
                "approval_id": action.authorization.approval_id,
            },
            dispatch_result={
                "accepted": True,
                "adapter": self.instance.adapter.component_id,
                "operation": "SPEAK_TEXT",
                "device": result["device"],
            },
            driver_ack={
                "acknowledged": True,
                "playback_backend": result["playback_backend"],
                "frame_count": result["frame_count"],
                "sample_rate_hz": result["sample_rate_hz"],
                "mixer_restored": True,
                "text_sha256": result["text_sha256"],
                "text_character_count": result["text_character_count"],
                "acoustic_loopback_detected": True,
            },
            observations=[
                {
                    "kind": "speaker_speech_driver_ack",
                    "language": result["language"],
                    "rate_wpm": result["rate_wpm"],
                    "volume_percent": result["volume_percent"],
                    "text_sha256": result["text_sha256"],
                    "text_character_count": result["text_character_count"],
                    "started_wall_time": result["started_wall_time"],
                    "completed_wall_time": result["completed_wall_time"],
                    "human_hearing_confirmed": False,
                    "content_recognition_performed": False,
                    "acoustic_loopback": result["acoustic_loopback"],
                }
            ],
            verification_result={
                "success": True,
                "predicate": (
                    "eSpeak-NG synthesized the approved text, the fixed USB backend completed "
                    "playback, the onboard microphone observed bounded acoustic energy, and "
                    "the prior output state was restored; linguistic content was not recognized"
                ),
                "acoustic_output_independently_observed": True,
                "content_recognition_performed": False,
                "observer": "onboard_usb_microphone",
                "rms_gain_db": result["acoustic_loopback"]["rms_gain_db"],
                "observed_rms_dbfs": result["acoustic_loopback"]["during_playback"]["rms_dbfs"],
                "human_hearing_confirmed": False,
            },
        )


class _LimoFixedWorkerShadowExecutor:
    """Contract-only SHADOW preview for a fixed LIMO worker."""

    def __init__(self, validator: _LimoFixedWorkerExecutor) -> None:
        self.validator = validator

    def __call__(self, action: ActionEnvelope) -> ActionExecutionResult:
        contract_error = self.validator._validate_action(action, require_authorization=False)
        if contract_error is not None:
            return _failed_result(contract_error[0], contract_error[1])
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=self.validator.evidence_level,
            policy_decision={
                "allowed": True,
                "policy": self.validator.policy_name,
                "reason": "fixed-operation contract is valid for SHADOW preview",
            },
            authorization_decision={"authorized": False, "required": False},
            dispatch_result={
                "accepted": True,
                "shadow": True,
                "operation": f"VALIDATE_{self.validator.operation}",
                "hardware_dispatched": False,
            },
            driver_ack={"acknowledged": True, "shadow": True},
            observations=[
                {
                    "kind": f"{self.validator.operation.lower()}_contract_preview",
                    "arguments": action.arguments,
                    "hardware_observed": False,
                }
            ],
            verification_result={
                "success": True,
                "predicate": "exact fixed-operation contract validated without worker dispatch",
            },
        )


class LimoNavigationShadowExecutor(_LimoFixedWorkerShadowExecutor):
    def __init__(self, instance: RobotInstanceConfig, *, adapter_source: Path) -> None:
        super().__init__(LimoNavigationExecutor(instance, adapter_source=adapter_source))


class LimoToneShadowExecutor(_LimoFixedWorkerShadowExecutor):
    def __init__(self, instance: RobotInstanceConfig, *, adapter_source: Path) -> None:
        super().__init__(LimoToneExecutor(instance, adapter_source=adapter_source))


class LimoSpeechShadowExecutor(_LimoFixedWorkerShadowExecutor):
    def __init__(self, instance: RobotInstanceConfig, *, adapter_source: Path) -> None:
        super().__init__(LimoSpeechExecutor(instance, adapter_source=adapter_source))


# This legacy Pack predates manifest observation declarations. Only its
# audited worker may provide diagnostics. Future Packs use signed contracts.
_LIMO_SCAN_PACK_DIGEST = "sha256:a33ea6258d68762110e0c145dbacd023dc311be0083419fdefd362ec332dc77b"


def _claim_device(
    instance: RobotInstanceConfig, claims: contextlib.ExitStack
) -> Callable[[], None]:
    """Exclude other local control daemons before driver registration or goal recovery."""
    device = instance.device
    keys = [f"serial:{device.type}:{device.serial}"]
    endpoint = urlsplit(device.stable_uri)
    if endpoint.scheme == "ros1":
        # Limo workers use global move_base topics. The display path and
        # instance id do not partition a ROS master.
        host = (endpoint.hostname or "").rstrip(".")
        if not host:
            raise RobotPackRuntimeError("Invalid bound ROS endpoint")
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            host = host.encode("idna").decode().lower()
        else:
            if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
                ip = ip.ipv4_mapped
            host = "localhost" if ip.is_loopback else ip.compressed
        keys.append(f"ros1:{host}:{endpoint.port or 11311}")
    handles = []
    owner_pid = os.getpid()
    for key in keys:
        name = hashlib.sha256(key.encode()).hexdigest()
        # Linux abstract names span UIDs, homes and private tmp dirs
        # within the same network namespace. Never listen or read.
        handle = claims.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM))
        try:
            handle.bind(b"\x00rosclaw.device." + name.encode())
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                raise RobotPackRuntimeError(
                    "DEVICE_ALREADY_OWNED: another process holds this device or ROS master"
                ) from exc
            raise RobotPackRuntimeError("Cannot claim exclusive device ownership") from exc
        handles.append(handle)

    def check_ownership() -> None:
        if os.getpid() != owner_pid or any(sock.fileno() < 0 for sock in handles):
            raise RobotPackRuntimeError("Lost Robot Pack device ownership")

    return check_ownership


def load_daemon_robot_pack(
    runtime: Any,
    *,
    robot_id: str,
    home: str | Path | None = None,
    observe_only: str | None = None,
) -> dict[str, Any] | None:
    """Load exactly one configured Pack instance into a daemon Runtime."""

    if hasattr(runtime, "check_robot_pack_ownership"):
        raise RobotPackRuntimeError("Runtime already bound to a Pack. Start a fresh runtime.")
    resolved_home = resolve_home(str(home) if home is not None else None)
    with contextlib.ExitStack() as claims:
        result = _register_pack(runtime, resolved_home, robot_id, observe_only, claims)
        if result is not None and not observe_only:
            runtime.resources.enter_context(claims.pop_all())
        return result


def _register_pack(
    runtime: Any,
    resolved_home: Path,
    robot_id: str,
    observe_only: str | None,
    claims: contextlib.ExitStack,
) -> dict[str, Any] | None:
    instances_root = resolved_home / "robots" / "instances"
    config_path = instances_root / f"{robot_id}.yaml"
    if instances_root.is_symlink() or config_path.is_symlink():
        raise RobotPackRuntimeError("Configured Robot Pack instance cannot be a symbolic link")
    if not config_path.is_file():
        if observe_only:
            raise RobotPackRuntimeError("Observation requires a configured instance")
        return None
    try:
        instance = RobotInstanceConfig.from_path(config_path)
        store = RobotPackStore(resolved_home)
        record, _ = store.resolve_installed(instance.pack.ref)
    except Exception as exc:  # noqa: BLE001 - configured state must fail daemon startup
        raise RobotPackRuntimeError(f"Configured Robot Pack cannot be loaded: {exc}") from exc

    verification = verify_robot_pack(record.path)
    manifest = verification.manifest
    errors = record.binding_errors(verification)
    if errors or manifest is None:
        raise RobotPackRuntimeError(
            "Configured Robot Pack failed trusted integrity verification: " + "; ".join(errors)
        )
    try:
        resolver, effective = require_bound_body(
            resolved_home, instance, manifest, record.manifest_digest
        )
    except RobotInstanceError as exc:
        raise RobotPackRuntimeError(str(exc)) from exc
    if manifest.safety.agent_southbound_access != "daemon_only":
        raise RobotPackRuntimeError("Robot Pack does not require daemon-only Agent access")
    if manifest.safety.actuation == "forbidden" and any(
        capability.safety_class != "read_only" for capability in manifest.capabilities
    ):
        raise RobotPackRuntimeError("Actuation-forbidden Pack exposes a non-read-only capability")

    current_adapter, adapter_source = resolve_adapter_source(manifest, resolved_home)
    if (
        instance.adapter.status != "installed"
        or current_adapter.status != "installed"
        or adapter_source is None
        or not current_adapter.server_name
        or current_adapter.server_name != instance.adapter.server_name
    ):
        raise RobotPackRuntimeError(
            "Configured Robot Pack adapter binding is missing or no longer matches its locked revision"
        )

    loader_contract_ok, loader_contract_errors = validate_daemon_loader_contract(manifest)
    if not loader_contract_ok:
        raise RobotPackRuntimeError("; ".join(loader_contract_errors))
    check_ownership = None if observe_only else _claim_device(instance, claims)
    # Keep even a partially populated gateway tied to this claim. A failed
    # registration closes the handles and prevents later supervisor reuse.
    runtime.check_robot_pack_ownership = check_ownership
    capabilities = _load_capability_descriptors(manifest, Path(record.path))
    preflight = {}
    if any(capability.preflight_verification for capability in manifest.capabilities):
        try:
            calibration = json.dumps(
                resolver.get_calibration().to_dict(),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError) as exc:
            raise RobotPackRuntimeError(
                "Cannot bind verification to configured calibration"
            ) from exc
        calibration_digest = hashlib.sha256(calibration).hexdigest()
        preflight = {
            capability.id: PreflightEvidenceGuard(
                tuple(capability.preflight_verification),
                body_id=instance.instance_id,
                body_snapshot_hash=instance.body_snapshot_hash,
                pack_manifest_digest=instance.pack.manifest_digest,
                calibration_digest=calibration_digest,
            )
            for capability in manifest.capabilities
            if capability.preflight_verification
        }
        for capability_id, guard in preflight.items():
            runtime.action_gateway.require_preflight_evidence(capability_id, guard)

    if observe_only:
        if observe_only == "limo-diagnostics":
            if not manifest.observation or not manifest.observation.diagnostics_protocol:
                raise RobotPackRuntimeError("Missing signed Limo diagnostics protocol")
        elif observe_only != "limo-scan" or verification.manifest_digest != _LIMO_SCAN_PACK_DIGEST:
            raise RobotPackRuntimeError("This observation requires the signed Limo 0.1.32 Pack")
        for descriptor in capabilities.values():
            descriptor["unavailable_modes"] = {
                mode: {
                    "code": "OBSERVATION_ONLY",
                    "message": "This daemon only reports sensor diagnostics.",
                }
                for mode in descriptor["supported_modes"]
            }
            descriptor["supported_modes"] = []
    registered: list[str] = []
    navigation_recovery: dict[str, Any] | None = None
    for capability in () if observe_only else manifest.capabilities:
        if capability.id == "camera.capture_rgbd" and capability.safety_class == "read_only":
            executor: Any = RealSenseCaptureExecutor(instance, home=resolved_home)

            def verify_rgbd_receipt(
                receipt: dict[str, Any], *, planes: dict[str, bytes] | None = None
            ) -> dict[str, Any]:
                from rosclaw.robot_pack.verification import recheck_capture

                return recheck_capture(receipt, instance, resolved_home, planes=planes)

            runtime.verify_rgbd_receipt = verify_rgbd_receipt
        elif capability.id == "limo.set_initial_pose" and capability.safety_class == "actuation":
            executor = LimoInitialPoseExecutor(
                instance,
                adapter_source=adapter_source,
            )
            runtime.action_gateway.register_executor(
                capability.id,
                ExecutionMode.SHADOW,
                LimoInitialPoseShadowExecutor(
                    instance,
                    adapter_source=adapter_source,
                ),
            )
            registered.append(f"{capability.id}:SHADOW")
        elif capability.id == "limo.navigate_to_pose" and capability.safety_class == "actuation":
            runtime.action_gateway.register_executor(
                capability.id,
                ExecutionMode.SHADOW,
                LimoNavigationShadowExecutor(instance, adapter_source=adapter_source),
            )
            registered.append(f"{capability.id}:SHADOW")
            descriptor = capabilities[capability.id]
            qualified = (
                capability.active_cancel_protocol == "limo.move_base.cancel.v2"
                and manifest.component(manifest.adapter.component_id).version
                in _QUALIFIED_LIMO_DISPATCH_REVISIONS
            )
            driver = None
            if qualified or capability.active_cancel_protocol == "limo.move_base.cancel.v1":
                # Preserve stop and exact-goal recovery on upgrades from v1.
                # Its signal can race the worker's final check before publish.
                identity = f"{instance.instance_id}\x00{instance.device.stable_uri}".encode()
                device_key = hashlib.sha256(identity).hexdigest()
                recovery_record = (
                    resolved_home / "robots" / "limo-goal-recovery" / f"{device_key}.json"
                )
                driver = LimoNavigationExecutor(
                    instance,
                    adapter_source=adapter_source,
                    active_cancel_supported=True,
                    recovery_record=recovery_record,
                    publication_revision=manifest.component(manifest.adapter.component_id).version
                    if qualified
                    else None,
                )
                runtime.register_driver(capability.id, driver)
                if not qualified:
                    navigation_recovery = driver.reconcile_interrupted_goal()
            if not qualified or driver is None:
                descriptor["supported_modes"] = ["SHADOW"]
                descriptor["unavailable_modes"] = {
                    "REAL": {
                        "code": "LIMO_NAVIGATION_CANCEL_PROTOCOL_REQUIRED",
                        "message": "REAL navigation requires a qualified atomic goal-publish protocol.",
                    }
                }
                continue
            executor = driver
        elif capability.id == "limo.play_tone" and capability.safety_class == "actuation":
            executor = LimoToneExecutor(instance, adapter_source=adapter_source)
            runtime.action_gateway.register_executor(
                capability.id,
                ExecutionMode.SHADOW,
                LimoToneShadowExecutor(instance, adapter_source=adapter_source),
            )
            registered.append(f"{capability.id}:SHADOW")
        elif capability.id == "limo.speak_text" and capability.safety_class == "actuation":
            executor = LimoSpeechExecutor(instance, adapter_source=adapter_source)
            runtime.action_gateway.register_executor(
                capability.id,
                ExecutionMode.SHADOW,
                LimoSpeechShadowExecutor(instance, adapter_source=adapter_source),
            )
            registered.append(f"{capability.id}:SHADOW")
        else:
            raise RobotPackRuntimeError(
                f"No daemon-side executor is implemented for Pack capability {capability.id!r}"
            )
        runtime.action_gateway.register_executor(
            capability.id,
            ExecutionMode.REAL,
            executor,
        )
        registered.append(f"{capability.id}:REAL")

    status = {
        "loaded": True,
        "instance_id": instance.instance_id,
        "pack_ref": record.ref,
        "manifest_digest": record.manifest_digest,
        "signature_status": verification.signature_status,
        "support_tier": record.support_tier,
        "body_snapshot_hash": instance.body_snapshot_hash,
        "frames": sorted(effective.frames),
        "adapter_status": current_adapter.status,
        "adapter_revision": manifest.component(manifest.adapter.component_id).version,
        "device": {
            "type": instance.device.type,
            "model": instance.device.model,
            "stable_uri": instance.device.stable_uri,
        },
        "registered_executors": registered,
        "safety": instance.safety,
    }
    if navigation_recovery is not None:
        status["interrupted_navigation_recovery"] = navigation_recovery
    if preflight:
        status["preflight_calibration_digest"] = calibration_digest
    if observe_only:
        status["observe_only"] = observe_only
        status["safety"] = {**instance.safety, "actuation": "forbidden"}
        status["observation"] = _configure_limo_observation(
            runtime, instance, manifest, adapter_source, observer=observe_only
        )
    elif manifest.observation is not None:
        if not any(capability.id.startswith("limo.") for capability in manifest.capabilities):
            raise RobotPackRuntimeError("Limo observation requires the locked Limo adapter")
        status["observation"] = _configure_limo_observation(
            runtime, instance, manifest, adapter_source
        )

    def check_binding() -> None:
        if check_ownership is not None:
            check_ownership()
        # No device calls, registration, installation or recovery here. Retain
        # the original drivers so cancellation still targets the owned goal.
        store.check_pinned(record)
        binding, source = resolve_adapter_source(manifest, resolved_home)
        if binding != instance.adapter or source != adapter_source:
            raise RobotPackRuntimeError("Adapter no longer matches the loaded Pack")
        if RobotInstanceConfig.from_path(config_path) != instance:
            raise RobotPackRuntimeError("Configured instance changed")
        require_bound_body(resolved_home, instance, manifest, record.manifest_digest)

    runtime.check_robot_pack_binding = check_binding
    runtime.robot_pack_capabilities = capabilities
    runtime.robot_pack_status = status
    return status


def _load_capability_descriptors(
    manifest: RobotPackManifest, root: Path
) -> dict[str, dict[str, Any]]:
    components = {
        component.ref.removeprefix("rosclaw://capability/").split("@", 1)[0]: component
        for component in manifest.components
        if component.kind == "capability" and component.path is not None
    }
    descriptors = {}
    for capability in manifest.capabilities:
        component = components.get(capability.id)
        if component is None or component.path is None:
            raise RobotPackRuntimeError(f"Missing signed descriptor for {capability.id}")
        try:
            raw = (root / component.path).read_bytes()
            if f"sha256:{hashlib.sha256(raw).hexdigest()}" != component.digest:
                raise ValueError("descriptor digest mismatch")
            descriptor = load_unique_yaml(raw, plain=True)
            if (
                not isinstance(descriptor, dict)
                or descriptor.get("schema_version") != "rosclaw.capability.v1"
                or descriptor.get("id") != capability.id
                or not isinstance(descriptor.get("input"), dict)
                or not isinstance(descriptor.get("evidence"), dict)
                or descriptor["evidence"].get("minimum") != capability.required_evidence
            ):
                raise ValueError("invalid capability input contract")
            input_validator(descriptor["input"])
        except (
            OSError,
            TypeError,
            ValueError,
            RecursionError,
            ArithmeticError,
            yaml.YAMLError,
        ) as exc:
            raise RobotPackRuntimeError(
                f"Invalid signed descriptor for {capability.id}: {exc}"
            ) from exc
        descriptors[capability.id] = {
            "title": capability.title,
            "safety_class": capability.safety_class,
            "supported_modes": sorted(capability.execution_modes),
            "input_schema": descriptor["input"],
            "contract_ref": component.ref,
            "contract_digest": component.digest,
            "adapter_component_id": capability.adapter_component_id,
            "required_evidence": capability.required_evidence,
        }
        if capability.preflight_verification:
            descriptors[capability.id]["preflight_verification"] = [
                requirement.model_dump() for requirement in capability.preflight_verification
            ]
    return descriptors


def _configure_limo_observation(
    runtime: Any,
    instance: RobotInstanceConfig,
    manifest: RobotPackManifest,
    source: Path,
    *,
    observer: str | None = None,
) -> dict[str, str]:
    from rosclaw.robot_pack.limo_observation import (
        LimoDiagnosticsCollector,
        LimoPoseCollector,
        LimoScanCollector,
        observation_master_uri,
    )

    if observer == "limo-scan":
        collector_class = LimoScanCollector
        protocol = LimoScanCollector.request["protocol"]
        max_age_ms = LimoScanCollector.max_age_ms
    else:
        contract = manifest.observation
        assert contract is not None
        max_age_ms = contract.max_age_ms
        if observer == "limo-diagnostics":
            assert contract.diagnostics_protocol
            protocol = contract.diagnostics_protocol
            collector_class = LimoDiagnosticsCollector
            max_age_ms = min(max_age_ms, LimoScanCollector.max_age_ms)
        else:
            protocol = contract.protocol
            collector_class = LimoPoseCollector
    environment = LimoInitialPoseExecutor._worker_environment()
    environment.pop("ROSCLAW_LIMO_PULSE_SERVER", None)
    # Keep the Melodic Python 2 modules out of the Python 3 daemon.
    if environment.get("ROS_DISTRO") == "melodic":
        environment["PYTHONPATH"] = "/opt/ros/melodic/lib/python2.7/dist-packages"
        environment["LD_LIBRARY_PATH"] = "/opt/ros/melodic/lib"
    master = observation_master_uri(instance.device.stable_uri, environment.get("ROS_MASTER_URI"))
    if master is None:
        return {"protocol": protocol, "status": "endpoint_unconfigured_or_mismatched"}
    revision = manifest.component(manifest.adapter.component_id).version
    if revision is None:
        raise RobotPackRuntimeError("Limo observation has no locked adapter revision")
    try:
        collector = collector_class(
            instance.instance_id,
            source,
            revision,
            max_age_ms=max_age_ms,
            python_executable="/usr/bin/python2",
            environment=environment,
        )
        runtime.configure_read_only_sense(collector, max_age_ms=max_age_ms)
    except (ValueError, RuntimeError) as exc:
        raise RobotPackRuntimeError(str(exc)) from exc
    return {"protocol": protocol, "status": "configured"}


def _failed_result(
    code: str,
    message: str,
    *,
    output_dir: Path | None = None,
) -> ActionExecutionResult:
    return ActionExecutionResult(
        final_state=ActionState.FAILED,
        evidence_level=EvidenceLevel.REQUESTED,
        policy_decision={"allowed": False, "reason": message},
        dispatch_result={"accepted": False},
        errors=[{"code": code, "message": message}],
        artifact_directory=str(output_dir) if output_dir else None,
    )


__all__ = [
    "LimoInitialPoseExecutor",
    "LimoInitialPoseShadowExecutor",
    "RealSenseCaptureExecutor",
    "RobotPackRuntimeError",
    "load_daemon_robot_pack",
]
