"""
ROSClaw Digital Twin Firewall - MuJoCo-based physics validation.

This optional preview checks trajectories in a given MuJoCo model. Its
results grant no authority to operate hardware.
"""

import functools
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeVar

import mujoco
import numpy as np

F = TypeVar("F", bound=Callable[..., Any])

logger = logging.getLogger("rosclaw.firewall.decorator")


class SafetyLevel(Enum):
    """Safety validation levels."""

    STRICT = "strict"  # Reject any collision or limit exceedance
    MODERATE = "moderate"  # Allow minor contact, reject severe violations
    LENIENT = "lenient"  # Warn but allow execution


@dataclass(frozen=True)
class ValidationResult:
    """Result of physics validation."""

    is_safe: bool
    collision_detected: bool
    joint_limit_violated: bool
    torque_limit_exceeded: bool
    max_predicted_torque: float
    min_distance_to_collision: float
    simulation_steps: int
    violation_details: list[str]

    def to_dict(self) -> dict:
        def finite(value: float) -> float | None:
            return value if math.isfinite(value) else None

        return {
            "is_safe": self.is_safe,
            "collision_detected": self.collision_detected,
            "joint_limit_violated": self.joint_limit_violated,
            "torque_limit_exceeded": self.torque_limit_exceeded,
            "max_predicted_torque": finite(self.max_predicted_torque),
            "min_distance_to_collision": finite(self.min_distance_to_collision),
            "simulation_steps": self.simulation_steps,
            "violation_details": self.violation_details,
        }


class DigitalTwinFirewall:
    """
    MuJoCo-based Digital Twin for trajectory validation.

    Loads robot MJCF/URDF models and simulates trajectories to detect:
    - Self-collisions and environment collisions
    - Joint limit violations
    - Torque limit exceedances
    - Instability or divergence

    Example:
        firewall = DigitalTwinFirewall("ur5e.xml")

        result = firewall.validate_trajectory([np.zeros(firewall.nu)])
    """

    def __init__(
        self,
        model_path: str,
        torque_limits: dict[str, float] | None = None,
        joint_limits: dict[str, tuple[float, float]] | None = None,
        safety_margin: float = 0.05,  # 5% safety margin
        sim_steps_per_check: int = 100,
    ):
        """
        Initialize Digital Twin with MuJoCo model.

        Args:
            model_path: Path to MJCF or URDF file
            torque_limits: Dict of joint_name -> max_torque (Nm)
            joint_limits: Dict of joint_name -> (min, max) in radians
            safety_margin: Safety margin as fraction (0.05 = 5%)
            sim_steps_per_check: Physics steps to simulate per command
        """
        self.model_path = model_path
        if not math.isfinite(safety_margin) or not 0 <= safety_margin < 0.5:
            raise ValueError("safety_margin must be in [0, 0.5)")
        if type(sim_steps_per_check) is not int or sim_steps_per_check < 1:
            raise ValueError("sim_steps_per_check must be a positive integer")
        self.safety_margin = safety_margin
        self.sim_steps_per_check = sim_steps_per_check

        # Load MuJoCo model
        self._load_model()

        # Override limits if provided; otherwise keep model-extracted limits
        self.torque_limits = dict(torque_limits or {})
        self.joint_limits.update(joint_limits or {})
        if (self.torque_limits.keys() | self.joint_limits.keys()) - set(self.joint_names):
            raise ValueError("limits refer to an unknown joint")
        if any(not math.isfinite(v) or v <= 0 for v in self.torque_limits.values()):
            raise ValueError("torque limits must be finite and positive")
        for name, (lo, hi) in self.joint_limits.items():
            if not math.isfinite(lo) or not math.isfinite(hi) or lo >= hi:
                raise ValueError("joint limits must be finite and ordered")
            if int(self.model.jnt_type[self.joint_names.index(name)]) == int(
                mujoco.mjtJoint.mjJNT_FREE
            ):
                raise ValueError("free joints do not have scalar position limits")

    def _load_model(self) -> None:
        """Load MuJoCo model from file."""
        try:
            if self.model_path.endswith((".xml", ".mjcf")) or self.model_path.endswith(".urdf"):
                self.model = mujoco.MjModel.from_xml_path(self.model_path)
            else:
                raise ValueError(f"Unsupported model format: {self.model_path}")

            self.data = mujoco.MjData(self.model)

            # Extract joint info
            self.nq = self.model.nq  # Number of position coordinates
            self.nv = self.model.nv  # Number of velocity coordinates
            self.nu = self.model.nu  # Number of actuators

            # Get joint names
            self.joint_names = []
            for i in range(self.model.njnt):
                joint_id = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
                self.joint_names.append(joint_id or f"joint[{i}]")
            if len(set(self.joint_names)) != self.model.njnt:
                raise ValueError("ambiguous unnamed joint identifier")

            # Auto-extract joint limits from model (fixes P0 bug where validate_trajectory
            # skipped all checks when joint_limits not manually provided)
            self.joint_limits = {}
            for i in range(self.model.njnt):
                name = self.joint_names[i]
                if not self.model.jnt_limited[i]:
                    continue
                lo, hi = self.model.jnt_range[i]
                self.joint_limits[name] = (float(lo), float(hi))

            logger.info("Loaded model: %s", self.model_path)
            logger.info("Joints: %s", self.joint_names)
            logger.info("Auto-extracted limits: %d joints", len(self.joint_limits))
            logger.info("DOF: nq=%d, nv=%d, nu=%d", self.nq, self.nv, self.nu)

        except Exception as e:
            raise RuntimeError(f"Failed to load MuJoCo model: {e}") from e

    def reset(self) -> None:
        """Reset simulation to initial state."""
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def set_joint_positions(self, positions: np.ndarray) -> None:
        """Set joint positions in simulation."""
        if len(positions) != self.nq:
            raise ValueError(f"Expected {self.nq} positions, got {len(positions)}")
        self.data.qpos[:] = self._pose(positions)
        mujoco.mj_forward(self.model, self.data)

    def set_joint_velocities(self, velocities: np.ndarray) -> None:
        """Set joint velocities in simulation."""
        if len(velocities) != self.nv:
            raise ValueError(f"Expected {self.nv} velocities, got {len(velocities)}")
        self.data.qvel[:] = self._vector(velocities, self.nv)

    def apply_control(self, ctrl: np.ndarray) -> None:
        """Apply control signals to actuators."""
        if len(ctrl) != self.nu:
            raise ValueError(f"Expected {self.nu} controls, got {len(ctrl)}")
        self.data.ctrl[:] = self._controls(ctrl)

    def step(self, n_steps: int = 1) -> None:
        """Step physics simulation forward."""
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)

    def check_collision(self) -> tuple[bool, float]:
        """
        Check for collisions in current state.

        Returns:
            (collision_detected, min_distance)
        """
        # mj_step leaves derived positions at the start of the integration step.
        mujoco.mj_fwdPosition(self.model, self.data)

        collision_detected = False
        min_distance = float("inf")

        # Check all contacts
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            # An exactly flush floor can round to -7e-18 m during rotation.
            # Keep this tolerance at floating-point roundoff, in metres.
            if contact.dist < -32 * math.ulp(1.0):
                collision_detected = True
            min_distance = min(min_distance, abs(contact.dist))

        return collision_detected, min_distance

    def _position(self, qpos: np.ndarray, joint: int) -> float:
        address = self.model.jnt_qposadr[joint]
        if int(self.model.jnt_type[joint]) == int(mujoco.mjtJoint.mjJNT_BALL):
            quat = qpos[address : address + 4]
            if not math.isclose(float(np.linalg.norm(quat)), 1.0, abs_tol=1e-6):
                return math.nan
            # q and -q represent the same rotation. MuJoCo limits the angle.
            return 2 * math.atan2(float(np.linalg.norm(quat[1:])), abs(float(quat[0])))
        return float(qpos[address])

    def check_joint_limits(self) -> tuple[bool, list[str]]:
        """
        Check if any joint exceeds its limits.

        Returns:
            (limit_violated, violation_details)
        """
        limit_violated = False
        violations = []
        if not np.isfinite(self.data.qpos).all():
            return True, ["non-finite joint position"]

        for i, joint_name in enumerate(self.joint_names):
            if joint_name not in self.joint_limits:
                continue

            qpos = self._position(self.data.qpos, i)
            min_limit, max_limit = self.joint_limits[joint_name]

            # Apply safety margin
            margin = (max_limit - min_limit) * self.safety_margin
            # Identity is the center of the ball's allowed rotation cone.
            ball = int(self.model.jnt_type[i]) == int(mujoco.mjtJoint.mjJNT_BALL)
            lower = min_limit if ball else min_limit + margin

            if not math.isfinite(qpos):
                limit_violated = True
                violations.append(f"Joint {joint_name}: invalid orientation")
            elif qpos < lower:
                limit_violated = True
                violations.append(f"Joint {joint_name}: {qpos:.4f} < {lower:.4f} (min)")
            elif qpos > max_limit - margin:
                limit_violated = True
                violations.append(
                    f"Joint {joint_name}: {qpos:.4f} > {max_limit - margin:.4f} (max)"
                )

        return limit_violated, violations

    def check_torque_limits(self) -> tuple[bool, float, list[str]]:
        """
        Check if any joint torque exceeds limits.

        Returns:
            (limit_exceeded, max_torque, violation_details)
        """
        limit_exceeded = False
        max_torque = 0.0
        violations = []

        # qfrc_actuator is indexed by velocity DOF, not by actuator or joint.
        forces = self.data.qfrc_actuator
        if not np.isfinite(forces).all():
            return True, math.inf, ["non-finite actuator force"]
        for i, joint_name in enumerate(self.joint_names):
            start = self.model.jnt_dofadr[i]
            end = self.model.jnt_dofadr[i + 1] if i + 1 < self.model.njnt else self.nv
            torque = float(np.max(np.abs(forces[start:end])))
            max_torque = max(max_torque, torque)
            if joint_name in self.torque_limits:
                limit = self.torque_limits[joint_name] * (1 - self.safety_margin)
                if torque > limit:
                    limit_exceeded = True
                    violations.append(
                        f"Joint {joint_name}: torque {torque:.2f} Nm > limit {limit:.2f} Nm"
                    )

        return limit_exceeded, max_torque, violations

    @staticmethod
    def _vector(values: np.ndarray, size: int) -> np.ndarray:
        vector = np.asarray(values)
        if vector.shape != (size,) or vector.dtype.kind not in "iuf":
            raise ValueError(f"expected exactly {size} finite real values")
        vector = vector.astype(np.float64, copy=False)
        if not np.isfinite(vector).all():
            raise ValueError(f"expected exactly {size} finite real values")
        return vector

    def _pose(self, values: np.ndarray) -> np.ndarray:
        pose = self._vector(values, self.nq)
        for i, start in enumerate(self.model.jnt_qposadr):
            kind = int(self.model.jnt_type[i])
            if kind == int(mujoco.mjtJoint.mjJNT_FREE):
                start += 3
            elif kind != int(mujoco.mjtJoint.mjJNT_BALL):
                continue
            if not math.isclose(float(np.linalg.norm(pose[start : start + 4])), 1, abs_tol=1e-6):
                raise ValueError(f"invalid quaternion for {self.joint_names[i]}")
        return pose

    def _controls(self, values: np.ndarray) -> np.ndarray:
        controls = self._vector(values, self.nu)
        lo, hi = self.model.actuator_ctrlrange.T
        if np.any(self.model.actuator_ctrllimited & ((controls < lo) | (controls > hi))):
            raise ValueError("control exceeds actuator range")
        return controls

    def _control_joints(self) -> list[int]:
        joints = []
        for actuator in range(self.nu):
            joint = int(self.model.actuator_trnid[actuator, 0])
            if (
                int(self.model.actuator_trntype[actuator]) != int(mujoco.mjtTrn.mjTRN_JOINT)
                or int(self.model.jnt_type[joint])
                not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
                or joint in joints
                or self.model.actuator_gear[actuator, 0] != 1
            ):
                raise ValueError(
                    "non-scalar or coupled transmission requires explicit control_inputs"
                )
            joints.append(joint)
        return joints

    def validate_trajectory(
        self,
        trajectory: list[np.ndarray],
        control_inputs: list[np.ndarray] | None = None,
        time_step: float = 0.001,
        safety_level: SafetyLevel = SafetyLevel.STRICT,
    ) -> ValidationResult:
        """
        Validate a complete trajectory through MuJoCo simulation.

        Args:
            trajectory: Scalar targets in actuator order. With explicit controls,
                supply full model qpos vectors instead.
            control_inputs: Optional complete sequence in actuator order.
            time_step: Retained for compatibility. The model supplies the timestep.
            safety_level: Strictness of validation

        Returns:
            ValidationResult with safety assessment
        """
        self.reset()

        if control_inputs is not None and len(control_inputs) != len(trajectory):
            raise ValueError("each target must have exactly one control vector")
        if len(trajectory) and self.nu == 0:
            raise ValueError("trajectory preview requires actuators")
        joints = self._control_joints() if control_inputs is None else list(range(self.model.njnt))
        commands = []
        for step_idx, target_pos in enumerate(trajectory):
            target = (
                self._vector(target_pos, self.nu)
                if control_inputs is None
                else self._pose(target_pos)
            )
            for index, joint in enumerate(joints):
                joint_name = self.joint_names[joint]
                if joint_name not in self.joint_limits:
                    continue
                target_qpos = (
                    target[index] if control_inputs is None else self._position(target, joint)
                )
                min_limit, max_limit = self.joint_limits[joint_name]
                if not min_limit <= target_qpos <= max_limit:
                    return ValidationResult(
                        is_safe=False,
                        collision_detected=False,
                        joint_limit_violated=True,
                        torque_limit_exceeded=False,
                        max_predicted_torque=0.0,
                        min_distance_to_collision=float("inf"),
                        simulation_steps=0,
                        violation_details=[
                            f"Step {step_idx}: Joint {joint_name} target position {target_qpos:.4f} "
                            f"exceeds limits [{min_limit:.4f}, {max_limit:.4f}]"
                        ],
                    )
            commands.append(
                self._controls(target if control_inputs is None else control_inputs[step_idx])
            )

        collision_detected = False
        joint_limit_violated = False
        torque_limit_exceeded = False
        max_torque = 0.0
        min_distance = float("inf")
        all_violations = []
        total_steps = 0

        for step_idx, command in enumerate(commands):
            self.data.ctrl[:] = command
            # A short transient can disappear before the next command arrives.
            for _ in range(self.sim_steps_per_check):
                self.step()
                total_steps += 1
                if (
                    np.any(self.data.warning.number)
                    or not np.isfinite(self.data.qvel).all()
                    or not np.isfinite(self.data.qpos).all()
                ):
                    raise ValueError("unstable simulation or MuJoCo warning")
                contact, distance = self.check_collision()
                min_distance = min(min_distance, distance)
                j_bad, joint_details = self.check_joint_limits()
                t_bad, peak, torque_details = self.check_torque_limits()
                max_torque = max(max_torque, peak)
                # Retain the first witness per category. Bound the report even
                # when a lenient preview continues through sustained contact.
                if contact and not collision_detected:
                    all_violations.append(f"Step {step_idx}: Collision detected")
                if j_bad and not joint_limit_violated:
                    all_violations.extend(f"Step {step_idx}: {v}" for v in joint_details)
                if t_bad and not torque_limit_exceeded:
                    all_violations.extend(f"Step {step_idx}: {v}" for v in torque_details)
                collision_detected |= contact
                joint_limit_violated |= j_bad
                torque_limit_exceeded |= t_bad
                if (contact or j_bad or t_bad) and safety_level == SafetyLevel.STRICT:
                    break
            else:
                continue
            break

        # Determine safety
        is_safe = not (collision_detected or joint_limit_violated or torque_limit_exceeded)

        if safety_level == SafetyLevel.MODERATE:
            # In moderate mode, allow minor collisions if not severe
            is_safe = not (joint_limit_violated or torque_limit_exceeded)
        elif safety_level == SafetyLevel.LENIENT:
            # In lenient mode, only reject severe violations
            is_safe = (
                not joint_limit_violated
                and max_torque < max(self.torque_limits.values(), default=100) * 1.5
            )

        return ValidationResult(
            is_safe=is_safe,
            collision_detected=collision_detected,
            joint_limit_violated=joint_limit_violated,
            torque_limit_exceeded=torque_limit_exceeded,
            max_predicted_torque=max_torque,
            min_distance_to_collision=min_distance,
            simulation_steps=total_steps,
            violation_details=all_violations,
        )

    def decorator(
        self,
        safety_level: SafetyLevel = SafetyLevel.STRICT,
        trajectory_extractor: Callable[..., list[np.ndarray]] | None = None,
    ) -> Callable[[F], F]:
        """
        Decorator factory for trajectory validation.

        Args:
            safety_level: Validation strictness
            trajectory_extractor: Function to extract trajectory from function args

        Returns:
            Decorator function
        """

        def decorator_impl(func: F) -> F:
            @functools.wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                # Extract trajectory
                if trajectory_extractor:
                    trajectory = trajectory_extractor(*args, **kwargs)
                else:
                    # Default: first argument is trajectory
                    trajectory = (
                        args[0]
                        if args
                        else kwargs.get("trajectory", kwargs.get("joint_positions", []))
                    )

                if trajectory is None or len(trajectory) == 0:
                    raise ValueError("No trajectory provided for validation")

                # Ensure trajectory is list of numpy arrays
                if isinstance(trajectory, np.ndarray) and trajectory.ndim == 1:
                    trajectory = [trajectory]
                trajectory = [np.array(t) for t in trajectory]

                # Validate
                start_time = time.time()
                result = self.validate_trajectory(trajectory, safety_level=safety_level)
                elapsed = time.time() - start_time

                logger.info("Validation completed in %.1fms", elapsed * 1000)
                logger.info("Result: %s", "SAFE" if result.is_safe else "UNSAFE")

                if not result.is_safe:
                    logger.warning("Violations: %s", result.violation_details)
                    raise SafetyViolationError(
                        f"Trajectory failed safety validation: {result.violation_details}",
                        result,
                    )

                # Execute actual function
                return func(*args, **kwargs)

            return wrapper  # type: ignore

        return decorator_impl


class SafetyViolationError(Exception):
    """Exception raised when trajectory fails safety validation."""

    def __init__(self, message: str, result: ValidationResult):
        super().__init__(message)
        self.result = result


# Convenience alias for shorter decorator syntax
def mujoco_firewall(
    model_path: str,
    safety_level: SafetyLevel = SafetyLevel.STRICT,
    **firewall_kwargs: Any,
) -> Callable[[F], F]:
    """
    Run a trajectory preview before a local computation.

    A preview cannot authorize hardware. Use rosclawd for execution.
    """
    firewall = DigitalTwinFirewall(model_path, **firewall_kwargs)
    return firewall.decorator(safety_level=safety_level)
