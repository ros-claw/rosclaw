"""
SandboxRuntimeAdapter — v1.0 Runtime integration for rosclaw-sandbox.

Provides lifecycle management, health checks, and sandbox services
through the Runtime's module registry.
"""

from __future__ import annotations

import logging
import threading
import uuid
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rosclaw.core.event_bus import EventBus
from rosclaw.core.lifecycle import LifecycleMixin

logger = logging.getLogger("rosclaw.sandbox.runtime_adapter")


class SandboxRuntimeAdapter(LifecycleMixin):
    """
    Adapter that integrates rosclaw-sandbox into the v1.0 Runtime.

    Responsibilities:
    - Own the sandbox physics engine (MuJoCo)
    - Provide trajectory validation via dynamic simulation (mj_step)
    - Publish sandbox events to the v1.0 EventBus
    - Maintain health status for Runtime monitoring
    """

    name = "sandbox"

    def __init__(
        self,
        config: dict[str, Any],
        event_bus: EventBus,
        e_urdf_model: Any | None = None,
        runtime: Any | None = None,
    ):
        super().__init__()
        self._rollout_lock = threading.RLock()
        self._config = config
        self._event_bus = event_bus
        self._e_urdf_model = e_urdf_model
        self._runtime = runtime
        self._sandbox_service: Any | None = None
        self._sandbox_context_adapter: Any | None = None
        self._initialization_error: str | None = None
        self._engine_name = config.get("engine", "mujoco")
        self._world_id = config.get("world_id", "empty")
        self._robot_id = config.get("robot_id", "")
        self._artifact_root = (
            Path(config.get("artifact_root") or Path.home() / ".rosclaw" / "artifacts" / "sandbox")
            .expanduser()
            .resolve()
        )
        from rosclaw.sandbox.episode import run_reach_action
        from rosclaw.sandbox.executors import SandboxTaskExecutorRegistry

        self._executor_registry = SandboxTaskExecutorRegistry()
        self._executor_registry.register(
            "sandbox.reach",
            lambda sandbox, action: run_reach_action(
                sandbox, action, artifact_root=self._artifact_root
            ),
        )
        from rosclaw.observability.tracer import Tracer, get_tracer

        runtime_tracer = getattr(runtime, "tracer", None)
        self._tracer = (
            runtime_tracer if isinstance(runtime_tracer, Tracer) else get_tracer(event_bus)
        )
        if self._runtime is not None:
            sense_runtime = getattr(self._runtime, "sense", None)
            if sense_runtime is not None:
                try:
                    from rosclaw.sense.adapters.sandbox_context import SandboxContextAdapter

                    self._sandbox_context_adapter = SandboxContextAdapter(sense_runtime)
                except Exception:
                    logger.warning("Failed to initialize SandboxContextAdapter", exc_info=True)

    def _do_initialize(self) -> None:
        """Initialize sandbox service."""
        logger.info("Initializing with engine=%s", self._engine_name)

        try:
            from rosclaw.sandbox.events.publisher import RuntimePublisher
            from rosclaw.sandbox.sandbox_api import Sandbox

            publisher = RuntimePublisher(self._event_bus)
            self._sandbox_service = Sandbox.create(
                robot_id=self._robot_id,
                world_id=self._world_id,
                engine=self._engine_name,
                publisher=publisher,
            )
            self._initialization_error = self._sandbox_service.load_error
            if self._sandbox_service.has_physics:
                logger.info("Sandbox created: %s", self._sandbox_service.session.session_id)
            elif self._engine_name.lower() in {"fixture", "mock"}:
                logger.info("Explicit fixture sandbox created (no physics)")
            else:
                logger.warning("Sandbox physics unavailable: %s", self._initialization_error)
        except Exception as exc:  # noqa: BLE001
            self._sandbox_service = None
            self._initialization_error = str(exc)
            logger.warning("Failed to create sandbox: %s", exc)

    def _do_start(self) -> None:
        if self._sandbox_service:
            with self._rollout_lock:
                self._sandbox_service.reset()
            logger.info("Sandbox reset")

    def _do_stop(self) -> None:
        if self._sandbox_service:
            with self._rollout_lock:
                self._sandbox_service.close()
            logger.info("Sandbox closed")

    def plan_reach(
        self, name: str, target: Any, orientation: Any, *, solve: bool,
    ) -> tuple[dict[str, Any], list[list[float]]]:
        if not self.has_physics or not hasattr(self._sandbox_service, "plan_reach"):
            raise ValueError("CARTESIAN_PLANNER_UNAVAILABLE")
        return self._sandbox_service.plan_reach(name, target, orientation, solve=solve)

    def validate_trajectory(
        self,
        trajectory: list[list[float]],
        safety_level: str = "MODERATE",
        event_context: dict[str, Any] | None = None,
        *,
        goal: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Trace one digital-twin trajectory validation."""

        with self._tracer.start_span(
            "sandbox.validate_trajectory",
            "SANDBOX",
            source="sandbox",
            operation="trajectory.rollout",
            attributes={
                "sandbox.engine": self._engine_name,
                "sandbox.world": self._world_id,
                "safety.level": safety_level,
                "trajectory.waypoints": len(trajectory),
            },
            robot_id=self._robot_id or None,
        ) as span:
            span.set_input({"trajectory": trajectory})
            result = self._validate_trajectory(trajectory, safety_level, event_context, goal=goal)
            span.set_output(result)
            if not result.get("is_safe", False):
                reason = str(result.get("reason", "unsafe"))
                span.set_status(
                    "ERROR"
                    if "error" in reason.lower() or "not initialized" in reason.lower()
                    else "BLOCKED",
                    reason,
                )
            if result.get("replay_id"):
                span.add_evidence(f"sandbox://replay/{result['replay_id']}")
            return result

    def _validate_trajectory(
        self,
        trajectory: list[list[float]],
        safety_level: str = "MODERATE",
        event_context: dict[str, Any] | None = None,
        *,
        goal: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run a full interpolated CPU MuJoCo trajectory rollout."""
        if self._sandbox_service is None:
            return {
                "is_safe": False,
                "reason": "Sandbox not initialized",
                "validation_type": "PhysicsTrajectoryValidation",
                "simulation_executed": False,
                "physics_executed": False,
                "evidence_domain": "SIMULATION",
                "valid_for_promotion": False,
            }

        try:
            if not trajectory:
                return {
                    "is_safe": False,
                    "reason": "EMPTY_TRAJECTORY",
                    "validation_type": "PhysicsTrajectoryValidation",
                    "simulation_executed": False,
                    "physics_executed": False,
                    "evidence_domain": "SIMULATION",
                    "valid_for_promotion": False,
                }
            if not self.has_physics:
                return {
                    "is_safe": False,
                    "reason": self._initialization_error or "PHYSICS_UNAVAILABLE",
                    "validation_type": "PhysicsTrajectoryValidation",
                    "simulation_executed": False,
                    "physics_executed": False,
                    "evidence_domain": (
                        "FIXTURE"
                        if self._engine_name.lower() in {"fixture", "mock"}
                        else "SIMULATION"
                    ),
                    "valid_for_promotion": False,
                }

            from rosclaw.sandbox.backends import (
                RolloutRequest,
                ScenarioSpec,
                create_trajectory_backend,
            )
            from rosclaw.sandbox.backends.fingerprints import canonical_hash, file_hash
            from rosclaw.sandbox.preview import replay_verified, verified_states

            if (
                event_context is not None and "preview_hash" in event_context
                and (
                    event_context.get("profile_id") != self._robot_id
                    or canonical_hash({"trajectory": trajectory, "goal": goal}) != event_context["preview_hash"]
                )
            ):
                raise ValueError("PREVIEW_CHANGED_AFTER_GATE")
            model_hash = file_hash(self.model_path)
            scenario_metadata: dict[str, Any] = {}
            if goal is not None:
                scenario_metadata["goal"] = deepcopy(goal)
            if self._sandbox_context_adapter is not None:
                try:
                    enriched = self._sandbox_context_adapter.apply(
                        {"type": "joint_trajectory", "waypoints": deepcopy(trajectory)}
                    )
                    snapshot = enriched.get("body_sense_snapshot")
                    if isinstance(snapshot, dict):
                        scenario_metadata["body_sense_snapshot"] = snapshot
                except Exception:
                    logger.warning(
                        "SandboxContextAdapter failed; validating without body sense",
                        exc_info=True,
                    )
            body_snapshot_hash = str(
                self._config.get("body_snapshot_hash")
                or getattr(self._e_urdf_model, "effective_body_hash", "")
                or model_hash
            )
            scenario_id = f"trajectory_{uuid.uuid4().hex[:16]}"
            scenario = ScenarioSpec(
                scenario_id=scenario_id,
                robot_id=self._robot_id,
                world_id=self._world_id,
                body_snapshot_hash=body_snapshot_hash,
                model_hash=model_hash,
                seed=int(self._config.get("trajectory_seed", 0)),
                metadata=scenario_metadata,
            )
            backend = create_trajectory_backend(self._sandbox_service)
            artifact_dir = self._artifact_root / scenario_id
            request = RolloutRequest(
                scenario=scenario,
                trajectory=deepcopy(trajectory),
                max_joint_delta_rad=float(self._config.get("trajectory_max_joint_delta_rad", 0.005)),
                max_joint_velocity_radps=float(self._config.get("trajectory_max_joint_velocity_radps", 3.15)),
                max_steps=int(self._config.get("trajectory_max_steps", 250_000)),
                # A single Cartesian target needs time to settle under gravity.
                settle_steps=600 if goal is not None and len(trajectory) == 1 else 100,
                artifact_dir=artifact_dir,
            )
            # Bind the complete input before the backend sees the mutable coordinates.
            expected = asdict(request)
            expected.pop("artifact_dir")
            expected_hash = canonical_hash(expected)
            report: dict[str, Any] = {}
            extras: dict[str, Any] = {}
            with self._rollout_lock:
                receipt = backend.rollout(request)
                rollout = receipt.to_dict()
                try:
                    report = backend.replay(receipt, strict=True).to_dict()
                except Exception as exc:
                    extras["verification_error"] = str(exc)
            allowed = rollout["is_safe"] is True
            reason = rollout["reason"]
            violations = list(rollout["violations"])
            evidence = rollout
            if allowed:
                try:
                    # Replay may attach its report, never change the underlying facts.
                    checked = receipt.to_dict()
                    if (
                        rollout["physics_executed"] is not True
                        or rollout["evidence_domain"] != "SIMULATION"
                        or not replay_verified(report) or checked["replay_report"] != report
                        or any(
                            checked[key] != value for key, value in rollout.items()
                            if key not in {"replay_report", "data_quality", "valid_for_promotion"}
                        )
                        or canonical_hash(rollout["request"]) != expected_hash
                        or rollout["action_hash"] != expected_hash
                        or rollout["scenario_hash"] != canonical_hash(expected["scenario"])
                        or any(
                            rollout[key] != expected["scenario"][key]
                            for key in ("scenario_id", "seed", "model_hash", "body_snapshot_hash")
                        )
                    ):
                        raise ValueError("UNVERIFIED_ROLLOUT")
                    if event_context and event_context.get("recovery_owner") == "runtime.closed_loop":
                        extras["observations"] = verified_states(artifact_dir, receipt)
                    evidence = checked
                    if goal is not None:
                        measurement = self._sandbox_service.observe_reach(
                            deepcopy(goal), list(rollout["final_qpos"]),
                        )
                        extras["goal"] = measurement
                        if measurement.get("requested") != goal or measurement.get("reached") is not True:
                            allowed, reason = False, "CARTESIAN_TARGET_MISSED"
                except Exception as exc:
                    allowed, reason = False, "UNVERIFIED_ROLLOUT"
                    extras.setdefault("verification_error", str(exc))
                if not allowed:
                    extras.pop("observations", None)
                    violations.append(reason)
            replay_id = (artifact_dir / "simulation_receipt.json").as_uri()
            if self._event_bus:
                from rosclaw.core.event_bus import Event, EventPriority

                topic = (
                    "firewall.action_blocked" if not allowed else "firewall.action_allowed"
                )
                self._event_bus.publish(
                    Event(
                        topic=topic,
                        payload={
                            **(event_context or {}),
                            "robot_id": (event_context or {}).get("robot_id", self._robot_id)
                            if event_context and "preview_hash" in event_context else self._robot_id,
                            "profile_id": self._robot_id,
                            "world_id": self._world_id,
                            "action": {"type": "joint_trajectory", "waypoints": trajectory},
                            "reason": reason,
                            "risk_score": 0.0 if allowed else 1.0,
                            "violations": violations,
                            "replay_id": replay_id,
                            "safety_level": safety_level,
                            "decision": "ALLOW" if allowed else "BLOCK",
                            "physical_actuation": False,
                            "valid_for_promotion": allowed and evidence["valid_for_promotion"],
                            "physics_executed": evidence["physics_executed"],
                            "evidence_domain": evidence["evidence_domain"],
                            "simulation_receipt": deepcopy(evidence),
                        },
                        source="sandbox.firewall",
                        priority=EventPriority.HIGH,
                    )
                )

            result = {
                **extras,
                "is_safe": allowed,
                "validation_type": "PhysicsTrajectoryValidation",
                "simulation_executed": evidence["physics_executed"],
                "physics_executed": evidence["physics_executed"],
                "evidence_domain": evidence["evidence_domain"],
                "valid_for_promotion": allowed and evidence["valid_for_promotion"],
                "risk_score": 0.0 if allowed else 1.0,
                "predicted_collision": bool(evidence["collision_pairs"]),
                "reason": reason,
                "violations": violations,
                "collision_pairs": evidence["collision_pairs"],
                "metrics": evidence["metrics"],
                "replay_id": replay_id,
                "simulation_receipt": evidence,
                "replay_report": report,
                "event_published": self._event_bus is not None,
            }
            return result

        except Exception as e:
            return {
                "is_safe": False,
                "reason": f"Validation error: {e}",
                "validation_type": "PhysicsTrajectoryValidation",
                "simulation_executed": False,
                "physics_executed": False,
                "evidence_domain": (
                    "FIXTURE" if self._engine_name.lower() in {"fixture", "mock"} else "SIMULATION"
                ),
                "valid_for_promotion": False,
            }

    def simulate_step(self, joint_positions: list[float]) -> dict[str, Any]:
        """Step the sandbox physics with given joint positions.

        Returns real physics state (qpos, qvel, time) if MuJoCo model is loaded,
        otherwise returns an empty dict.
        """
        if self._sandbox_service is None:
            return {}
        if hasattr(self._sandbox_service, "step"):
            with self._rollout_lock:
                state = self._sandbox_service.step(joint_positions)
            return state or {}
        return {}

    def execute_action(self, action: Any) -> Any:
        """Execute one sandbox ActionEnvelope and return gateway-ready evidence."""
        with self._rollout_lock:
            return self._executor_registry.execute(self._sandbox_service, action)

    @property
    def supported_capabilities(self) -> tuple[str, ...]:
        return self._executor_registry.capabilities()

    def get_observation(self, normalize: bool = True) -> dict[str, Any]:
        """Get rich normalized observation from scene state.

        Args:
            normalize: If True, joint positions are normalized to [-1, 1]
                       using MuJoCo joint limits. Velocities use tanh clipping.

        Returns:
            Observation dict with joint positions (raw + normalized),
            body positions, contacts, and simulation time.
            Empty dict if sandbox has no physics model.
        """
        if self._sandbox_service is None:
            return {}
        if hasattr(self._sandbox_service, "get_observation"):
            with self._rollout_lock:
                obs = self._sandbox_service.get_observation(normalize=normalize)
            return obs or {}
        # Fallback to legacy get_state
        if hasattr(self._sandbox_service, "get_state"):
            with self._rollout_lock:
                state = self._sandbox_service.get_state()
            return state or {}
        return {}

    @property
    def has_physics(self) -> bool:
        """True if the sandbox has a real MuJoCo model loaded."""
        if self._sandbox_service is None:
            return False
        return getattr(self._sandbox_service, "has_physics", False)

    @property
    def model_path(self) -> Path | None:
        """Return the resolved MuJoCo model path when physics loaded."""

        if self._sandbox_service is None:
            return None
        return getattr(self._sandbox_service, "model_path", None)

    def health(self) -> dict[str, Any]:
        """Return health status for Runtime monitoring."""
        explicit_fixture = self._engine_name.lower() in {"fixture", "mock"}
        has_physics = self.has_physics
        if has_physics:
            status = "healthy"
        elif explicit_fixture and self._sandbox_service is not None:
            status = "fixture"
        else:
            status = "unavailable"
        return {
            "status": status,
            "engine": self._engine_name,
            "world": self._world_id,
            "has_physics": has_physics,
            "execution_mode": "FIXTURE" if explicit_fixture else "SIMULATION",
            "trust_level": "SYNTHETIC"
            if explicit_fixture
            else ("SIMULATED" if has_physics else "UNAVAILABLE"),
            "usable_for_real_execution": False,
            "error": self._initialization_error,
            "session_id": self._sandbox_service.session.session_id
            if self._sandbox_service
            else None,
        }

    def _get_body_sense_snapshot(self) -> dict[str, Any] | None:
        """Return latest BodySense snapshot from the runtime if available."""
        if self._runtime is None:
            return None
        sense = getattr(self._runtime, "sense", None)
        if sense is None:
            return None
        try:
            latest = sense.get_latest_sense()
            if latest is None:
                latest = sense.tick()
            return latest.to_dict()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to get body sense snapshot: %s", exc)
            return None
