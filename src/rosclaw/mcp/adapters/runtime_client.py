"""Unified facade that isolates MCP tools from direct ROS/hardware access."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import threading
import uuid
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NoReturn

from rosclaw.body.registry import BodyRegistryManager
from rosclaw.body.resolver import BodyResolver
from rosclaw.daemon.client import DaemonClient, DaemonRequestError
from rosclaw.firstboot.workspace import get_rosclaw_home
from rosclaw.mcp.adapters.memory_client import MemoryClient
from rosclaw.mcp.adapters.practice_client import PracticeClient
from rosclaw.mcp.adapters.safety_client import SafetyClient
from rosclaw.mcp.adapters.sandbox_client import SandboxClient
from rosclaw.mcp.adapters.skill_registry_client import SkillRegistryClient
from rosclaw.mcp.schemas.common import MCPError

logger = logging.getLogger("rosclaw.mcp.adapters.runtime_client")


@dataclass(frozen=True)
class PreparedOperatorAction:
    """Exact REAL action plus the non-secret confirmation card shown by the host."""

    action: Any
    approval_request: dict[str, Any]


class _ActionSubmission:
    """Arbitrate waiter cancellation and entry into the daemon RPC worker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started = False
        self._revoked = False

    def revoke_if_pending(self) -> bool:
        with self._lock:
            if self._started:
                return False
            self._revoked = True
            return True

    def request(
        self, submit: Callable[[Any], dict[str, Any]], action: Any
    ) -> dict[str, Any]:
        with self._lock:
            if self._revoked:
                raise asyncio.CancelledError
            self._started = True
        return submit(action)


@dataclass(frozen=True)
class _ActionSupervisor:
    task: asyncio.Task[None]
    session_id: str
    creation_id: str | None
    owns_session: bool


class RuntimeClient:
    """Lazy-initializing client over the existing ROSClaw Runtime components.

    Fixture responses are available only when ``fixture_mode=True``.  Runtime
    initialization and subsystem failures otherwise become structured errors;
    synthetic data never leaks into a live path.

    Thin subsystem adapters (MemoryClient, SandboxClient, etc.) are used to keep
    the Runtime surface small and to make the MCP layer easy to unit-test.
    """

    def __init__(
        self,
        *,
        project_root: Path,
        robot_id: str | None,
        runtime_profile: dict[str, Any],
        fixture_mode: bool = False,
        daemon_client: Any | None = None,
        operator_confirm: Any | None = None,
        supervise_shadow: bool = True,
        supervise_real: bool = False,
        require_sync_real: bool = False,
    ):
        self.project_root = project_root
        self.robot_id = robot_id or "rosclaw_default"
        self.runtime_profile = runtime_profile or {}
        self.fixture_mode = fixture_mode
        if daemon_client is None:
            daemon_client = DaemonClient()
        self._daemon_client = daemon_client
        self._operator_confirm = operator_confirm
        self._supervise_shadow = supervise_shadow
        self._supervise_real = supervise_real
        self._require_sync_real = require_sync_real
        self._action_supervisors: dict[str, _ActionSupervisor] = {}
        self._host_operations: set[asyncio.Task[dict[str, Any]]] = set()
        self._closing = False
        self._runtime: Any | None = None
        self._runtime_error: str | None = None
        self._adapter_cache: dict[str, Any] | None = None
        self._sim_runtime: Any | None = None

    # ------------------------------------------------------------------
    # Runtime lifecycle
    # ------------------------------------------------------------------

    def _ensure_runtime(self) -> Any | None:
        if self.fixture_mode:
            return None
        if self._runtime is not None:
            return self._runtime
        if self._runtime_error is not None:
            return None
        try:
            from rosclaw.core.event_bus import EventBus
            from rosclaw.core.runtime import Runtime, RuntimeConfig

            cfg = RuntimeConfig(
                robot_id=self.robot_id,
                event_bus=EventBus(),
                sense_collector=self.runtime_profile.get("sense", {}).get("collector", "mock"),
                sense_update_hz=self.runtime_profile.get("sense", {}).get("update_hz", 1.0),
            )
            rt = Runtime(cfg)
            rt.initialize()
            self._runtime = rt
            self._adapter_cache = None
            return rt
        except Exception as exc:  # noqa: BLE001
            self._runtime_error = str(exc)
            logger.debug("RuntimeClient could not initialize Runtime: %s", exc)
            return None

    def _adapters(self) -> dict[str, Any]:
        """Return a dict of thin adapters for the current runtime.

        Adapters are rebuilt whenever the runtime instance changes so that tests
        can reinitialize the client with different fixture or live runtimes.
        """
        rt = self._ensure_runtime()
        if rt is None:
            return {}
        if self._adapter_cache is not None and self._adapter_cache.get("_runtime") is rt:
            return self._adapter_cache
        self._adapter_cache = {
            "_runtime": rt,
            "memory": MemoryClient(rt.memory) if rt.memory is not None else None,
            "practice": PracticeClient(rt.episode_recorder)
            if rt.episode_recorder is not None
            else None,
            "sandbox": SandboxClient(rt.sandbox) if rt.sandbox is not None else None,
            "skill": SkillRegistryClient(rt.skill_manager)
            if rt.skill_manager is not None
            else None,
        }
        return self._adapter_cache

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _fixture_state(self) -> dict[str, Any]:
        return {
            "robot_id": self.robot_id,
            "mode": "fixture",
            "execution_mode": "FIXTURE",
            "trust_level": "SYNTHETIC",
            "usable_for_real_execution": False,
            "note": "Explicit fixture mode; no robot observation was performed.",
            "body_state": {
                "joint_positions": [0.0] * 6,
                "joint_velocities": [0.0] * 6,
                "timestamp": 0.0,
            },
            "readiness": {"overall": "UNKNOWN", "factors": {}},
            "risk_summary": {
                "risk_level": "UNKNOWN",
                "violations": ["synthetic_state_not_valid_for_risk_assessment"],
            },
            "is_stale": True,
            "age_ms": 0,
        }

    @staticmethod
    def _fixture_payload(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            **payload,
            "mode": "fixture",
            "execution_mode": "FIXTURE",
            "trust_level": "SYNTHETIC",
            "usable_for_real_execution": False,
        }

    def _unavailable(
        self,
        operation: str,
        message: str | None = None,
        *,
        code: str = "RUNTIME_UNAVAILABLE",
    ) -> NoReturn:
        reason = message or self._runtime_error or "ROSClaw runtime is unavailable."
        raise MCPError(
            code,
            f"{operation} unavailable: {reason}",
            details={
                "operation": operation,
                "runtime_error": self._runtime_error,
                "execution_mode": "UNKNOWN",
                "trust_level": "UNAVAILABLE",
                "usable_for_real_execution": False,
            },
        )

    @staticmethod
    def _safe_dict(value: Any) -> dict[str, Any]:
        if isinstance(value, dict):
            return value
        if value is not None and hasattr(value, "to_dict"):
            return value.to_dict()
        return {}

    # ------------------------------------------------------------------
    # S0 read-only tools
    # ------------------------------------------------------------------

    async def get_robot_state(self) -> dict[str, Any]:
        """Read the daemon-owned Sense projection; never initialize local Runtime."""
        if self.fixture_mode:
            return self._fixture_state()
        try:
            result = await asyncio.to_thread(self._daemon_client.get_robot_state)
        except Exception as exc:  # noqa: BLE001 - preserve daemon unavailability
            self._raise_daemon_error("get_robot_state", exc)
        if (
            not isinstance(result, dict)
            or result.get("observation_owner") != "rosclawd"
            or not isinstance(result.get("daemon_instance_id"), str)
            or not result["daemon_instance_id"]
            or result.get("usable_for_real_execution") is not False
            or (result.get("mode"), result.get("execution_mode"), result.get("trust_level"))
            not in (
                ("live", "UNKNOWN", "OBSERVED"),
                ("stale", "UNKNOWN", "STALE"),
                ("replay", "REPLAY", "RECORDED"),
            )
            or not isinstance(result.get("body_state"), dict)
            or not isinstance(result.get("readiness"), dict)
        ):
            self._unavailable(
                "get_robot_state",
                "Daemon returned no valid read-only Sense provenance.",
                code="STATE_PROVENANCE_UNAVAILABLE",
            )
        return result

    async def list_skills(
        self, *, skill_type: str | None = None, full_ids: bool = False
    ) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload({"skills": [], "count": 0})
        adapter = self._adapters().get("skill")
        if adapter is None:
            self._unavailable("list_skills", "Skill registry is not initialized.")
        try:
            return adapter.list_skills(skill_type=skill_type, full_ids=full_ids)
        except Exception as exc:  # noqa: BLE001
            logger.debug("list_skills failed: %s", exc)
            self._unavailable("list_skills", str(exc), code="SKILL_QUERY_FAILED")

    async def query_memory(
        self,
        instruction: str,
        *,
        limit: int = 5,
        outcome_filter: str | None = None,
    ) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload({"experiences": [], "count": 0})
        adapter = self._adapters().get("memory")
        if adapter is None:
            self._unavailable("query_memory", "Memory subsystem is not initialized.")
        try:
            return adapter.find_similar_experiences(
                instruction=instruction,
                limit=limit,
                outcome_filter=outcome_filter,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("query_memory failed: %s", exc)
            self._unavailable("query_memory", str(exc), code="MEMORY_QUERY_FAILED")

    # ------------------------------------------------------------------
    # S2 validated-plan tool
    # ------------------------------------------------------------------

    async def validate_trajectory(
        self,
        trajectory: list[list[float]],
        *,
        safety_level: str = "MODERATE",
    ) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload(
                {
                    "is_safe": False,
                    "risk_score": 1.0,
                    "reason": "Explicit fixture mode cannot validate a physical trajectory.",
                    "violations": ["fixture_not_valid_for_safety_acceptance"],
                    "replay_id": None,
                    "validation_type": "FixtureOnly",
                    "simulation_executed": False,
                }
            )
        adapter = self._adapters().get("sandbox")
        if adapter is None:
            self._unavailable("validate_trajectory", "Sandbox is not initialized.")
        try:
            return adapter.validate_trajectory(trajectory=trajectory, safety_level=safety_level)
        except Exception as exc:  # noqa: BLE001
            logger.debug("validate_trajectory failed: %s", exc)
            self._unavailable("validate_trajectory", str(exc), code="VALIDATION_FAILED")

    # ------------------------------------------------------------------
    # S1 simulation-only tool
    # ------------------------------------------------------------------

    async def sandbox_run(self, joint_positions: list[float]) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload(
                {
                    "physics_state": {},
                    "has_physics": False,
                    "note": "Explicit fixture mode; no physics was executed.",
                }
            )
        adapter = self._adapters().get("sandbox")
        if adapter is None:
            self._unavailable("sandbox_run", "Sandbox is not initialized.")
        try:
            result = adapter.simulate_step(joint_positions)
            if not result.get("has_physics", False):
                self._unavailable("sandbox_run", result.get("note", "Physics unavailable."))
            return result
        except Exception as exc:  # noqa: BLE001
            logger.debug("sandbox_run failed: %s", exc)
            if isinstance(exc, MCPError):
                raise
            self._unavailable("sandbox_run", str(exc), code="SIMULATION_FAILED")

    # ------------------------------------------------------------------
    # SimulationRuntime tools (PR-MH6, ADR-0014)
    #
    # 这些工具调用 SimulationRuntime（Native Runtime 进程内能力），不经
    # rosclawd；全部 <= S1，usable_for_real_execution=false，零 REAL permit。
    # ------------------------------------------------------------------

    def _sim(self) -> Any:
        if self._sim_runtime is None:
            from rosclaw.sim.runtime import SimulationRuntime

            self._sim_runtime = SimulationRuntime()
        return self._sim_runtime

    def _sim_call(self, operation: str, fn: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return fn(*args, **kwargs)
        except ValueError as exc:
            message = str(exc)
            code = message.split(":", 1)[0] if ":" in message else "SIMULATION_FAILED"
            self._unavailable(operation, message, code=code)

    async def sim_get_capabilities(self) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload(
                {"backend": "mujoco", "capabilities": {}, "usable_for_real_execution": False}
            )
        return self._sim_call("sim_get_capabilities", self._sim().get_capabilities)

    async def sim_load_model(self, asset_ref: str) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload({"model_ref": "simmdl_fixture000000", "compiled": True})
        return self._sim_call("sim_load_model", self._sim().load_model, asset_ref)

    async def sim_inspect_model(self, model_ref: str) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload({"model_ref": model_ref, "nq": 0, "nv": 0, "nu": 0})
        return self._sim_call("sim_inspect_model", self._sim().inspect_model, model_ref)

    async def sim_patch_model(
        self, model_ref: str, patches: list[dict[str, Any]]
    ) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload({"ok": False, "note": "fixture mode; no patch applied"})
        return self._sim_call("sim_patch_model", self._sim().patch_model, model_ref, patches)

    async def sim_snapshot(self, model_ref: str, state_ref: str | None = None) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload({"state_ref": "simsta_fixture000000"})
        return self._sim_call("sim_snapshot", self._sim().snapshot, model_ref, state_ref)

    async def sim_observe(
        self, model_ref: str, state_ref: str, channels: list[str]
    ) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload({"values": {}, "channels": channels})
        return self._sim_call("sim_observe", self._sim().observe, model_ref, state_ref, channels)

    async def sim_rollout(
        self,
        model_ref: str,
        controller: dict[str, Any],
        duration_s: float | None = None,
        steps: int | None = None,
        state_ref: str | None = None,
        seed: int = 0,
        task_predicates: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload(
                {
                    "trust_level": "SIMULATED",
                    "usable_for_real_execution": False,
                    "note": "fixture mode; no physics was executed.",
                }
            )
        return self._sim_call(
            "sim_rollout",
            self._sim().rollout,
            model_ref,
            controller=controller,
            duration_s=duration_s,
            steps=steps,
            state_ref=state_ref,
            seed=seed,
            task_predicates=task_predicates,
        )

    async def sim_audit(
        self,
        model_ref: str,
        checks: list[str] | None = None,
        trace_ref: str | None = None,
    ) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload({"status": "PASS", "note": "fixture mode; no audit ran"})
        return self._sim_call(
            "sim_audit", self._sim().audit, model_ref, checks=checks, trace_ref=trace_ref
        )

    async def sim_compare(self, receipt_refs: list[str]) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload({"metric_table": [], "best_ref": ""})
        return self._sim_call("sim_compare", self._sim().compare, receipt_refs)

    async def sim_render(
        self,
        trace_ref: str,
        camera: str | None = None,
        width: int = 640,
        height: int = 480,
        max_frames: int = 16,
    ) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload({"artifact_ref": "simrnd_fixture000000", "frames": 0})
        return self._sim_call(
            "sim_render",
            self._sim().render,
            trace_ref,
            camera=camera,
            width=width,
            height=height,
            max_frames=max_frames,
        )

    async def sim_branch_experiment(
        self,
        model_ref: str,
        branches: list[dict[str, Any]],
        controller: dict[str, Any],
        state_ref: str | None = None,
        duration_s: float | None = None,
        steps: int | None = None,
        seed: int = 0,
        task_predicates: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload({"receipts": [], "count": 0})
        return self._sim_call(
            "sim_branch_experiment",
            self._sim().branch_experiment,
            model_ref,
            branches=branches,
            controller=controller,
            state_ref=state_ref,
            duration_s=duration_s,
            steps=steps,
            seed=seed,
            task_predicates=task_predicates,
        )

    async def sim_compile_world(
        self, worldspec: dict[str, Any], name: str = "world"
    ) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload({"model_ref": "simmdl_fixture000000"})
        return self._sim_call("sim_compile_world", self._sim().compile_world, worldspec, name=name)

    async def sim_interact(
        self,
        model_ref: str,
        state_ref: str,
        interaction: dict[str, Any],
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload({"ok": False, "note": "fixture mode; no interaction"})
        return self._sim_call(
            "sim_interact", self._sim().interact, model_ref, state_ref, interaction, payload
        )

    # ------------------------------------------------------------------
    # S0 practice-query tool
    # ------------------------------------------------------------------

    async def practice_query(
        self,
        *,
        episode_id: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload({"episodes": [], "count": 0})
        adapter = self._adapters().get("practice")
        if adapter is None:
            self._unavailable("practice_query", "Practice recorder is not initialized.")
        try:
            return adapter.query(episode_id=episode_id, limit=limit)
        except Exception as exc:  # noqa: BLE001
            logger.debug("practice_query failed: %s", exc)
            self._unavailable("practice_query", str(exc), code="PRACTICE_QUERY_FAILED")

    # ------------------------------------------------------------------
    # Body registry tools (P2)
    # ------------------------------------------------------------------

    def _body_workspace(self) -> Path:
        """Return the ROSClaw workspace used by the body registry."""
        return get_rosclaw_home()

    async def list_bodies(self) -> dict[str, Any]:
        """List all registered bodies in the workspace."""
        try:
            workspace = self._body_workspace()
            manager = BodyRegistryManager(workspace)
            bodies = manager.list_bodies()
            stats = manager.stats()
            return {
                "mode": "live",
                "workspace": str(workspace),
                "current": stats["current"],
                "total": stats["total"],
                "bodies": [b.to_dict() for b in bodies],
                "by_profile": stats.get("by_profile", {}),
            }
        except Exception as exc:  # noqa: BLE001
            logger.debug("list_bodies failed: %s", exc)
            self._unavailable("list_bodies", str(exc), code="BODY_REGISTRY_FAILED")

    async def get_body(self, body_id: str) -> dict[str, Any]:
        """Return registry entry and effective body snapshot for one body."""
        try:
            workspace = self._body_workspace()
            manager = BodyRegistryManager(workspace)
            entry = manager.get_body(body_id)
            if entry is None:
                self._unavailable(
                    "get_body",
                    f"Body '{body_id}' was not found.",
                    code="BODY_NOT_FOUND",
                )
            resolver = BodyResolver(workspace, body_id=body_id)
            effective = resolver.get_effective_body(recompile_if_stale=False)
            return {
                "mode": "live",
                "body": entry.to_dict(),
                "effective_body": effective.to_dict(),
            }
        except Exception as exc:  # noqa: BLE001
            logger.debug("get_body failed: %s", exc)
            if isinstance(exc, MCPError):
                raise
            self._unavailable("get_body", str(exc), code="BODY_READ_FAILED")

    async def switch_body(self, body_id: str) -> dict[str, Any]:
        """Switch the active body pointer in the registry."""
        try:
            workspace = self._body_workspace()
            manager = BodyRegistryManager(workspace)
            manager.set_current_body_id(body_id)
            return {
                "mode": "live",
                "current_body_id": manager.get_current_body_id(),
                "note": "Active body pointer updated; no hardware motion was performed.",
            }
        except Exception as exc:  # noqa: BLE001
            logger.debug("switch_body failed: %s", exc)
            self._unavailable("switch_body", str(exc), code="BODY_SWITCH_FAILED")

    async def list_body_history(self, body_id: str) -> dict[str, Any]:
        """List snapshot history for a body."""
        try:
            workspace = self._body_workspace()
            resolver = BodyResolver(workspace, body_id=body_id)
            snapshots = sorted(resolver.snapshots_dir.glob("body-*.yaml"), reverse=True)
            return {
                "mode": "live",
                "body_id": body_id,
                "snapshots": [{"path": str(p), "name": p.name} for p in snapshots],
            }
        except Exception as exc:  # noqa: BLE001
            logger.debug("list_body_history failed: %s", exc)
            self._unavailable("list_body_history", str(exc), code="BODY_HISTORY_FAILED")

    async def check_skill_compatibility(self) -> dict[str, Any]:
        """Check skill compatibility for the current body."""
        try:
            from rosclaw.body.compatibility import SkillCompatibilityChecker
            from rosclaw.body.fleet import discover_skill_manifests

            workspace = self._body_workspace()
            manifests = discover_skill_manifests(workspace)
            resolver = BodyResolver(workspace)
            effective = resolver.get_effective_body(recompile_if_stale=False)
            report = SkillCompatibilityChecker().check_all(manifests, effective)
            return {"mode": "live", "report": report.to_dict()}
        except Exception as exc:  # noqa: BLE001
            logger.debug("check_skill_compatibility failed: %s", exc)
            self._unavailable(
                "check_skill_compatibility",
                str(exc),
                code="COMPATIBILITY_CHECK_FAILED",
            )

    async def fleet_skill_compatibility(self) -> dict[str, Any]:
        """Aggregate skill compatibility across all bodies in the workspace."""
        try:
            from rosclaw.body.fleet import FleetCompatibilityAggregator, discover_skill_manifests

            workspace = self._body_workspace()
            manifests = discover_skill_manifests(workspace)
            report = FleetCompatibilityAggregator(workspace).aggregate(manifests)
            return {"mode": "live", "report": report.to_dict()}
        except Exception as exc:  # noqa: BLE001
            logger.debug("fleet_skill_compatibility failed: %s", exc)
            self._unavailable(
                "fleet_skill_compatibility",
                str(exc),
                code="FLEET_COMPATIBILITY_FAILED",
            )

    # ------------------------------------------------------------------
    # P0 body tools
    # ------------------------------------------------------------------

    async def get_body_profile(self) -> dict[str, Any]:
        """Return a static profile summary of the current body."""
        try:
            from rosclaw.body.mcp_tools import BodyMcpTools

            tools = BodyMcpTools(workspace=self._body_workspace())
            return {"mode": "live", "profile": tools.get_body_profile()}
        except Exception as exc:  # noqa: BLE001
            logger.debug("get_body_profile failed: %s", exc)
            self._unavailable("get_body_profile", str(exc), code="BODY_PROFILE_FAILED")

    async def get_body_state(self, *, include_runtime: bool = True) -> dict[str, Any]:
        """Return current body safety and capability state."""
        try:
            from rosclaw.body.mcp_tools import BodyMcpTools

            tools = BodyMcpTools(workspace=self._body_workspace())
            return {"mode": "live", "state": tools.get_body_state(include_runtime=include_runtime)}
        except Exception as exc:  # noqa: BLE001
            logger.debug("get_body_state failed: %s", exc)
            self._unavailable("get_body_state", str(exc), code="BODY_STATE_FAILED")

    async def list_body_capabilities(self, *, status: str = "all") -> dict[str, Any]:
        """List capabilities grouped by status."""
        try:
            from rosclaw.body.mcp_tools import BodyMcpTools

            tools = BodyMcpTools(workspace=self._body_workspace())
            return {"mode": "live", "capabilities": tools.list_body_capabilities(status=status)}
        except Exception as exc:  # noqa: BLE001
            logger.debug("list_body_capabilities failed: %s", exc)
            self._unavailable(
                "list_body_capabilities",
                str(exc),
                code="BODY_CAPABILITY_QUERY_FAILED",
            )

    async def query_body(self, question: str) -> dict[str, Any]:
        """Answer a natural-language question about the body."""
        try:
            from rosclaw.body.mcp_tools import BodyMcpTools

            tools = BodyMcpTools(workspace=self._body_workspace())
            return {"mode": "live", "result": tools.query_body(question)}
        except Exception as exc:  # noqa: BLE001
            logger.debug("query_body failed: %s", exc)
            self._unavailable("query_body", str(exc), code="BODY_QUERY_FAILED")

    async def validate_body_action(
        self,
        action: str,
        capability_id: str,
        *,
        risk: str = "medium",
    ) -> dict[str, Any]:
        """Validate a proposed physical action against the current body."""
        try:
            from rosclaw.body.mcp_tools import BodyMcpTools

            tools = BodyMcpTools(workspace=self._body_workspace())
            return {
                "mode": "live",
                "validation": tools.validate_body_action(action, capability_id, risk=risk),
            }
        except Exception as exc:  # noqa: BLE001
            logger.debug("validate_body_action failed: %s", exc)
            self._unavailable(
                "validate_body_action",
                str(exc),
                code="BODY_ACTION_VALIDATION_FAILED",
            )

    async def get_calibration_status(self, *, component: str | None = None) -> dict[str, Any]:
        """Return calibration status for the body or a component."""
        try:
            from rosclaw.body.mcp_tools import BodyMcpTools

            tools = BodyMcpTools(workspace=self._body_workspace())
            return {
                "mode": "live",
                "calibration": tools.get_calibration_status(component=component),
            }
        except Exception as exc:  # noqa: BLE001
            logger.debug("get_calibration_status failed: %s", exc)
            self._unavailable(
                "get_calibration_status",
                str(exc),
                code="CALIBRATION_QUERY_FAILED",
            )

    # ------------------------------------------------------------------
    # rosclawd control-plane tools
    # ------------------------------------------------------------------

    async def get_runtime_status(self) -> dict[str, Any]:
        """Return daemon status without initializing an in-process Runtime."""

        try:
            result = await asyncio.to_thread(self._daemon_client.get_runtime_status)
        except Exception as exc:  # noqa: BLE001
            self._raise_daemon_error("get_runtime_status", exc)
        return {
            **result,
            "execution_mode": "NONE",
            "trust_level": "DAEMON_REPORTED",
            "usable_for_real_execution": False,
        }

    async def request_action(
        self,
        *,
        capability_id: str,
        arguments: dict[str, Any],
        execution_mode: str = "SHADOW",
        body_snapshot_hash: str,
        principal_id: str = "",
        approval_id: str | None = None,
        body_id: str | None = None,
        action_id: str | None = None,
        deadline_at: str | datetime | None = None,
        required_evidence: str = "TASK_VERIFIED",
        timeout_sec: float = 30.0,
        wait_timeout_sec: float = 2.0,
    ) -> dict[str, Any]:
        """Submit a structured action request; only rosclawd can authorize REAL."""

        action, mode = self._build_action(
            capability_id=capability_id,
            arguments=arguments,
            execution_mode=execution_mode,
            body_snapshot_hash=body_snapshot_hash,
            principal_id=principal_id,
            approval_id=approval_id,
            body_id=body_id,
            action_id=action_id,
            deadline_at=deadline_at,
            required_evidence=required_evidence,
            timeout_sec=timeout_sec,
        )
        if action_id and mode.value == "SHADOW" and isinstance(self._daemon_client, DaemonClient):
            try:
                result = await asyncio.to_thread(self._daemon_client.reconcile_action, action)
            except DaemonRequestError as exc:
                if exc.code != "ACTION_NOT_FOUND":
                    self._raise_daemon_error("request_action", exc)
            except Exception as exc:  # noqa: BLE001
                self._raise_daemon_error("request_action", exc)
            else:
                return self._action_result_metadata(result, mode.value)
        submission = _ActionSubmission() if mode.value == "SHADOW" and self._supervise_shadow else None
        operation = self._submit_action(
            action, mode.value, timeout_sec, wait_timeout_sec, submission=submission
        )
        if submission is not None:
            return await self._await_host_operation(operation, submission=submission)
        return await operation

    async def _submit_action(
        self,
        action: Any,
        mode: str,
        timeout_sec: float,
        wait_timeout_sec: float,
        *,
        submission: _ActionSubmission | None = None,
    ) -> dict[str, Any]:
        managed_session = action.session_id == action.action_id and not os.environ.get(
            "ROSCLAW_AGENT_SESSION"
        )
        creation_id = (
            uuid.uuid4().hex
            if managed_session and isinstance(self._daemon_client, DaemonClient)
            else None
        )
        # An owned create can be cleaned up even when its acknowledgement is lost.
        session_cleanup_due = creation_id is not None
        try:
            session_ttl_ms = min(
                3_600_000,
                max(60_000, int((float(timeout_sec) + 30.0) * 1000)),
            )
            session_options: dict[str, Any] = {
                "session_id": action.session_id,
                "actor_id": action.actor_id,
                "agent_framework": action.agent_framework,
                "body_scope": [action.body_id],
                "capability_scope": [action.capability_id],
                "ttl_ms": session_ttl_ms,
            }
            if creation_id is not None:
                session_options["creation_id"] = creation_id
            session = await asyncio.to_thread(
                lambda: self._daemon_client.create_session(**session_options)
            )
            owns_session = (
                managed_session
                if creation_id is None
                else (
                    isinstance(session, dict) and session.get("session_created_by_request") is True
                )
            )
            session_cleanup_due = owns_session
            submit = self._daemon_client.request_action
            if submission is None:
                ticket = await asyncio.to_thread(submit, action)
            else:
                ticket = await asyncio.to_thread(submission.request, submit, action)
            if mode == "SHADOW" and self._supervise_shadow and owns_session:
                self._start_action_supervisor(
                    action, ticket, creation_id, owns_session=managed_session
                )
            result = ticket
            if wait_timeout_sec > 0:
                try:
                    result = await asyncio.to_thread(
                        self._daemon_client.wait_for_action,
                        action.action_id,
                        timeout_sec=wait_timeout_sec,
                    )
                except DaemonRequestError as exc:
                    if exc.code != "ACTION_WAIT_TIMEOUT":
                        raise
        except asyncio.CancelledError:
            # Cancelling the await leaves the to_thread call running. Revoke
            # only this request's Session creation and let rosclawd apply its
            # orphan policy if the action was admitted.
            if (
                session_cleanup_due
                and managed_session
                and action.action_id not in self._action_supervisors
            ):
                await asyncio.shield(
                    self._close_managed_session(
                        action.session_id, "request_action_cancelled", creation_id
                    )
                )
            raise
        except MCPError:
            raise
        except Exception as exc:  # noqa: BLE001
            if session_cleanup_due and getattr(exc, "code", None) != "DAEMON_UPGRADE_REQUIRED":
                await self._close_managed_session(
                    action.session_id, "request_action_failed", creation_id
                )
            self._raise_daemon_error("request_action", exc)
        if owns_session and result.get("state") in {"FINISHED", "CANCELLED"}:
            await self._close_managed_session(action.session_id, "action_finished", creation_id)
        return self._action_result_metadata(result, mode)

    async def _await_host_operation(
        self,
        operation: Coroutine[Any, Any, dict[str, Any]],
        *,
        submission: _ActionSubmission | None = None,
    ) -> dict[str, Any]:
        """Keep admission and acknowledgement tied to the transport lifetime."""
        if self._closing:
            operation.close()
            raise MCPError("ACTION_HOST_CLOSED", "The action transport is closing.")
        task = asyncio.create_task(operation)
        self._host_operations.add(task)
        task.add_done_callback(self._host_operation_done)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if submission is not None and submission.revoke_if_pending():
                # A cancelled waiter may detach from an in-flight submission. If only
                # Session creation started, revoke that attempt before dispatching.
                from anyio import CancelScope

                task.cancel()
                with CancelScope(shield=True):
                    await asyncio.gather(task, return_exceptions=True)
            raise

    def _host_operation_done(self, task: asyncio.Task[dict[str, Any]]) -> None:
        self._host_operations.discard(task)
        if not task.cancelled():
            # Retrieve failures even if the tool waiter already detached.
            task.exception()

    def _start_action_supervisor(
        self,
        action: Any,
        ticket: dict[str, Any],
        creation_id: str | None,
        *,
        owns_session: bool,
    ) -> None:
        if (
            ticket.get("state") not in {"QUEUED", "RUNNING"}
            or not isinstance(ticket.get("action_lease"), dict)
            or ticket.get("action_id") != action.action_id
            or ticket.get("session_id") != action.session_id
            or action.action_id in self._action_supervisors
        ):
            return
        self._launch_action_supervisor(action, creation_id, owns_session=owns_session)

    def _launch_action_supervisor(
        self,
        action: Any,
        creation_id: str | None,
        *,
        owns_session: bool,
        pending_proposal_id: str | None = None,
    ) -> None:
        if action.action_id in self._action_supervisors:
            return
        if isinstance(self._daemon_client, DaemonClient):
            self._daemon_client.stop_tracking_action_lease(action.action_id)
        self._action_supervisors[action.action_id] = _ActionSupervisor(
            task=asyncio.create_task(
                self._supervise_action(
                    action,
                    creation_id,
                    owns_session=owns_session,
                    pending_proposal_id=pending_proposal_id,
                )
            ),
            session_id=action.session_id,
            creation_id=creation_id,
            owns_session=owns_session,
        )

    async def _supervise_action(
        self,
        action: Any,
        creation_id: str | None,
        *,
        owns_session: bool,
        pending_proposal_id: str | None,
    ) -> None:
        """Renew an admitted action only while its host and execution deadline remain active."""
        interval = action.renew_interval_ms / 1000.0
        deadline = asyncio.get_running_loop().time() + max(
            0.0, (action.deadline_at - datetime.now(UTC)).total_seconds()
        )
        close_reason = "host_action_supervision_ended"
        try:
            if pending_proposal_id is not None and not await self._wait_for_operator_admission(
                pending_proposal_id, action.action_id, deadline, interval
            ):
                return
            while asyncio.get_running_loop().time() < deadline:
                try:
                    await asyncio.to_thread(
                        self._daemon_client.renew_action_lease, action.action_id, action.session_id
                    )
                except DaemonRequestError as exc:
                    if exc.code == "ACTION_NOT_ACTIVE":
                        close_reason = "action_finished"
                        return
                    if exc.code in {"ACTION_LEASE_EXPIRED", "ACTION_DEADLINE_EXPIRED"}:
                        # The watchdog owns the terminal reason for an expired action.
                        owns_session = False
                        return
                    raise
                remaining = deadline - asyncio.get_running_loop().time()
                await asyncio.sleep(max(0.0, min(interval, remaining)))
            # The daemon owns deadline enforcement and the resulting receipt.
            return
        except Exception as exc:
            logger.warning("Action supervision ended for %s: %s", action.action_id, exc)
        finally:
            # Closing a Session at its deadline can race the daemon's deadline
            # watchdog and hide the real terminal reason.
            try:
                if owns_session and asyncio.get_running_loop().time() < deadline:
                    await self._close_managed_session(action.session_id, close_reason, creation_id)
            finally:
                self._action_supervisors.pop(action.action_id, None)

    async def _wait_for_operator_admission(
        self, request_id: str, action_id: str, deadline: float, interval: float
    ) -> bool:
        while asyncio.get_running_loop().time() < deadline:
            response = await asyncio.to_thread(
                self._daemon_client.get_operator_proposal, request_id
            )
            proposal = response.get("proposal")
            if not isinstance(proposal, dict) or proposal.get("action_id") != action_id:
                return False
            state = proposal.get("state")
            if state in {"SUBMITTED", "TERMINAL"}:
                return True
            if state not in {"CREATED", "PRESENTED", "ACCEPTED", "PERMIT_ISSUED"}:
                return False
            remaining = deadline - asyncio.get_running_loop().time()
            await asyncio.sleep(max(0.0, min(interval, 0.25, remaining)))
        return False

    async def _close_managed_session(
        self, session_id: str, reason: str, creation_id: str | None
    ) -> None:
        from anyio import CancelScope

        with CancelScope(shield=True):
            try:
                if creation_id is None:
                    await asyncio.to_thread(
                        self._daemon_client.close_session, session_id, reason=reason
                    )
                else:
                    await asyncio.to_thread(
                        self._daemon_client.close_owned_session,
                        session_id,
                        creation_id=creation_id,
                        reason=reason,
                    )
            except DaemonRequestError as exc:
                if exc.code not in {"SESSION_NOT_FOUND", "SESSION_CREATION_MISMATCH"}:
                    logger.warning("Could not close managed session %s: %s", session_id, exc)
            except Exception as exc:
                logger.warning("Could not close managed session %s: %s", session_id, exc)

    async def aclose(self) -> None:
        """End this transport's action supervision and close its owned Sessions."""
        self._closing = True
        operations = tuple(self._host_operations)
        for operation in operations:
            operation.cancel()
        if operations:
            await asyncio.gather(*operations, return_exceptions=True)
        pending = tuple(self._action_supervisors.items())
        for _, supervisor in pending:
            supervisor.task.cancel()
        if pending:
            await asyncio.gather(*(value.task for _, value in pending), return_exceptions=True)
            # A task can be cancelled before its coroutine starts.
            for action_id, supervisor in pending:
                if self._action_supervisors.get(action_id) == supervisor:
                    self._action_supervisors.pop(action_id)
                    if supervisor.owns_session:
                        await self._close_managed_session(
                            supervisor.session_id, "action_host_closed", supervisor.creation_id
                        )

    def prepare_operator_action(
        self,
        *,
        capability_id: str,
        arguments: dict[str, Any],
        body_snapshot_hash: str,
        body_id: str | None = None,
        action_id: str | None = None,
        deadline_at: str | datetime | None = None,
        required_evidence: str = "TASK_VERIFIED",
        timeout_sec: float = 30.0,
        display: dict[str, Any] | None = None,
    ) -> PreparedOperatorAction:
        """Prepare one exact REAL proposal without issuing a permit or dispatching it."""

        from rosclaw.daemon.permits import action_intent_hash

        action_id = action_id or f"action_{uuid.uuid4().hex}"
        action, _mode = self._build_action(
            capability_id=capability_id,
            arguments=arguments,
            execution_mode="REAL",
            body_snapshot_hash=body_snapshot_hash,
            body_id=body_id,
            action_id=action_id,
            session_id=action_id,
            deadline_at=deadline_at,
            required_evidence=required_evidence,
            timeout_sec=timeout_sec,
        )
        approval_request = {
            "schema_version": "rosclaw.operator_confirmation.v1",
            "action_id": action.action_id,
            "action_intent_hash": action_intent_hash(action),
            "body_id": action.body_id,
            "capability_id": action.capability_id,
            "execution_mode": "REAL",
            "risk_class": action.risk_class,
            "deadline_at": action.to_dict()["deadline_at"],
            "single_use": True,
            "display": dict(display or {}),
            "interaction": {
                "kind": "mcp_elicitation",
                "approve_label": "Confirm",
                "decline_label": "Cancel",
            },
        }
        return PreparedOperatorAction(action=action, approval_request=approval_request)

    async def confirm_operator_action(
        self,
        prepared: PreparedOperatorAction,
        *,
        principal_id: str,
        confirmation: dict[str, Any],
        wait_timeout_sec: float = 2.0,
        permit_ttl_sec: float = 60.0,
    ) -> dict[str, Any]:
        """Submit a host-confirmed action through the enrolled Operator Broker.

        The MCP process is never allowed to arm rosclawd or issue a Permit.  It creates an
        exact daemon-owned proposal and asks rosclaw-operatord to sign the already accepted
        MCP form decision.  rosclawd verifies that proof, then performs arm/Permit/submit
        internally and atomically.
        """

        action = prepared.action
        expected_hash = prepared.approval_request.get("action_intent_hash")
        supplied_hash = confirmation.get("action_intent_hash")
        if confirmation.get("accepted") is not True or supplied_hash != expected_hash:
            raise MCPError(
                "OPERATOR_CONFIRMATION_INVALID",
                "The operator confirmation was not accepted or did not match the exact action.",
            )
        if not principal_id.strip():
            raise MCPError(
                "OPERATOR_PRINCIPAL_REQUIRED",
                "A trusted operator principal is required for REAL confirmation.",
            )
        if self._require_sync_real and wait_timeout_sec < max(
            0.0, (action.deadline_at - datetime.now(UTC)).total_seconds()
        ):
            raise MCPError(
                "REAL_TRANSPORT_REQUIRES_WAIT",
                "Use the stdio harness for live REAL tickets, or wait through the action deadline.",
            )
        reason = str(confirmation.get("reason") or "Accepted through MCP elicitation")
        operation = self._submit_confirmed_action(
            prepared, expected_hash, principal_id, reason, wait_timeout_sec, permit_ttl_sec
        )
        if self._supervise_real:
            return await self._await_host_operation(operation)
        return await operation

    async def _submit_confirmed_action(
        self,
        prepared: PreparedOperatorAction,
        expected_hash: Any,
        principal_id: str,
        reason: str,
        wait_timeout_sec: float,
        permit_ttl_sec: float,
    ) -> dict[str, Any]:
        action = prepared.action
        creation_id = uuid.uuid4().hex
        owns_session = False
        historical = False
        proposal_id = ""
        session_closed = False
        session_cleanup_error: str | None = None
        try:
            before = await asyncio.to_thread(self._daemon_client.get_runtime_status)
            pending = await asyncio.to_thread(
                self._daemon_client.create_operator_proposal,
                action,
                display=dict(prepared.approval_request.get("display") or {}),
                ttl_sec=min(60.0, max(1.0, float(permit_ttl_sec))),
                session_creation_id=creation_id,
            )
            owns_session = pending.get("session_created_by_request") is True
            proposal = pending.get("proposal")
            if not isinstance(proposal, dict) or not proposal.get("request_id"):
                raise RuntimeError("rosclawd returned no operator proposal")
            proposal_id = str(proposal["request_id"])
            daemon_generation = proposal.get("daemon_instance_id")
            historical = proposal.get("state") in {"SUBMITTED", "TERMINAL"}
            if historical:
                await self._read_committed_operator_acceptance(
                    proposal_id, action, expected_hash, daemon_generation, principal_id
                )
                result = await asyncio.to_thread(
                    self._daemon_client.get_action_status, action.action_id
                )
                return self._confirmed_action_result(result, expected_hash)
            decision_params = {
                "request_id": proposal_id,
                "action_intent_hash": expected_hash,
                "approve": True,
                "reason": reason,
                "requested_principal": principal_id,
            }
            try:
                remaining = max(0.0, (action.deadline_at - datetime.now(UTC)).total_seconds())
                async with asyncio.timeout(remaining):
                    decision = await self._send_operator_confirmation(decision_params)
            except (OSError, json.JSONDecodeError):
                decision = await self._read_committed_operator_acceptance(
                    proposal_id, action, expected_hash, daemon_generation, principal_id
                )
            if (
                isinstance(decision, dict)
                and decision.get("error_code") == "OPERATOR_DECISION_UNKNOWN"
            ):
                decision = await self._read_committed_operator_acceptance(
                    proposal_id, action, expected_hash, daemon_generation, principal_id
                )
            if not isinstance(decision, dict) or decision.get("ok") is not True:
                detail = decision.get("error") if isinstance(decision, dict) else decision
                raise RuntimeError(f"rosclaw-operatord rejected MCP confirmation: {detail}")
            if decision.get("approved") is not True:
                raise RuntimeError("rosclaw-operatord did not approve the exact MCP action")
            # The broker submitted on behalf of this Unix peer.  Read the owner-checked
            # status through this DaemonClient and adopt its lease before waiting; otherwise
            # renewal state would remain stranded in the short-lived operatord RPC handler.
            result = await asyncio.to_thread(
                self._daemon_client.track_action_lease, action.action_id
            )
            if self._supervise_real and owns_session:
                self._start_action_supervisor(
                    action, result, creation_id, owns_session=owns_session
                )
            if wait_timeout_sec > 0:
                try:
                    result = await asyncio.to_thread(
                        self._daemon_client.wait_for_action,
                        action.action_id,
                        timeout_sec=wait_timeout_sec,
                    )
                except Exception as exc:  # noqa: BLE001 - preserve accepted long action
                    if str(getattr(exc, "code", "")) != "ACTION_WAIT_TIMEOUT":
                        raise
                    # The broker already submitted this action. Hand its live ticket to
                    # the transport owner without requiring another tool call.
                    result = await asyncio.to_thread(
                        self._daemon_client.get_action_status,
                        action.action_id,
                    )
        except asyncio.CancelledError:
            if not historical and action.action_id not in self._action_supervisors:
                await asyncio.shield(
                    self._close_managed_session(
                        action.session_id, "confirmation_wait_cancelled", creation_id
                    )
                )
            raise
        except Exception as exc:  # noqa: BLE001
            if proposal_id and owns_session:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(
                        self._daemon_client.cancel_operator_proposal, proposal_id
                    )
            if not historical:
                await self._close_managed_session(
                    action.session_id, "confirmation_failed", creation_id
                )
            if isinstance(exc, MCPError):
                raise
            self._raise_daemon_error("confirm_operator_action", exc)

        armed_by_confirmation = False
        with contextlib.suppress(Exception):
            after = await asyncio.to_thread(self._daemon_client.get_runtime_status)
            armed_by_confirmation = (
                str(before.get("supervision_state")) != "ARMED"
                and str(after.get("supervision_state")) == "ARMED"
            )
        if owns_session and result.get("state") in {"FINISHED", "CANCELLED"}:
            try:
                await asyncio.to_thread(
                    self._daemon_client.close_owned_session,
                    action.session_id,
                    creation_id=creation_id,
                    reason="confirmed_action_finished",
                )
                session_closed = True
            except Exception as exc:  # noqa: BLE001
                session_cleanup_error = str(exc)
                logger.warning(
                    "Could not close terminal operator-action session %s: %s",
                    action.session_id,
                    exc,
                )
        return self._confirmed_action_result(
            result,
            expected_hash,
            armed_by_confirmation=armed_by_confirmation,
            session_closed=session_closed,
            session_cleanup_error=session_cleanup_error,
        )

    def _confirmed_action_result(
        self,
        result: dict[str, Any],
        expected_hash: Any,
        *,
        armed_by_confirmation: bool = False,
        session_closed: bool = False,
        session_cleanup_error: str | None = None,
    ) -> dict[str, Any]:
        return {
            **self._action_result_metadata(result, "REAL"),
            "operator_confirmation": {
                "schema_version": "rosclaw.operator_confirmation_result.v1",
                "accepted": True,
                "action_intent_hash": expected_hash,
                "supervision_armed": armed_by_confirmation,
                "separate_arm_required": False,
                "permit_injected": True,
                "permit_exposed": False,
                "session_closed": session_closed,
                "session_cleanup_error": session_cleanup_error,
            },
        }

    async def _send_operator_confirmation(self, params: dict[str, Any]) -> Any:
        if self._operator_confirm is not None:
            return await self._operator_confirm(params)
        from rosclaw.agentd.operator_socket import operator_call
        from rosclaw.operatord.server import default_operatord_socket

        return await operator_call(
            default_operatord_socket(get_rosclaw_home()), "approvals.confirm_mcp_form", params
        )

    async def _read_committed_operator_acceptance(
        self,
        proposal_id: str,
        action: Any,
        intent_hash: Any,
        daemon_generation: Any,
        principal_id: str,
    ) -> dict[str, Any]:
        from rosclaw.contracts.operator.decision import DecisionReceiptV1

        response = await asyncio.to_thread(self._daemon_client.get_operator_proposal, proposal_id)
        proposal = response.get("proposal")
        expected = {
            "request_id": proposal_id,
            "action_id": action.action_id,
            "action_intent_hash": intent_hash,
            "body_id": action.body_id,
            "body_snapshot_hash": action.body_snapshot_hash,
            "capability_id": action.capability_id,
            "execution_mode": "REAL",
            "daemon_instance_id": daemon_generation,
            "operator_principal": principal_id.strip(),
        }
        if (
            daemon_generation
            and isinstance(proposal, dict)
            and all(proposal.get(field) == value for field, value in expected.items())
            and proposal.get("state") in {"SUBMITTED", "TERMINAL"}
        ):
            with contextlib.suppress(KeyError, TypeError, ValueError):
                receipt = DecisionReceiptV1.from_dict(proposal["decision_receipt"])
                identity = await asyncio.to_thread(self._daemon_client.daemon_identity)
                if (
                    receipt.decision == "ACCEPT"
                    and receipt.proposal_id == proposal_id
                    and receipt.canonical_args_hash == intent_hash
                    and receipt.operator_principal == principal_id.strip()
                    and receipt.daemon_instance_id == daemon_generation
                    and receipt.capability_id == action.capability_id
                    and receipt.execution_mode == "REAL"
                    and receipt.daemon_key_id == identity.get("daemon_key_id")
                    and receipt.verify_signature(str(identity.get("public_key_pem") or ""))
                ):
                    return {"ok": True, "approved": True}
        raise MCPError(
            "OPERATOR_DECISION_UNKNOWN",
            "The broker response was lost. Query the original proposal and action IDs.",
            details={"request_id": proposal_id, "action_id": action.action_id},
        )

    async def defer_operator_action(
        self,
        prepared: PreparedOperatorAction,
        *,
        display: dict[str, Any] | None = None,
        ttl_sec: float = 60.0,
    ) -> dict[str, Any]:
        """Create a pending exact action for a separate trusted Operator Broker."""

        from rosclaw.daemon.permits import action_intent_hash

        expected_hash = prepared.approval_request.get("action_intent_hash")
        if self._require_sync_real:
            raise MCPError(
                "REAL_TRANSPORT_REQUIRES_WAIT",
                "Use the stdio harness to supervise a deferred REAL approval.",
            )
        if action_intent_hash(prepared.action) != expected_hash:
            raise MCPError(
                "OPERATOR_PROPOSAL_INTENT_MISMATCH",
                "Prepared action no longer matches its displayed operator proposal.",
            )
        creation_id = uuid.uuid4().hex
        try:
            result = await asyncio.to_thread(
                self._daemon_client.create_operator_proposal,
                prepared.action,
                display=dict(display or prepared.approval_request.get("display") or {}),
                ttl_sec=ttl_sec,
                session_creation_id=creation_id,
            )
        except asyncio.CancelledError:
            await asyncio.shield(
                self._close_managed_session(
                    prepared.action.session_id, "proposal_wait_cancelled", creation_id
                )
            )
            raise
        except Exception as exc:  # noqa: BLE001
            await self._close_managed_session(
                prepared.action.session_id, "proposal_failed", creation_id
            )
            self._raise_daemon_error("defer_operator_action", exc)
        proposal = result.get("proposal")
        if (
            self._supervise_real
            and result.get("session_created_by_request") is True
            and isinstance(proposal, dict)
            and proposal.get("action_id") == prepared.action.action_id
            and isinstance(proposal.get("request_id"), str)
        ):
            self._launch_action_supervisor(
                prepared.action,
                creation_id,
                owns_session=result.get("session_created_by_request") is True,
                pending_proposal_id=proposal["request_id"],
            )
        return {
            **self._action_result_metadata(result, "REAL"),
            "permit_injected": False,
            "permit_exposed": False,
        }

    def _build_action(
        self,
        *,
        capability_id: str,
        arguments: dict[str, Any],
        execution_mode: str,
        body_snapshot_hash: str,
        principal_id: str = "",
        approval_id: str | None = None,
        body_id: str | None = None,
        action_id: str | None = None,
        session_id: str | None = None,
        deadline_at: str | datetime | None = None,
        required_evidence: str = "TASK_VERIFIED",
        timeout_sec: float = 30.0,
    ) -> tuple[Any, Any]:
        """Build the immutable action shared by normal and interactive submission paths."""

        from rosclaw.kernel import (
            ActionEnvelope,
            AuthorizationContext,
            EvidenceLevel,
            ExecutionMode,
            VerificationPolicy,
        )

        if self.fixture_mode:
            self._unavailable(
                "request_action",
                "Fixture mode cannot submit actions to rosclawd.",
                code="FIXTURE_ACTION_FORBIDDEN",
            )
        if not isinstance(arguments, dict):
            raise MCPError("INVALID_ARGUMENT", "arguments must be an object")
        try:
            mode = ExecutionMode(str(execution_mode).upper())
        except ValueError as exc:
            raise MCPError(
                "INVALID_EXECUTION_MODE",
                f"Unsupported execution mode {execution_mode!r}.",
            ) from exc
        allowed_modes = {ExecutionMode.SHADOW, ExecutionMode.REAL}
        if os.environ.get("ROSCLAW_ROS_EXPERT") == "1":
            allowed_modes.add(ExecutionMode.SIMULATION)
        if mode not in allowed_modes:
            raise MCPError(
                "INVALID_EXECUTION_MODE",
                "request_action accepts only SHADOW or REAL; use sandbox tools for simulation.",
            )
        try:
            evidence = EvidenceLevel(str(required_evidence).upper())
        except ValueError as exc:
            raise MCPError(
                "INVALID_EVIDENCE_LEVEL",
                f"Unsupported evidence level {required_evidence!r}.",
            ) from exc

        resolved_action_id = action_id or f"action_{uuid.uuid4().hex}"
        default_session_id = resolved_action_id
        action_kwargs: dict[str, Any] = {
            "actor_id": os.environ.get("ROSCLAW_AGENT_ACTOR", "rosclaw-mcp"),
            "agent_framework": os.environ.get("ROSCLAW_AGENT_CLIENT", "mcp"),
            "session_id": session_id or os.environ.get("ROSCLAW_AGENT_SESSION", default_session_id),
            "action_id": resolved_action_id,
            "body_id": body_id or self.robot_id,
            "body_snapshot_hash": body_snapshot_hash,
            "capability_id": capability_id,
            "arguments": arguments,
            "execution_mode": mode,
            "authorization": AuthorizationContext(
                principal_id=principal_id,
                approved=False,
                approval_id=approval_id,
                scopes=[],
            ),
            "verification_policy": VerificationPolicy(
                required_evidence=evidence,
                timeout_sec=timeout_sec,
                fail_closed=True,
            ),
        }
        if deadline_at is not None:
            if isinstance(deadline_at, datetime):
                parsed_deadline = deadline_at
            elif isinstance(deadline_at, str):
                try:
                    parsed_deadline = datetime.fromisoformat(
                        deadline_at.strip().replace("Z", "+00:00")
                    )
                except ValueError as exc:
                    raise MCPError(
                        "INVALID_DEADLINE",
                        "deadline_at must be an ISO 8601 timestamp.",
                    ) from exc
            else:
                raise MCPError(
                    "INVALID_DEADLINE",
                    "deadline_at must be an ISO 8601 timestamp.",
                )
            if parsed_deadline.tzinfo is None:
                raise MCPError(
                    "INVALID_DEADLINE",
                    "deadline_at must include a timezone offset.",
                )
            action_kwargs["deadline_at"] = parsed_deadline
        return ActionEnvelope(**action_kwargs), mode

    async def get_action_status(self, action_id: str) -> dict[str, Any]:
        """Read daemon queue state and any terminal ExecutionReceipt."""

        try:
            result = await asyncio.to_thread(
                self._daemon_client.get_action_status,
                action_id,
            )
        except Exception as exc:  # noqa: BLE001
            self._raise_daemon_error("get_action_status", exc)
        return self._action_result_metadata(result, "UNKNOWN")

    async def get_execution_receipt(self, action_id: str) -> dict[str, Any]:
        """Read the historical receipt from the daemon."""
        try:
            result = await asyncio.to_thread(self._daemon_client.get_execution_receipt, action_id)
        except Exception as exc:  # noqa: BLE001
            self._raise_daemon_error("get_execution_receipt", exc)
        return self._action_result_metadata(result, "UNKNOWN")

    async def get_approval_status(self, request_id: str) -> dict[str, Any]:
        """Read one owned Operator Broker proposal without decision secrets."""

        try:
            result = await asyncio.to_thread(
                self._daemon_client.get_operator_proposal,
                request_id,
            )
        except Exception as exc:  # noqa: BLE001
            self._raise_daemon_error("get_approval_status", exc)
        return self._action_result_metadata(result, "REAL")

    async def cancel_approval(self, request_id: str) -> dict[str, Any]:
        """Cancel one owned pending proposal before an Operator decides it."""

        try:
            result = await asyncio.to_thread(
                self._daemon_client.cancel_operator_proposal,
                request_id,
            )
        except Exception as exc:  # noqa: BLE001
            self._raise_daemon_error("cancel_approval", exc)
        return self._action_result_metadata(result, "REAL")

    async def cancel_action(self, action_id: str) -> dict[str, Any]:
        """Request cancellation and read the terminal receipt for the outcome."""

        try:
            result = await asyncio.to_thread(
                self._daemon_client.cancel_action,
                action_id,
            )
        except Exception as exc:  # noqa: BLE001
            self._raise_daemon_error("cancel_action", exc)
        return self._action_result_metadata(result, "UNKNOWN")

    async def emergency_stop(self, reason: str) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload(
                {
                    "request_id": None,
                    "reason": reason,
                    "targets": [],
                    "request_dispatched": False,
                    "driver_acknowledged": False,
                    "physical_stop_observed": False,
                    "stopped": False,
                    "final_status": "UNVERIFIED",
                    "note": (
                        "Fixture mode cannot stop hardware. Activate the physical E-stop "
                        "if a robot may be moving."
                    ),
                }
            )
        try:
            return await asyncio.to_thread(
                SafetyClient(self._daemon_client).emergency_stop,
                reason,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("emergency_stop through rosclawd failed: %s", exc)
            self._raise_daemon_error(
                "emergency_stop",
                exc,
                suffix=" Activate the certified physical E-stop immediately.",
            )

    @staticmethod
    def _action_result_metadata(
        result: dict[str, Any],
        fallback_mode: str,
    ) -> dict[str, Any]:
        receipt = result.get("receipt")
        receipt_data = receipt if isinstance(receipt, dict) else {}
        return {
            **result,
            "execution_mode": str(
                receipt_data.get("execution_mode") or result.get("execution_mode") or fallback_mode
            ),
            "trust_level": str(receipt_data.get("trust_level", "UNVERIFIED")),
            "usable_for_real_execution": bool(receipt_data.get("usable_for_real_execution", False)),
        }

    def _raise_daemon_error(
        self,
        operation: str,
        exc: Exception,
        *,
        suffix: str = "",
    ) -> NoReturn:
        code = str(getattr(exc, "code", "ROSCLAWD_UNAVAILABLE"))
        details = getattr(exc, "details", {})
        raise MCPError(
            code,
            f"{operation} through rosclawd failed: {exc}.{suffix}",
            details={
                "operation": operation,
                "daemon_error": details if isinstance(details, dict) else {},
                "execution_mode": "UNKNOWN",
                "trust_level": "UNAVAILABLE",
                "usable_for_real_execution": False,
            },
        ) from exc
