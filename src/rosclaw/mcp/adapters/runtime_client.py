"""Unified facade that isolates MCP tools from direct ROS/hardware access."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import logging
import os
import re
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from math import isfinite
from pathlib import Path
from threading import BoundedSemaphore
from typing import TYPE_CHECKING, Any, NoReturn

from rosclaw.body.registry import BodyRegistryManager
from rosclaw.body.resolver import BodyResolver
from rosclaw.contracts.common import fact_digest, fact_json
from rosclaw.contracts.observation import valid_observation
from rosclaw.daemon.client import (
    DaemonClient,
    DaemonClientError,
    DaemonRequestError,
    DaemonUnavailableError,
    check_action_ticket,
    check_stop,
    stop_failure,
    submission_outcome_unknown,
)
from rosclaw.daemon.protocol import valid_daemon_instance_id
from rosclaw.firstboot.workspace import get_rosclaw_home
from rosclaw.interaction.guarded import (
    REVIEW_SECONDS,
    BoundReview,
    check_guarded_action,
    read_response,
    submitted_ref,
)
from rosclaw.interaction.inventory import ActionInventory
from rosclaw.interaction.results import public_action_result
from rosclaw.interaction.schemas import ActionDisplay
from rosclaw.kernel.contracts import ActionEnvelope, PackContractError, action_intent_hash
from rosclaw.mcp.adapters.memory_client import MemoryClient
from rosclaw.mcp.adapters.practice_client import PracticeClient
from rosclaw.mcp.adapters.safety_client import SafetyClient, run_stop
from rosclaw.mcp.adapters.sandbox_client import SandboxClient
from rosclaw.mcp.adapters.skill_registry_client import SkillRegistryClient
from rosclaw.mcp.schemas.common import MCPError

if TYPE_CHECKING:
    from rosclaw.contracts.verification import SignedVerificationEvidence

logger = logging.getLogger("rosclaw.mcp.adapters.runtime_client")

# Only for a late admission ACK on a session closed during host shutdown.
_SHUTDOWN_RECEIPT_GRACE_SEC = 1.0


@dataclass(frozen=True)
class PreparedOperatorAction:
    """Exact REAL action plus the non-secret confirmation card shown by the host."""

    action: ActionEnvelope
    approval_request: dict[str, Any]
    generation: str | None = None
    form_generation: str | None = None
    _binding: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # The physical hash deliberately excludes action/session IDs. Bind the
        # entire local request too, without changing the signed wire contract.
        object.__setattr__(self, "_binding", self._digest(self.action, self.approval_request))

    @staticmethod
    def _digest(action: ActionEnvelope, card: dict[str, Any]) -> str:
        return fact_digest({"action": action.to_dict(), "card": card})

    def matches_approval(self, card: dict[str, Any]) -> bool:
        """Check the host's copy before it displays or defers a confirmation."""
        try:
            return (
                self._digest(self.action, card) == self._binding
                and fact_json(card) == fact_json(self.approval_request)
            )
        except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError, RuntimeError):
            return False

    def snapshot(self, error: MCPError) -> tuple[ActionEnvelope, dict[str, Any]]:
        """Validate and own the exact objects used across all admission awaits."""
        try:
            action = self.action.detached()
            card = copy.deepcopy(self.approval_request)
            if (
                self._digest(action, card) != self._binding
                or card["deadline_at"] != action.to_dict()["deadline_at"]
                or card["action_id"] != action.action_id
                or action.session_id != action.action_id
                or card["action_intent_hash"] != action_intent_hash(action)
            ):
                raise error
        except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError, RuntimeError):
            raise error from None
        return action, card


@dataclass(frozen=True)
class _PendingProposal:
    request_id: str
    generation: str


@dataclass
class _ActionSession:
    session_id: str
    creation_id: str | None
    cleanup: asyncio.Task[str | None] | None = field(default=None, init=False)


@dataclass
class _ActionSupervision(_ActionSession):
    task: asyncio.Task[None]


def validate_response_wait(seconds: float) -> None:
    """Reject invalid waits before opening a session or requesting approval."""
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or seconds < 0
        or (isinstance(seconds, float) and not isfinite(seconds))
    ):
        raise MCPError(
            "INVALID_ARGUMENT",
            "wait_timeout_sec must be finite and nonnegative. Use zero for an immediate ticket.",
        )


class RuntimeClient:
    """Daemon client with optional read-only archive and simulation adapters."""

    def __init__(
        self,
        *,
        project_root: Path,
        robot_id: str | None,
        runtime_profile: dict[str, Any],
        fixture_mode: bool = False,
        daemon_client: Any | None = None,
        operator_confirm: Any | None = None,
        supervise_actions: bool = True,
        tool_profile: str = "compat",
    ):
        self.project_root = project_root
        self.robot_id = robot_id or "rosclaw_default"
        self.runtime_profile = runtime_profile or {}
        self.fixture_mode = fixture_mode
        self._tool_profile = tool_profile
        if daemon_client is None:
            daemon_client = DaemonClient()
        self._daemon_client = daemon_client
        self._operator_confirm = operator_confirm
        self._supervise_actions = supervise_actions
        self._lease_workers: ThreadPoolExecutor | None = None
        # A batch of terminal actions or host shutdown must not flood the
        # daemon's ordinary client slots. Stop requests have their own path.
        self._session_closures = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="rosclaw-close"
        )
        self._submitting: dict[str, _ActionSession] = {}
        self._action_supervisors: dict[str, _ActionSupervision] = {}
        self._pending_admissions: set[asyncio.Future[Any]] = set()
        self._shutdown: asyncio.Task[None] | None = None
        self._closing = False
        self._sim_runtime: Any | None = None
        self._sandbox: Any | None = None
        self._simulation_slot = BoundedSemaphore(1)
        self._simulation_worker: ThreadPoolExecutor | None = None

    @property
    def independent_review(self) -> bool:
        uid = getattr(self._daemon_client, "expected_daemon_uid", None)
        return self._tool_profile == "harness" or (uid is not None and uid != os.geteuid())

    async def _simulate(self, operation: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        # Mutable simulation sessions require serialization. Cancellation of the
        # awaiter cannot release ownership while the underlying work still runs.
        if self._closing or not self._simulation_slot.acquire(blocking=False):
            self._unavailable(operation, "Simulation session is busy or closing.", code="SIM_BUSY")
        try:
            if self._simulation_worker is None:
                self._simulation_worker = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="mcp-sim"
                )
            job = self._simulation_worker.submit(self._run_sim, operation, *args, **kwargs)
        except BaseException:
            self._simulation_slot.release()
            raise
        job.add_done_callback(lambda _: self._simulation_slot.release())
        try:
            return await asyncio.wrap_future(job)
        except MCPError:
            raise
        except ImportError:
            self._unavailable(
                operation, "Install the simulation plugin.", code="PHYSICS_UNAVAILABLE"
            )
        except ValueError as exc:
            message = str(exc)
            code = message.split(":", 1)[0] if ":" in message else "SIMULATION_FAILED"
            self._unavailable(operation, message, code=code)
        except Exception as exc:
            self._unavailable(operation, str(exc), code="SIMULATION_FAILED")

    def _sandbox_call(self, operation: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if self._sandbox is None:
            from rosclaw.core.event_bus import EventBus
            from rosclaw.runtime.eurdf_loader import RobotRegistry
            from rosclaw.sandbox.runtime_adapter import SandboxRuntimeAdapter

            profile = RobotRegistry().get(self.robot_id)
            sandbox = SandboxRuntimeAdapter(
                config={
                    "robot_id": profile.robot_id if profile else self.robot_id,
                    "artifact_root": get_rosclaw_home() / "artifacts/sandbox",
                },
                event_bus=EventBus(),
            )
            sandbox.initialize()
            if not sandbox.has_physics:
                sandbox.stop()
                self._unavailable(
                    operation, "Install the MuJoCo plugin and model.", code="PHYSICS_UNAVAILABLE"
                )
            self._sandbox = sandbox
        adapter = SandboxClient(self._sandbox)
        if operation == "validate_trajectory":
            return adapter.validate_trajectory(*args, **kwargs)
        return adapter.simulate_step(*args, **kwargs)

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
        reason = message or "ROSClaw runtime is unavailable."
        raise MCPError(
            code,
            f"{operation} unavailable: {reason}",
            details={
                "operation": operation,
                "execution_mode": "UNKNOWN",
                "trust_level": "UNAVAILABLE",
                "usable_for_real_execution": False,
            },
        )

    async def get_robot_state(self) -> dict[str, Any]:
        """Read the daemon-owned Sense projection; never initialize local Runtime."""
        if self.fixture_mode:
            return self._fixture_state()

        def read() -> tuple[dict[str, Any], float]:
            state = self._daemon_client.get_robot_state()
            return state, time.time()

        try:
            result, received = await asyncio.to_thread(read)
            now = time.time()
            if valid_observation(result, now=now):
                return result
            # Host startup can stall the event loop after a valid RPC. Only
            # refresh a diagnostic that expired in transit, never an invalid
            # reply. Do not wait for another collector or cross a restart.
            if (
                now > received
                and valid_observation(result, now=received)
                and result["mode"] == "diagnostic"
            ):
                fresh = await asyncio.to_thread(
                    self._daemon_client.get_robot_state, wait_for_first_sec=0
                )
                if (
                    valid_observation(fresh, now=time.time())
                    and fresh["mode"] == "diagnostic"
                    and fresh["daemon_instance_id"] == result["daemon_instance_id"]
                    and fresh["robot_id"] == result["robot_id"]
                    and fresh["body_state"]["source"] == result["body_state"]["source"]
                ):
                    return fresh
        except Exception as exc:  # noqa: BLE001 - preserve daemon unavailability
            self._raise_daemon_error("get_robot_state", exc)
        self._unavailable(
            "get_robot_state",
            "Daemon returned no valid read-only Sense provenance.",
            code="STATE_PROVENANCE_UNAVAILABLE",
        )

    async def list_skills(
        self, *, skill_type: str | None = None, full_ids: bool = False
    ) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload({"skills": [], "count": 0})

        def read() -> dict[str, Any]:
            from rosclaw.skill.service import SkillService

            return SkillRegistryClient(SkillService().runtime_registry).list_skills(
                skill_type=skill_type, full_ids=full_ids
            )

        try:
            return await asyncio.to_thread(read)
        except Exception as exc:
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
        if self._tool_profile != "compat":
            self._unavailable(
                "query_memory", "Use the scoped physical query.", code="ARCHIVE_DISABLED"
            )
        try:
            return await asyncio.to_thread(
                MemoryClient.read_archive,
                get_rosclaw_home(),
                self.robot_id,
                instruction=instruction,
                limit=limit,
                outcome_filter=outcome_filter,
            )
        except Exception as exc:
            self._unavailable("query_memory", str(exc), code="MEMORY_QUERY_FAILED")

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
        return await self._simulate(
            "validate_trajectory",
            trajectory=trajectory,
            safety_level=safety_level,
        )

    async def sandbox_run(self, joint_positions: list[float]) -> dict[str, Any]:
        if self.fixture_mode:
            return self._fixture_payload(
                {
                    "physics_state": {},
                    "has_physics": False,
                    "note": "Explicit fixture mode; no physics was executed.",
                }
            )
        result = await self._simulate("sandbox_run", joint_positions)
        if not result.get("has_physics", False):
            self._unavailable("sandbox_run", result.get("note", "Physics unavailable."))
        return result

    def _run_sim(self, method: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if method in {"validate_trajectory", "sandbox_run"}:
            return self._sandbox_call(method, *args, **kwargs)
        if self._sim_runtime is None:
            from rosclaw.sim.runtime import SimulationRuntime

            self._sim_runtime = SimulationRuntime()
        return getattr(self._sim_runtime, method.removeprefix("sim_"))(*args, **kwargs)

    async def sim_get_capabilities(self) -> dict[str, Any]:
        """Probe the MuJoCo simulation runtime capabilities (probed, never guessed)."""
        if self.fixture_mode:
            return self._fixture_payload(
                {"backend": "mujoco", "capabilities": {}, "usable_for_real_execution": False}
            )
        return await self._simulate("sim_get_capabilities")

    async def sim_load_model(self, asset_ref: str) -> dict[str, Any]:
        """Load a task-local or e-URDF zoo MJCF into the simulation runtime."""
        if self.fixture_mode:
            return self._fixture_payload({"model_ref": "simmdl_fixture000000", "compiled": False})
        return await self._simulate("sim_load_model", asset_ref)

    async def sim_inspect_model(self, model_ref: str) -> dict[str, Any]:
        """Inspect a compiled model: bodies, joints, actuators, sensors, options."""
        if self.fixture_mode:
            return self._fixture_payload({"model_ref": model_ref, "nq": 0, "nv": 0, "nu": 0})
        return await self._simulate("sim_inspect_model", model_ref)

    async def sim_patch_model(
        self, model_ref: str, patches: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Apply structured MjSpec patches; produces a new immutable model ref."""
        if self.fixture_mode:
            return self._fixture_payload({"ok": False, "note": "fixture mode; no patch applied"})
        return await self._simulate("sim_patch_model", model_ref, patches)

    async def sim_snapshot(self, model_ref: str, state_ref: str | None = None) -> dict[str, Any]:
        """Snapshot a full resumable physics state bound to the model digest."""
        if self.fixture_mode:
            return self._fixture_payload({"state_ref": "simsta_fixture000000"})
        return await self._simulate("sim_snapshot", model_ref, state_ref)

    async def sim_observe(
        self, model_ref: str, state_ref: str, channels: list[str]
    ) -> dict[str, Any]:
        """Observe semantic bounded channels (joints, bodies, sites, sensors, contacts)."""
        if self.fixture_mode:
            return self._fixture_payload({"values": {}, "channels": channels})
        return await self._simulate("sim_observe", model_ref, state_ref, channels)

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
        """Run a bounded physics rollout; returns a SimulationReceipt (SIMULATED only).

        task_predicates: optional machine predicates (inside/near) evaluated on
        the final state — task_success is decided by them, never by agent text."""
        if self.fixture_mode:
            return self._fixture_payload(
                {
                    "trust_level": "SIMULATED",
                    "usable_for_real_execution": False,
                    "note": "fixture mode; no physics was executed.",
                }
            )
        return await self._simulate(
            "sim_rollout",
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
        """Run the physical-honesty audit (collision, mass, servo hold, penetration...)."""
        if self.fixture_mode:
            return self._fixture_payload(
                {"status": "UNSUPPORTED", "note": "fixture mode; no audit ran"}
            )
        return await self._simulate("sim_audit", model_ref, checks=checks, trace_ref=trace_ref)

    async def sim_compare(self, receipt_refs: list[str]) -> dict[str, Any]:
        """Compare experiment receipts: metric table, best branch, Pareto candidates."""
        if self.fixture_mode:
            return self._fixture_payload({"metric_table": [], "best_ref": ""})
        return await self._simulate("sim_compare", receipt_refs)

    async def sim_render(
        self,
        trace_ref: str,
        camera: str | None = None,
        width: int = 640,
        height: int = 480,
        max_frames: int = 16,
    ) -> dict[str, Any]:
        """Render a trace into a GIF evidence artifact (render is not proof of truth)."""
        if self.fixture_mode:
            return self._fixture_payload({"artifact_ref": "simrnd_fixture000000", "frames": 0})
        return await self._simulate(
            "sim_render",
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
        """Branch a base state across patched model variants and roll out each.

        High-level primitive: fork + explicit state transplant + per-branch
        SimulationReceipt in one structured call (no low-level state surgery)."""
        if self.fixture_mode:
            return self._fixture_payload({"receipts": [], "count": 0})
        return await self._simulate(
            "sim_branch_experiment",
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
        """Compile a WorldSpec into a world model (validation + capability proof)."""
        if self.fixture_mode:
            return self._fixture_payload({"model_ref": "simmdl_fixture000000"})
        return await self._simulate("sim_compile_world", worldspec, name=name)

    async def sim_interact(
        self,
        model_ref: str,
        state_ref: str,
        interaction: dict[str, Any],
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a typed interaction via the official executor registry.

        Grasp flows are physically honest: contact evidence + measured relpose
        + constraint_assisted_grasp marker, never qpos teleport or hidden weld."""
        if self.fixture_mode:
            return self._fixture_payload({"ok": False, "note": "fixture mode; no interaction"})
        return await self._simulate("sim_interact", model_ref, state_ref, interaction, payload)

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

        def read() -> dict[str, Any]:
            from rosclaw.practice.episode_recorder import EpisodeRecorder

            recorder = EpisodeRecorder(
                self.robot_id,
                event_bus=None,
                artifact_base_dir=str(get_rosclaw_home() / "artifacts"),
            )
            return PracticeClient(recorder).query(episode_id=episode_id, limit=limit)

        try:
            return await asyncio.to_thread(read)
        except Exception as exc:
            self._unavailable("practice_query", str(exc), code="PRACTICE_QUERY_FAILED")

    def _body_workspace(self) -> Path:
        """Return the ROSClaw workspace used by the body registry."""
        return get_rosclaw_home()

    async def list_bodies(self) -> dict[str, Any]:
        """List all registered bodies in the workspace."""
        try:
            workspace = self._body_workspace()
            manager = BodyRegistryManager(workspace)
            bodies, stats = manager.inventory()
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
            revision = manager.revision()
            entry = manager.get_body(body_id)
            if entry is None:
                self._unavailable(
                    "get_body",
                    f"Body '{body_id}' was not found.",
                    code="BODY_NOT_FOUND",
                )
            resolver = BodyResolver(workspace, body_id=body_id)
            effective = resolver.get_effective_body(recompile_if_stale=False)
            if manager.revision() != revision:
                self._unavailable(
                    "get_body", "Body registry changed during lookup.", code="BODY_READ_FAILED"
                )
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
            selected, _ = manager.set_current_body_id(body_id)
            return {
                "mode": "live",
                "current_body_id": selected,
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
        if self._tool_profile == "harness" and not self.fixture_mode:
            try:
                return await asyncio.to_thread(self._daemon_client.get_capability_inventory, status)
            except Exception as exc:  # noqa: BLE001 - preserve daemon unavailability
                self._raise_daemon_error("list_body_capabilities", exc)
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

        if self.fixture_mode:
            return self._fixture_payload({"running": False, "supervision_state": "UNKNOWN"})
        try:
            result = await asyncio.to_thread(self._daemon_client.get_runtime_status)
        except Exception as exc:  # noqa: BLE001
            if self._tool_profile == "harness":
                # Preserve the error code without publishing socket paths or peer details.
                code = exc.code if isinstance(exc, DaemonClientError) else "ROSCLAWD_UNAVAILABLE"
                self._unavailable(
                    "get_runtime_status",
                    "Daemon state unknown. Check rosclaw status locally.",
                    code=code,
                )
            self._raise_daemon_error("get_runtime_status", exc)
        if not isinstance(result, dict) or result.get("southbound_owner") != "rosclawd":
            self._unavailable("get_runtime_status", "Missing daemon provenance.")
        if self._tool_profile == "harness":
            from rosclaw.daemon.client import project_daemon_status

            return project_daemon_status(result)
        return {
            **{k: v for k, v in result.items() if k != "recovery_review_id"},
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
        body_snapshot_hash: str = "",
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

        validate_response_wait(wait_timeout_sec)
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
        if mode.value == "SHADOW":
            action, _ = await self._bind_action_body(action, body_id)
        creation_id = uuid.uuid4().hex if isinstance(self._daemon_client, DaemonClient) else None
        cleanup_due = False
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
            session = await self._create_for_request(
                action, creation_id, lambda: self._daemon_client.create_session(**session_options)
            )
            cleanup_due = (
                session.get("session_created_by_request") is True
                if creation_id is not None
                else action.session_id == action.action_id
            )
            if (
                creation_id is not None
                and mode.value in {"SHADOW", "SIMULATION"}
                and self._supervise_actions
            ):
                session_owner = _ActionSession(action.session_id, creation_id if cleanup_due else None)
                if session_owner.creation_id is not None:
                    self._submitting[session_owner.creation_id] = session_owner
                admission = asyncio.create_task(self._admit_supervised_action(action, session_owner))
                self._pending_admissions.add(admission)
                admission.add_done_callback(self._finish_admission)
                cleanup_due = False
                ticket = await asyncio.shield(admission)
                try:
                    result = await self._read_admitted_action(
                        action,
                        action_intent_hash(action),
                        # The original ACK may predate shutdown and its terminal receipt.
                        ticket=None if self._closing else ticket,
                        original_ref=ticket.get("action_ref"),
                        wait_timeout_sec=wait_timeout_sec,
                        owner=session_owner if ticket.get("action_created_by_request") else None,
                    )
                except Exception as exc:  # noqa: BLE001 - never repeat an admitted request
                    raise MCPError(
                        "OUTCOME_UNKNOWN",
                        "Action status unavailable. Query the original action_id. Do not resubmit.",
                        details={
                            "action_id": action.action_id,
                            **(
                                {"action_ref": ticket["action_ref"]}
                                if "action_ref" in ticket
                                else {}
                            ),
                            "dispatch_state": "UNKNOWN",
                        },
                    ) from exc
            else:
                result = await asyncio.to_thread(self._daemon_client.request_action, action)
                if wait_timeout_sec > 0:
                    result = await asyncio.to_thread(
                        self._daemon_client.wait_for_action,
                        action.action_id,
                        timeout_sec=wait_timeout_sec,
                        expected_action_ref=result.get("action_ref"),
                    )
        except asyncio.CancelledError:
            if cleanup_due:
                await self._close_request_session(
                    action.session_id, "request_action_cancelled", creation_id
                )
            raise
        except MCPError:
            raise
        except Exception as exc:  # noqa: BLE001
            if cleanup_due and getattr(exc, "code", None) != "DAEMON_UPGRADE_REQUIRED":
                await self._close_request_session(
                    action.session_id, "request_action_failed", creation_id
                )
            self._raise_daemon_error("request_action", exc, action_id=action.action_id)
        if cleanup_due and result.get("state") in {"FINISHED", "CANCELLED"}:
            await self._close_request_session(action.session_id, "action_finished", creation_id)
        return self._action_result_metadata(result, mode.value)

    async def _create_for_request(
        self,
        action: Any,
        creation_id: str | None,
        create: Callable[[], dict[str, Any]],
        *,
        proposal: bool = False,
    ) -> dict[str, Any]:
        """Drain the create RPC and any required revocation before host shutdown."""
        if self._closing:
            raise DaemonRequestError("ACTION_TRANSPORT_CLOSED", "The action transport is closing")
        done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._pending_admissions.add(done)
        owner = _ActionSession(action.session_id, creation_id)
        if creation_id is not None:
            self._submitting[creation_id] = owner
        # A cancelled socket call may still commit. The private creation ID
        # revokes that attempt even when no acknowledgement reached this host.
        cleanup = creation_id is not None
        try:
            result = await asyncio.to_thread(create)
            if self._closing:
                cleanup = cleanup and result.get("session_created_by_request") is True
                raise DaemonRequestError(
                    "OPERATOR_DECISION_UNKNOWN" if proposal else "ACTION_TRANSPORT_CLOSED",
                    "The host closed during admission",
                )
            cleanup = False
            return result
        except DaemonClientError as exc:
            if exc.code == "DAEMON_UPGRADE_REQUIRED":
                cleanup = False
            raise
        finally:
            try:
                if cleanup:
                    await self._finish_session(owner, "admission_interrupted")
            finally:
                if creation_id is not None:
                    self._submitting.pop(creation_id, None)
                self._pending_admissions.discard(done)
                done.set_result(None)

    async def _admit_supervised_action(
        self, action: Any, owner: _ActionSession
    ) -> dict[str, Any]:
        # A matching Session may predate this transport. Supervise newly
        # admitted work but never close that Session or adopt another host's job.
        creation_id = owner.creation_id
        cleanup = creation_id is not None
        reason = "action_submission_failed"
        try:
            if self._closing:
                raise DaemonRequestError("ACTION_TRANSPORT_CLOSED", "The host is closing")
            ticket = await asyncio.to_thread(self._daemon_client.request_action, action)
            if not ticket.get("action_created_by_request", creation_id is not None):
                if "action_created_by_request" not in ticket:
                    self._daemon_client.stop_tracking_action_lease(
                        action.action_id, expected_action_ref=ticket.get("action_ref")
                    )
                cleanup = False
                return ticket
            # Foreground waiting must never renew a lease after its host exits.
            self._daemon_client.stop_tracking_action_lease(
                action.action_id, expected_action_ref=ticket.get("action_ref")
            )
            supervised = self._start_action_supervisor(action, creation_id, ticket=ticket)
            cleanup = cleanup and not supervised
            reason = "action_host_closed" if self._closing else "action_finished"
            return ticket
        finally:
            if creation_id is not None:
                self._submitting.pop(creation_id, None)
                if cleanup:
                    await self._finish_session(owner, reason)

    def _finish_admission(self, admission: asyncio.Task[dict[str, Any]]) -> None:
        self._pending_admissions.discard(admission)
        if not admission.cancelled():
            admission.exception()

    def _start_action_supervisor(
        self,
        action: Any,
        creation_id: str | None,
        *,
        ticket: dict[str, Any] | None = None,
        proposal_id: _PendingProposal | BoundReview | None = None,
    ) -> bool:
        client = self._daemon_client
        if not isinstance(client, DaemonClient) or not self._supervise_actions or self._closing:
            return False
        if proposal_id is None and (
            ticket is None
            or ticket.get("state") not in {"QUEUED", "RUNNING"}
            or not isinstance(ticket.get("action_lease"), dict)
            or ticket.get("action_id") != action.action_id
            or ticket.get("session_id") != action.session_id
        ):
            return False
        existing = self._action_supervisors.get(action.action_id)
        if existing is not None:
            return (
                existing.session_id == action.session_id
                and existing.creation_id == creation_id
                and not existing.task.done()
            )
        task = asyncio.create_task(self._supervise_action(action, creation_id, proposal_id, ticket))
        self._action_supervisors[action.action_id] = _ActionSupervision(
            action.session_id, creation_id, task
        )
        return True

    async def _supervise_action(
        self,
        action: Any,
        creation_id: str | None,
        proposal_id: _PendingProposal | BoundReview | None,
        ticket: dict[str, Any] | None = None,
    ) -> None:
        """Renew an admitted action while this host is alive and its deadline permits."""
        interval = action.renew_interval_ms / 1000.0
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, (action.deadline_at - datetime.now(UTC)).total_seconds())
        try:
            close_reason = "action_supervision_ended"
            ref = None
            try:
                if proposal_id is not None:
                    ticket = await self._wait_for_operator_admission(
                        proposal_id, action, deadline, interval
                    )
                    if not ticket:
                        if creation_id is not None and loop.time() < deadline:
                            await self._finish_session(
                                self._action_supervisors[action.action_id], "operator_proposal_finished"
                            )
                        return
                ref = ticket.get("action_ref") if ticket else None
                renew = self._daemon_client.renew_action_lease
                # Ordinary tool calls can saturate the loop's shared executor.
                # Only admitted leases use these workers, with one RPC in flight per action.
                def heartbeat() -> None:
                    if not self._closing and loop.time() < deadline:
                        renew(action.action_id, action.session_id, expected_action_ref=ref)

                while not self._closing and loop.time() < deadline:
                    if self._lease_workers is None:
                        self._lease_workers = ThreadPoolExecutor(
                            max_workers=4, thread_name_prefix="rosclaw-lease"
                        )
                    # Schedule from dispatch. A slow reply already spent part of this interval.
                    wake = min(deadline, loop.time() + interval)
                    await loop.run_in_executor(self._lease_workers, heartbeat)
                    await asyncio.sleep(max(0.0, wake - loop.time()))
            except DaemonRequestError as exc:
                if exc.code in {"ACTION_CANCEL_PENDING", "ACTION_NOT_ACTIVE", "LEDGER_UNAVAILABLE"}:
                    # An executor may still be finalizing. Closing the session
                    # before its receipt can incorrectly orphan the action.
                    if creation_id is None or not isinstance(ref, str):
                        return
                    try:
                        await self._observe_terminal(action.action_id, ref, deadline)
                    except DaemonClientError as error:
                        logger.warning("Terminal status unresolved for %s: %s", action.action_id, error)
                        return
                    close_reason = "action_finished"
                elif exc.code in {"ACTION_LEASE_EXPIRED", "ACTION_DEADLINE_EXPIRED"}:
                    # Let the watchdog retain the actual timeout reason in the receipt.
                    return
                else:
                    logger.warning("Action supervision ended for %s: %s", action.action_id, exc)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Action supervision ended for %s: %s", action.action_id, exc)
            else:
                # The daemon owns deadlines and their terminal receipts.
                return
            if creation_id is not None and loop.time() < deadline:
                await self._finish_session(
                    self._action_supervisors[action.action_id], close_reason
                )
        finally:
            if not self._closing:
                self._action_supervisors.pop(action.action_id, None)

    async def _observe_terminal(
        self, action_id: str, ref: str, deadline: float, *, during_shutdown: bool = False
    ) -> dict[str, Any]:
        """Read only the original action. Never renew or repeat cancellation."""
        loop = asyncio.get_running_loop()
        while (during_shutdown or not self._closing) and loop.time() < deadline:
            status = await asyncio.to_thread(
                read_response,
                lambda: self._daemon_client.get_action_status(action_id, expected_action_ref=ref),
            )
            if status["state"] in {"CANCELLED", "FINISHED"}:
                return status
            await asyncio.sleep(min(0.1, max(0.0, deadline - loop.time())))
        raise DaemonRequestError("ACTION_WAIT_TIMEOUT", "No terminal action receipt")

    async def _wait_for_operator_admission(
        self, proposal_id: _PendingProposal | BoundReview, action: Any, deadline: float, interval: float
    ) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        while loop.time() < deadline:
            if isinstance(proposal_id, BoundReview):
                active = await asyncio.to_thread(proposal_id.renewal_ticket, self._daemon_client, action)
                if active is not None:
                    return active
            else:
                result = await asyncio.to_thread(
                    self._daemon_client.get_operator_proposal,
                    proposal_id.request_id,
                    expected_daemon_instance_id=proposal_id.generation,
                )
                proposal = result["proposal"]
                if proposal["action_id"] != action.action_id:
                    return {}
                if proposal["state"] == "SUBMITTED":
                    ref = submitted_ref(proposal)
                    ticket = await asyncio.to_thread(
                        read_response,
                        lambda ref=ref: self._daemon_client.get_action_status(
                            action.action_id, expected_action_ref=ref
                        ),
                    )
                    check_action_ticket(ticket, action)
                    return ticket if ticket["state"] in {"QUEUED", "RUNNING"} else {}
                if proposal["state"] not in {"CREATED", "PRESENTED", "ACCEPTED", "PERMIT_ISSUED"}:
                    return {}
            await asyncio.sleep(max(0.0, min(interval, 0.25, deadline - loop.time())))
        return {}

    def _close_sandbox(self) -> None:
        if self._sandbox is not None:
            self._sandbox.stop()
            self._sandbox = None

    async def aclose(self) -> None:
        """End transport-owned action supervision when the host exits."""
        if self._shutdown is None:
            self._closing = True
            if self._lease_workers is not None:
                self._lease_workers.shutdown(wait=False, cancel_futures=True)
                self._lease_workers = None
            # Close on the owner thread, after any cancelled but still running step.
            if self._simulation_worker is not None:
                self._simulation_worker.submit(self._close_sandbox)
                self._simulation_worker.shutdown(wait=False)
            self._shutdown = asyncio.create_task(self._drain_actions())
        await asyncio.shield(self._shutdown)

    async def _drain_actions(self) -> None:
        # No supervisor can start after _closing is set. An unrelated slow
        # admission must not postpone disconnect handling for active actions.
        pending = tuple(self._action_supervisors.values())
        for entry in pending:
            entry.task.cancel()
        await asyncio.gather(
            *self._pending_admissions,
            *(entry.task for entry in pending),
            *(
                self._finish_session(entry, "action_host_closed")
                for entry in (*pending, *self._submitting.values())
                if entry.creation_id is not None
            ),
            return_exceptions=True,
        )
        self._action_supervisors.clear()
        self._session_closures.shutdown(wait=False)

    async def _finish_session(self, entry: _ActionSession, reason: str) -> str | None:
        # The terminal observer, confirmation reply and host exit can all see
        # the same session. Keep its RPC alive across cancellation.
        if entry.cleanup is None:
            assert entry.creation_id is not None
            entry.cleanup = asyncio.create_task(
                self._close_request_session(entry.session_id, reason, entry.creation_id)
            )
        return await asyncio.shield(entry.cleanup)

    async def _close_request_session(
        self, session_id: str, reason: str, creation_id: str | None
    ) -> str | None:
        from anyio import CancelScope

        def close() -> None:
            if creation_id is None:
                self._daemon_client.close_session(session_id, reason=reason)
            else:
                self._daemon_client.close_owned_session(
                    session_id, creation_id=creation_id, reason=reason
                )

        with CancelScope(shield=True):
            try:
                # A blocked ordinary tool or lease renewal must not starve disconnects.
                loop = asyncio.get_running_loop()
                await asyncio.shield(loop.run_in_executor(self._session_closures, close))
            except Exception as exc:  # noqa: BLE001
                if not isinstance(exc, DaemonRequestError) or exc.code not in {
                    "SESSION_NOT_FOUND",
                    "SESSION_CREATION_MISMATCH",
                }:
                    logger.warning("Could not close request Session (%s)", type(exc).__name__)
                return exc.code if isinstance(exc, DaemonClientError) else "SESSION_CLOSE_FAILED"
        return None

    async def _bind_action_body(
        self, action: Any, explicit_body: str | None, *, bound: bool = False
    ) -> tuple[Any, ActionInventory | None]:
        """Resolve only an omitted snapshot, before creating a session or asking for consent."""
        if self._tool_profile != "harness" and not bound:
            if not action.body_snapshot_hash.strip():
                raise MCPError(
                    "BODY_SNAPSHOT_REQUIRED",
                    "Specify the exact configured body_id or supply the verified body snapshot hash.",
                )
            return action, None
        try:
            inventory = (
                await asyncio.to_thread(self._daemon_client.get_capability_inventory)
                if bound
                else await self.list_body_capabilities()
            )
            binding = ActionInventory.select(
                inventory, explicit_body, action.body_snapshot_hash, require_configured=bound
            )
            return (binding.bind(action) if binding is not None else action), binding
        except PackContractError as exc:
            raise MCPError(exc.code, str(exc)) from exc
        except DaemonClientError as exc:
            self._raise_daemon_error("list_body_capabilities", exc)

    async def prepare_guarded_action(
        self, *, display: dict[str, Any], **kwargs: Any
    ) -> PreparedOperatorAction:
        """Build the human-facing card from the same bound action sent to the broker."""
        from rosclaw.operator.store import OperatorProposalError, OperatorProposalStore

        action, _ = self._build_action(
            execution_mode="REAL", session_id=kwargs.get("action_id"), **kwargs
        )
        bound = self.independent_review and isinstance(self._daemon_client, DaemonClient)
        if bound:
            if self._closing or not self._supervise_actions:
                raise MCPError("GUARDED_BOUNDARY_UNAVAILABLE", "Use a live supervised stdio client")
            action.risk_class = "high"
            if kwargs.get("deadline_at") is None:
                action.deadline_at = datetime.now(UTC) + timedelta(
                    seconds=REVIEW_SECONDS + action.verification_policy.timeout_sec
                )
        action, binding = await self._bind_action_body(action, kwargs.get("body_id"), bound=bound)
        generation = None
        if bound:
            if binding is None:
                raise MCPError("BODY_SNAPSHOT_REQUIRED", "Select a configured Body")
            generation = binding.daemon_instance_id
            try:
                await asyncio.to_thread(
                    check_guarded_action, self._daemon_client, action, generation, binding=binding
                )
            except (DaemonClientError, OSError, ValueError, TypeError, KeyError) as exc:
                self._raise_daemon_error("prepare_guarded_action", exc)
        card = {
            **display,
            "body": {
                "body_id": action.body_id,
                "body_snapshot_hash": action.body_snapshot_hash,
                "capability_id": action.capability_id,
                "execution_mode": action.execution_mode.value,
                "deadline_at": action.to_dict()["deadline_at"],
                "required_evidence": action.verification_policy.required_evidence.value,
                "orphan_policy": action.orphan_policy.value,
            },
            "parameters": action.arguments,
        }
        try:
            card = OperatorProposalStore.validate_display(card)
        except OperatorProposalError as exc:
            raise MCPError(exc.code, exc.message) from exc
        form = None if bound else await asyncio.to_thread(self._form_generation)
        return self._operator_card(action, card, generation=generation, form_generation=form)

    def _form_generation(self) -> str | None:
        """Pin the same-account form before the host asks for consent."""
        if self.independent_review or not isinstance(self._daemon_client, DaemonClient):
            return None
        try:
            generation = self._daemon_client.get_runtime_status().get("daemon_instance_id")
        except DaemonClientError as exc:
            self._raise_daemon_error("prepare_guarded_action", exc)
        if not valid_daemon_instance_id(generation):
            raise MCPError("DAEMON_UPGRADE_REQUIRED", "Cannot identify the approval daemon")
        return generation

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
        verification_evidence: list[SignedVerificationEvidence] | None = None,
    ) -> PreparedOperatorAction:
        """Prepare one exact REAL proposal without issuing a permit or dispatching it."""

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
            verification_evidence=verification_evidence,
        )
        return self._operator_card(action, display, form_generation=self._form_generation())

    @staticmethod
    def _operator_card(
        action: Any, display: dict[str, Any] | None, *, generation: str | None = None,
        form_generation: str | None = None,
    ) -> PreparedOperatorAction:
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
            "display": copy.deepcopy(display or {}),
            "interaction": {
                "kind": "mcp_elicitation",
                "approve_label": "Confirm",
                "decline_label": "Cancel",
            },
        }
        return PreparedOperatorAction(
            action=action, approval_request=approval_request, generation=generation,
            form_generation=form_generation,
        )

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

        validate_response_wait(wait_timeout_sec)
        if prepared.generation is not None or self.independent_review:
            raise MCPError(
                "BOUND_REVIEW_REQUIRED", "The operator must review this action independently"
            )
        invalid = MCPError(
            "OPERATOR_CONFIRMATION_INVALID",
            "The operator confirmation was not accepted or did not match the exact action.",
        )
        action, card = prepared.snapshot(invalid)
        deadline = action.deadline_at
        expected_hash = card["action_intent_hash"]
        if (
            deadline is None
            or confirmation.get("accepted") is not True
            or confirmation.get("deadline_at", card["deadline_at"]) != card["deadline_at"]
            or confirmation.get("action_id", action.action_id) != action.action_id
            or confirmation.get("action_intent_hash") != expected_hash
        ):
            raise invalid
        if not principal_id.strip():
            raise MCPError(
                "OPERATOR_PRINCIPAL_REQUIRED",
                "A trusted operator principal is required for REAL confirmation.",
            )
        daemon_client = self._daemon_client
        creation_id = uuid.uuid4().hex if isinstance(daemon_client, DaemonClient) else None
        if (
            creation_id is not None
            and not self._supervise_actions
            and wait_timeout_sec < max(0.0, (deadline - datetime.now(UTC)).total_seconds())
        ):
            raise MCPError(
                "REAL_TRANSPORT_REQUIRES_WAIT",
                "Use stdio for a live REAL ticket, or wait through the action deadline.",
            )
        reason = str(confirmation.get("reason") or "Accepted through MCP elicitation")
        proposal_id = ""
        generation = None
        admitted = False
        original_ref = None
        owns_session = creation_id is None
        supervisor = None
        session_closed = False
        session_cleanup_error: str | None = None
        try:
            before = await asyncio.to_thread(daemon_client.get_runtime_status)
        except DaemonClientError as exc:
            self._raise_daemon_error("confirm_operator_action", exc)
        mismatch = MCPError(
            "PROPOSAL_DAEMON_GENERATION_MISMATCH",
            "The operator form no longer matches rosclawd. Discard this confirmation.",
            details={"retryable": False},
        )
        if creation_id is not None and (
            prepared.form_generation is None
            or before.get("daemon_instance_id") != prepared.form_generation
        ):
            raise mismatch
        try:
            pending = await self._create_operator_proposal(
                action,
                display=card["display"],
                ttl_sec=min(60.0, max(1.0, float(permit_ttl_sec))),
                creation_id=creation_id,
            )
            owns_session = owns_session or pending.get("session_created_by_request") is True
            proposal = pending.get("proposal")
            if not isinstance(proposal, dict) or not proposal.get("request_id"):
                raise RuntimeError("rosclawd returned no operator proposal")
            # A swap during creation must never lead to signing or withdrawing
            # a different proposal. Only our private session creation ID is usable.
            if creation_id is not None and proposal.get("daemon_instance_id") != prepared.form_generation:
                raise mismatch
            proposal_id = str(proposal["request_id"])
            generation = proposal.get("daemon_instance_id")
            if generation is None or not valid_daemon_instance_id(generation):
                raise RuntimeError("rosclawd returned no approval generation")
            already_submitted = proposal.get("state") in {"SUBMITTED", "TERMINAL"}
            supervised = owns_session and self._start_action_supervisor(
                action, creation_id, proposal_id=_PendingProposal(proposal_id, generation)
            )
            if supervised:
                supervisor = self._action_supervisors[action.action_id]

            from rosclaw.operator.protocol import form_review_digest

            decision_params = {
                "review_digest": form_review_digest(action, card["display"]),
                "expected_daemon_instance_id": generation,
                "request_id": proposal_id,
                "action_intent_hash": expected_hash,
                "approve": True,
                "reason": reason,
                "requested_principal": principal_id,
            }
            try:
                decision = (
                    None
                    if already_submitted
                    else await self._send_operator_confirmation(decision_params)
                )
            except DaemonClientError as exc:
                # Direct broker adapters may surface the transport failure
                # instead of operatord's OPERATOR_DECISION_UNKNOWN envelope.
                if not submission_outcome_unknown(exc) and exc.code != "OPERATOR_DECISION_UNKNOWN":
                    raise
                decision = None
            except (OSError, json.JSONDecodeError):
                decision = None
            if decision is None or (
                isinstance(decision, dict)
                and decision.get("error_code") == "OPERATOR_DECISION_UNKNOWN"
            ):
                recovered_ref = await self._verify_committed_operator_acceptance(
                    proposal_id, action, expected_hash, generation, principal_id.strip()
                )
                decision = {
                    "ok": True, "approved": True,
                    "action": {"action_id": action.action_id, "action_ref": recovered_ref},
                }
            if not isinstance(decision, dict) or decision.get("ok") is not True:
                detail = decision.get("error") if isinstance(decision, dict) else decision
                raise RuntimeError(f"rosclaw-operatord rejected MCP confirmation: {detail}")
            if decision.get("approved") is not True:
                raise RuntimeError("rosclaw-operatord did not approve the exact MCP action")
            admitted = True
            admitted_action = decision.get("action")
            if isinstance(daemon_client, DaemonClient):
                if not isinstance(admitted_action, dict) or admitted_action.get("action_id") != action.action_id:
                    raise ValueError("Missing confirmed ticket")
                original_ref = submitted_ref(admitted_action)
            result = await self._read_admitted_action(
                action,
                expected_hash,
                original_ref=original_ref,
                adopt_lease=not (supervised or already_submitted),
                wait_timeout_sec=0.0 if already_submitted else wait_timeout_sec,
                owner=supervisor if not already_submitted else None,
            )
        except asyncio.CancelledError:
            if creation_id is not None and owns_session and supervisor is None:
                await self._close_request_session(
                    action.session_id, "confirmation_wait_cancelled", creation_id
                )
            raise
        except Exception as exc:  # noqa: BLE001
            # A missed reply is not evidence of rejection. Only the supervisor and
            # the daemon's existing disconnect policy may retire an admitted session.
            if admitted:
                raise MCPError(
                    "OUTCOME_UNKNOWN",
                    "Approved action status unavailable. Query the original action and proposal.",
                    details={
                        "action_id": action.action_id,
                        "request_id": proposal_id,
                        "daemon_instance_id": generation,
                        **({"action_ref": original_ref} if original_ref is not None else {}),
                        "dispatch_state": "UNKNOWN",
                    },
                ) from exc
            if isinstance(exc, MCPError) and exc.code == "OPERATOR_DECISION_UNKNOWN":
                raise
            if proposal_id and owns_session and generation:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(
                        self._daemon_client.cancel_operator_proposal, proposal_id,
                        expected_daemon_instance_id=generation,
                    )
            if (
                creation_id is not None
                and owns_session
                and supervisor is None
                and getattr(exc, "code", None) != "DAEMON_UPGRADE_REQUIRED"
            ):
                await self._close_request_session(
                    action.session_id, "confirmation_failed", creation_id
                )
            if isinstance(exc, MCPError):
                raise
            self._raise_daemon_error(
                "confirm_operator_action", exc, action_id=action.action_id,
                generation=prepared.form_generation,
            )

        armed_by_confirmation = False
        with contextlib.suppress(Exception):
            after = await asyncio.to_thread(daemon_client.get_runtime_status)
            armed_by_confirmation = (
                str(before.get("supervision_state")) != "ARMED"
                and str(after.get("supervision_state")) == "ARMED"
            )
        if owns_session and result.get("state") in {"FINISHED", "CANCELLED"}:
            if supervisor is not None:
                session_cleanup_error = await self._finish_session(
                    supervisor, "confirmed_action_finished"
                )
            else:
                session_cleanup_error = await self._close_request_session(
                    action.session_id, "confirmed_action_finished", creation_id
                )
            session_closed = session_cleanup_error is None
        return {
            **self._action_result_metadata(result, "REAL"),
            "request_id": proposal_id,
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

    async def _read_admitted_action(
        self,
        action: Any,
        expected_hash: str,
        *,
        wait_timeout_sec: float,
        ticket: dict[str, Any] | None = None,
        adopt_lease: bool = False,
        original_ref: str | None = None,
        owner: _ActionSession | None = None,
    ) -> dict[str, Any]:
        """Read the admitted ticket. Retry a lost read once, never the decision."""
        client = self._daemon_client
        strict = isinstance(client, DaemonClient)

        def read_ticket() -> dict[str, Any]:
            if not strict:
                reader = client.track_action_lease if adopt_lease else client.get_action_status
                return reader(action.action_id)
            if adopt_lease:
                return client.track_action_lease(
                    action.action_id, expected=action, expected_action_ref=original_ref
                )
            return client.get_action_status(action.action_id, expected_action_ref=original_ref)

        def checked(ticket: dict[str, Any]) -> dict[str, Any]:
            if strict:
                try:
                    check_action_ticket(ticket, action)
                except DaemonRequestError as exc:
                    raise ValueError("Confirmed ticket contradicts the submitted action") from exc
            elif (
                ticket.get("action_id") != action.action_id
                or ticket.get("session_id", action.session_id) != action.session_id
                or ticket.get("execution_mode", action.execution_mode.value) != action.execution_mode.value
            ):
                raise ValueError("Confirmed ticket does not match the original action")
            if (
                original_ref is not None and ticket.get("action_ref") != original_ref
                or ticket.get("action_intent_hash", expected_hash) != expected_hash
            ):
                raise ValueError("Confirmed ticket does not match the original action")
            return ticket

        try:
            if ticket is None:
                ticket = await asyncio.to_thread(read_ticket)
            if not isinstance(ticket, dict):
                raise ValueError("Missing admission ticket")
            checked(ticket)
            original_ref = ticket.get("action_ref")
            if (
                self._closing
                and owner is not None
                and owner.cleanup is not None
                and original_ref is not None
                and ticket.get("state") in {"QUEUED", "RUNNING"}
            ):
                # Session closure requests a stop. Only the worker can commit the
                # receipt. Reconcile by reference without acquiring a lease, even
                # when the pre-shutdown ACK asked for an immediate response.
                deadline = asyncio.get_running_loop().time() + _SHUTDOWN_RECEIPT_GRACE_SEC
                try:
                    async with asyncio.timeout_at(deadline):
                        if await asyncio.shield(owner.cleanup) is not None:
                            return ticket
                        terminal = await self._observe_terminal(
                            action.action_id, original_ref, deadline, during_shutdown=True
                        )
                        return checked(terminal)
                except (OSError, DaemonUnavailableError):
                    # Includes timeout. No extra RPC outside the grace period.
                    return ticket
                except DaemonClientError as exc:
                    if exc.code == "ACTION_WAIT_TIMEOUT":
                        return ticket
                    raise ValueError("Cannot verify the original shutdown ticket") from exc
            if wait_timeout_sec <= 0:
                return ticket
            adopt_lease = False
            return checked(
                await asyncio.to_thread(
                    client.wait_for_action, action.action_id, timeout_sec=wait_timeout_sec,
                    expected_action_ref=original_ref,
                )
            )
        except DaemonClientError as exc:
            if (
                exc.code != "ACTION_WAIT_TIMEOUT"
                and not isinstance(exc, DaemonUnavailableError)
                and not submission_outcome_unknown(exc)
            ):
                raise
        except OSError:
            pass
        return checked(await asyncio.to_thread(read_ticket))

    async def _create_operator_proposal(
        self,
        action: Any,
        *,
        display: dict[str, Any],
        ttl_sec: float,
        creation_id: str | None,
        generation: str | None = None,
    ) -> dict[str, Any]:
        def create() -> dict[str, Any]:
            propose = self._daemon_client.create_operator_proposal
            if creation_id is None and generation is None:
                # Legacy transports do not accept ownership or generation kwargs.
                return propose(action, display=display, ttl_sec=ttl_sec)
            return propose(
                action,
                display=display,
                ttl_sec=ttl_sec,
                session_creation_id=creation_id,
                expected_daemon_instance_id=generation,
            )

        return await self._create_for_request(action, creation_id, create, proposal=True)

    async def _send_operator_confirmation(self, params: dict[str, Any]) -> dict[str, Any]:
        if self._operator_confirm is not None:
            return await self._operator_confirm(params)
        from rosclaw.operator.transport import operator_call
        from rosclaw.operatord.server import default_operatord_socket

        return await operator_call(
            default_operatord_socket(get_rosclaw_home()), "approvals.confirm_mcp_form_bound", params
        )

    async def _verify_committed_operator_acceptance(
        self,
        proposal_id: str,
        action: Any,
        intent_hash: str,
        generation: str | None,
        principal: str,
    ) -> str:
        from rosclaw.operator.protocol import checked_acceptance

        client = self._daemon_client
        try:
            response = await asyncio.to_thread(client.get_operator_proposal, proposal_id)
            identity = await asyncio.to_thread(client.daemon_identity)
            if action.execution_mode.value == "REAL":
                checked_acceptance(
                    response["proposal"],
                    identity,
                    action,
                    request_id=proposal_id,
                    intent_hash=intent_hash,
                    generation=generation,
                    principal=principal,
                )
                return submitted_ref(response["proposal"])
        except (
            DaemonClientError,
            OSError,
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
            RecursionError,
        ):
            pass
        raise MCPError(
            "OPERATOR_DECISION_UNKNOWN",
            "The broker response was lost. Query the original proposal and action IDs.",
            details={
                "request_id": proposal_id, "action_id": action.action_id,
                "daemon_instance_id": generation,
            },
        )

    async def defer_operator_action(
        self,
        prepared: PreparedOperatorAction,
        *,
        display: dict[str, Any] | None = None,
        ttl_sec: float = 60.0,
    ) -> dict[str, Any]:
        """Create a pending exact action for a separate trusted Operator Broker."""

        mismatch = MCPError(
            "OPERATOR_PROPOSAL_INTENT_MISMATCH",
            "Prepared action no longer matches its displayed operator proposal.",
        )
        action, card = prepared.snapshot(mismatch)
        proposal_display = card["display"]
        if display is not None:
            # Coordinators may expand a legacy card to its public v2 rendering.
            # No other replacement is part of the original review.
            try:
                supplied = fact_json(display)
                if supplied != fact_json(proposal_display):
                    proposal_display = ActionDisplay.from_approval(card).model_dump(mode="json")
                    if supplied != fact_json(proposal_display):
                        raise mismatch
            except (TypeError, ValueError, ArithmeticError, RuntimeError):
                raise mismatch from None
        if prepared.generation is not None or self.independent_review:
            if (
                not prepared.generation
                or not self.independent_review
                or not isinstance(self._daemon_client, DaemonClient)
                or not self._supervise_actions
                or self._closing
            ):
                raise MCPError(
                    "BOUND_REVIEW_REQUIRED", "Refresh the Body and request an independent review"
                )
            admission = asyncio.create_task(
                self._defer_bound(
                    action,
                    prepared.generation,
                    proposal_display,
                    ttl_sec,
                )
            )
            self._pending_admissions.add(admission)
            admission.add_done_callback(self._finish_admission)
            return await admission
        creation_id = uuid.uuid4().hex if isinstance(self._daemon_client, DaemonClient) else None
        try:
            result = await self._create_operator_proposal(
                action,
                display=proposal_display,
                ttl_sec=ttl_sec,
                creation_id=creation_id,
            )
        except Exception as exc:  # noqa: BLE001
            self._raise_daemon_error("defer_operator_action", exc, action_id=action.action_id)
        proposal = result.get("proposal")
        if result.get("session_created_by_request") is True and isinstance(proposal, dict):
            self._start_action_supervisor(
                action, creation_id,
                proposal_id=_PendingProposal(proposal["request_id"], proposal["daemon_instance_id"]),
            )
        return {**self._approval_result(result), "permit_injected": False}

    async def _defer_bound(
        self, action: Any, generation: str, display: dict[str, Any], ttl_sec: float
    ) -> dict[str, Any]:
        """Keep a delayed proposal RPC inside the lifetime of the host."""
        creation_id = uuid.uuid4().hex
        cleanup = False
        try:
            await asyncio.to_thread(check_guarded_action, self._daemon_client, action, generation)
            if self._closing:
                raise MCPError("GUARDED_BOUNDARY_UNAVAILABLE", "The host is closing")
            result = await self._create_operator_proposal(
                action, display=display, ttl_sec=ttl_sec, creation_id=creation_id, generation=generation
            )
            cleanup = result["session_created_by_request"]
            if cleanup:
                review = BoundReview(generation, display, result["proposal"]["created_at"], ttl_sec)
                if not self._start_action_supervisor(action, creation_id, proposal_id=review):
                    raise DaemonRequestError(
                        "OPERATOR_DECISION_UNKNOWN", "The host closed while creating the proposal"
                    )
                cleanup = False
            return {**self._approval_result(result), "permit_injected": False}
        except (DaemonClientError, OSError, ValueError, TypeError, KeyError) as exc:
            self._raise_daemon_error(
                "defer_operator_action", exc, action_id=action.action_id, generation=generation
            )
        finally:
            if cleanup:
                await self._close_request_session(
                    action.session_id, "proposal_interrupted", creation_id
                )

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
        verification_evidence: list[SignedVerificationEvidence] | None = None,
    ) -> tuple[Any, Any]:
        """Build the immutable action shared by normal and interactive submission paths."""

        from rosclaw.kernel import (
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
        if action_id is not None and (
            not isinstance(action_id, str)
            or not action_id.strip()
            or len(action_id) > 256
            or not action_id.isprintable()
        ):
            raise MCPError("INVALID_ARGUMENT", "Supply a printable action_id or omit it")
        if not isinstance(body_snapshot_hash, str):
            raise MCPError("INVALID_ARGUMENT", "body_snapshot_hash must be a string")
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

        try:
            policy = VerificationPolicy(
                required_evidence=evidence, timeout_sec=timeout_sec, fail_closed=True
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise MCPError(
                "INVALID_ARGUMENT",
                "timeout_sec must be finite, greater than 0 and at most 3600. "
                "For an immediate ticket set only wait_timeout_sec to 0.",
            ) from exc

        resolved_action_id = action_id or f"action_{uuid.uuid4().hex}"
        action_kwargs: dict[str, Any] = {
            "actor_id": os.environ.get("ROSCLAW_AGENT_ACTOR", "rosclaw-mcp"),
            "agent_framework": os.environ.get("ROSCLAW_AGENT_CLIENT", "mcp"),
            "session_id": session_id or resolved_action_id,
            "action_id": resolved_action_id,
            "body_id": body_id or self.robot_id,
            "body_snapshot_hash": body_snapshot_hash,
            "capability_id": capability_id,
            "arguments": copy.deepcopy(arguments),
            "execution_mode": mode,
            "authorization": AuthorizationContext(
                principal_id=principal_id,
                approved=False,
                approval_id=approval_id,
                scopes=[],
            ),
            "verification_policy": policy,
            "verification_evidence": [] if verification_evidence is None else verification_evidence,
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

    async def get_action_status(
        self,
        action_id: str | None = None,
        *,
        active_for_body: str | None = None,
        expected_action_ref: str | None = None,
    ) -> dict[str, Any]:
        """Read an owned action or discover active IDs after a context handoff."""
        if (action_id is None) == (active_for_body is None):
            raise MCPError("INVALID_ARGUMENT", "Supply exactly one of action_id or active_for_body.")
        if action_id is None:
            if expected_action_ref is not None:
                raise MCPError("INVALID_ARGUMENT", "expected_action_ref requires an action_id.")
            if not active_for_body or not active_for_body.strip():
                raise MCPError("INVALID_ARGUMENT", "An exact body ID is required.")
            try:
                active = await asyncio.to_thread(
                    self._daemon_client.list_active_actions, active_for_body
                )
            except Exception as exc:  # noqa: BLE001
                self._raise_daemon_error("get_action_status", exc)
            return {
                **self._visible_action(active),
                "execution_mode": "NONE",
                "usable_for_real_execution": False,
            }
        try:
            reader = self._daemon_client.get_action_status
            if expected_action_ref is None:
                result = await asyncio.to_thread(reader, action_id)
            else:
                result = await asyncio.to_thread(reader, action_id, expected_action_ref=expected_action_ref)
        except Exception as exc:  # noqa: BLE001
            self._raise_daemon_error("get_action_status", exc, action_id=action_id)
        return self._action_result_metadata(result, "UNKNOWN")

    async def _recheck_rgbd(self, reference: str, receipt: dict[str, Any]) -> dict[str, Any]:
        """Bind a separate artifact check to the full private receipt across two socket reads."""
        from rosclaw.daemon.client import recheck_rgbd

        try:
            result = await asyncio.to_thread(recheck_rgbd, self._daemon_client, reference, receipt)
        except Exception as exc:
            self._unavailable(
                "get_execution_receipt",
                "Cannot verify the original RGB-D files. A file check never authorizes a new capture.",
                code=exc.code if isinstance(exc, DaemonClientError) else "ROSCLAWD_UNAVAILABLE",
            )
        return self._visible_action(result)

    async def read_execution_receipt(
        self,
        reference: str,
        *,
        expected_fact_sha256: str | None = None,
        verify_rgbd: bool = False,
        expected_action_ref: str | None = None,
    ) -> dict[str, Any]:
        """Read an owned action receipt or a historical local demo receipt."""
        if not isinstance(verify_rgbd, bool) or (verify_rgbd and self._tool_profile != "harness"):
            raise MCPError("INVALID_ARGUMENT", "RGB-D verification requires a harness receipt")
        if self._tool_profile == "harness":
            try:
                options = {"expected_fact_sha256": expected_fact_sha256}
                if expected_action_ref is not None:
                    options["expected_action_ref"] = expected_action_ref
                result = await asyncio.to_thread(
                    lambda: self._daemon_client.get_execution_receipt(reference, **options)
                )
            except Exception as exc:  # noqa: BLE001 - preserve daemon error codes
                if (
                    expected_fact_sha256 is not None
                    and isinstance(exc, DaemonClientError)
                    and exc.code in {
                        "ACTION_NOT_FOUND",
                        "RECEIPT_FACT_MISMATCH",
                        "RECEIPT_FACT_UNAVAILABLE",
                        "RECEIPT_ID_MISMATCH",
                    }
                ):
                    raise MCPError(
                        exc.code,
                        "Original receipt unavailable for this historical fact. Stop here. "
                        "Do not retry, omit the digest, or call get_action_status. Cite only "
                        "the indexed fields from query_memory and report the missing original.",
                        details={
                            "operation": "get_execution_receipt",
                            "retryable": False,
                            "execution_mode": "UNKNOWN",
                            "trust_level": "UNAVAILABLE",
                            "usable_for_real_execution": False,
                        },
                    ) from None
                if expected_action_ref is not None:
                    self._raise_daemon_error("get_execution_receipt", exc, action_id=reference)
                self._unavailable(
                    "get_execution_receipt",
                    "Cannot read the bound receipt. Check the local daemon and action owner.",
                    code=exc.code if isinstance(exc, DaemonClientError) else "ROSCLAWD_UNAVAILABLE",
                )
            output = {
                "receipt": self._visible_action(result["receipt"]),
                "receipt_owner": "rosclawd",
                **({"action_ref": result["action_ref"]} if "action_ref" in result else {}),
                "receipt_fact_sha256": result.get("receipt_fact_sha256"),
                "receipt_path": None,
            }
            if verify_rgbd:
                output["rgbd_verification"] = await self._recheck_rgbd(reference, result["receipt"])
            return output

        if expected_action_ref is not None:
            raise MCPError("ACTION_REF_UNAVAILABLE", "Local demo runs have no daemon action reference.")
        if expected_fact_sha256 is not None:
            raise MCPError("RECEIPT_FACT_UNAVAILABLE", "Local demo runs have no daemon projection.")
        from rosclaw.product.runs import ProductRunStore, RunNotFoundError, RunStoreError

        try:
            receipt, receipt_path = ProductRunStore().load(reference)
        except RunNotFoundError as exc:
            raise MCPError("RUN_NOT_FOUND", str(exc)) from exc
        except RunStoreError as exc:
            raise MCPError("RUN_INTEGRITY_ERROR", str(exc)) from exc
        return {"receipt": receipt, "receipt_path": str(receipt_path)}

    @staticmethod
    def _approval_result(result: dict[str, Any]) -> dict[str, Any]:
        """Return proposal facts only. A decision does not verify execution."""
        proposal = result.get("proposal")
        mode = proposal.get("execution_mode") if isinstance(proposal, dict) else None
        return {
            **public_action_result(result),
            "execution_mode": mode if mode in ("SHADOW", "REAL") else "UNKNOWN",
            "trust_level": "UNVERIFIED",
            "usable_for_real_execution": False,
            "permit_exposed": False,
        }

    async def get_approval_status(
        self, request_id: str, *, expected_daemon_instance_id: str | None = None
    ) -> dict[str, Any]:
        """Read one owned Operator Broker proposal without decision secrets."""

        try:
            result = await asyncio.to_thread(
                self._daemon_client.get_operator_proposal,
                request_id,
                expected_daemon_instance_id=expected_daemon_instance_id,
            )
        except Exception as exc:  # noqa: BLE001
            self._raise_daemon_error("get_approval_status", exc)
        return self._approval_result(result)

    async def cancel_approval(
        self, request_id: str, *, expected_daemon_instance_id: str
    ) -> dict[str, Any]:
        """Cancel one owned pending proposal before an Operator decides it."""

        try:
            result = await asyncio.to_thread(
                self._daemon_client.cancel_operator_proposal,
                request_id,
                expected_daemon_instance_id=expected_daemon_instance_id,
            )
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, DaemonClientError) and (
                exc.code == "OPERATOR_DECISION_UNKNOWN" or submission_outcome_unknown(exc)
            ):
                raise MCPError(
                    "OPERATOR_DECISION_UNKNOWN",
                    "Withdrawal unconfirmed. Check the original proposal and generation. Do not retry.",
                    details={
                        "request_id": request_id,
                        "daemon_instance_id": expected_daemon_instance_id,
                        "dispatch_state": "UNKNOWN",
                        "retryable": False,
                    },
                ) from None
            self._raise_daemon_error("cancel_approval", exc)
        return self._approval_result(result)

    async def cancel_action(self, action_id: str, *, expected_action_ref: str) -> dict[str, Any]:
        """Request cancellation without inferring physical stop from its acknowledgement."""

        try:
            result = await asyncio.to_thread(
                self._daemon_client.cancel_action,
                action_id,
                expected_action_ref=expected_action_ref,
            )
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, DaemonClientError) and (
                exc.code == "OUTCOME_UNKNOWN" or submission_outcome_unknown(exc)
            ):
                raise MCPError(
                    "OUTCOME_UNKNOWN",
                    "Cancellation unconfirmed. Check the original ID and reference. Do not retry.",
                    details={
                        "action_id": action_id,
                        "action_ref": expected_action_ref,
                        "dispatch_state": "UNKNOWN",
                        "retryable": False,
                    },
                ) from None
            self._raise_daemon_error("cancel_action", exc, action_id=action_id)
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
            receipt = await run_stop(
                SafetyClient(self._daemon_client).emergency_stop,
                reason,
            )
            return self._visible_action(
                check_stop(receipt, reason=reason, source="mcp.emergency_stop", robot_id=self.robot_id)
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("emergency_stop through rosclawd failed: %s", exc)
            failure = stop_failure(exc)
            if failure["error_code"] == "OUTCOME_UNKNOWN":
                raise MCPError(
                    "OUTCOME_UNKNOWN",
                    "Stop reply lost. Activate the certified physical E-stop immediately.",
                    details=failure,
                ) from exc
            self._raise_daemon_error(
                "emergency_stop",
                exc,
                suffix=" Activate the certified physical E-stop immediately.",
            )

    def _visible_action(self, result: dict[str, Any]) -> dict[str, Any]:
        if self._tool_profile == "harness":
            return dict(public_action_result(result))
        return result

    def _action_result_metadata(
        self,
        result: dict[str, Any],
        fallback_mode: str,
    ) -> dict[str, Any]:
        result = self._visible_action(result)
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
        action_id: str | None = None,
        generation: str | None = None,
    ) -> NoReturn:
        code = str(getattr(exc, "code", "ROSCLAWD_UNAVAILABLE"))
        if operation in {"get_approval_status", "cancel_approval"} and code in {
            "PROPOSAL_GENERATION_REQUIRED",
            "PROPOSAL_DAEMON_GENERATION_MISMATCH",
        }:
            raise MCPError(
                code, "Cannot match the original proposal. Never replace the saved daemon_instance_id.",
                details={"operation": operation, "retryable": False},
            ) from None
        if operation in {"get_action_status", "get_execution_receipt", "cancel_action"} and code in {
            "ACTION_REF_REQUIRED",
            "INVALID_ACTION_REF",
            "ACTION_REF_MISMATCH",
            "ACTION_REF_UNAVAILABLE",
        }:
            raise MCPError(
                code,
                "Cannot match the original submission. Do not drop the reference or resubmit.",
                details={
                    "operation": operation,
                    "retryable": False,
                    "execution_mode": "UNKNOWN",
                    "trust_level": "UNAVAILABLE",
                    "usable_for_real_execution": False,
                },
            ) from None
        if (
            operation == "get_action_status"
            and isinstance(exc, DaemonUnavailableError)
            and isinstance(exc.__cause__, TimeoutError)
        ):
            # A status read has no dispatch side effect. Preserve a typed timeout
            # without returning the socket path or an untrusted error body.
            raise MCPError(
                "DAEMON_UNAVAILABLE",
                "rosclawd is unavailable: status read timed out. Query the original ID.",
                details={
                    "operation": operation,
                    "action_id": action_id,
                    "transport_timeout": True,
                    "execution_mode": "UNKNOWN",
                    "trust_level": "UNAVAILABLE",
                    "usable_for_real_execution": False,
                },
            ) from exc
        if (
            action_id
            and code == "OPERATOR_DECISION_UNKNOWN"
            and operation in {"confirm_operator_action", "defer_operator_action"}
        ):
            from rosclaw.operator.store import proposal_id

            raise MCPError(
                code,
                "Operator admission unknown. Read the original proposal and action IDs.",
                details={
                    "action_id": action_id,
                    "request_id": proposal_id(action_id),
                    **({"daemon_instance_id": generation} if valid_daemon_instance_id(generation) else {}),
                    "dispatch_state": "UNKNOWN",
                },
            ) from exc
        if self._tool_profile == "harness":
            if not re.fullmatch(r"[A-Z][A-Z0-9_]{1,79}", code):
                code = "ROSCLAWD_UNAVAILABLE"
            if operation == "request_action" and action_id and (
                code == "OUTCOME_UNKNOWN"
                or isinstance(exc, DaemonClientError) and submission_outcome_unknown(exc)
            ):
                raise MCPError(
                    "OUTCOME_UNKNOWN",
                    f"{operation} response lost. Read the original action_id. Do not resubmit.",
                    details={"action_id": action_id, "dispatch_state": "UNKNOWN"},
                ) from exc
            message = f"{operation} through rosclawd failed. Check the daemon locally."
            if code == "DAEMON_UPGRADE_REQUIRED":
                method = {
                    "get_robot_state": "observation.robot_state",
                    "list_body_capabilities": "capability.inventory",
                    "get_action_status": "action.active",
                    "cancel_action": "action.cancel_bound",
                    "cancel_approval": "operator.proposal.cancel_bound",
                }.get(operation, operation)
                message = f"Upgrade rosclawd to the same release as the client to use {method}."
            elif (
                operation == "get_robot_state"
                and code == "STATE_PROVENANCE_UNAVAILABLE"
                and isinstance(exc, DaemonRequestError)
                and exc.message == "Invalid observation age"
            ):
                message = (
                    "Check the Sense adapter. is_stale must be boolean and age_ms must be "
                    "a nonnegative integer in milliseconds. Do not infer a position."
                )
            elif operation == "list_body_capabilities" and code == "INVALID_PARAMS":
                from rosclaw.daemon.protocol import CAPABILITY_STATUS_FILTERS

                message = f"Choose a status from {', '.join(CAPABILITY_STATUS_FILTERS)}."
            self._unavailable(operation, message + suffix, code=code)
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
