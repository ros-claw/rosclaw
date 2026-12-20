"""P0 MCP tool registration."""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import os
import time
import uuid
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any

from mcp.server.fastmcp import Context
from pydantic import Field, SkipValidation

from rosclaw.agent.tool_catalog import (
    HARNESS_TOOL_NAMES,
    MCP_TOOL_SAFETY_LEVELS,
    P0_AGENT_MCP_TOOLS,
    P0_CAPABILITY_TOOLS,
    P0_SIM_TOOLS,
    PUBLIC_TOOL_NAMES,
)
from rosclaw.contracts.observation import ReplayOffset
from rosclaw.contracts.physical_memory import PhysicalMemoryQuery
from rosclaw.contracts.verification import MAX_PREFLIGHT_CLAIMS, SignedVerificationEvidence
from rosclaw.daemon.protocol import CAPABILITY_STATUS_FILTERS
from rosclaw.firstboot.workspace import get_rosclaw_home
from rosclaw.interaction import ActionDisplay, InteractionClient, InteractionCoordinator
from rosclaw.kernel.contracts import EvidenceLevel
from rosclaw.mcp.adapters.runtime_client import RuntimeClient, validate_response_wait
from rosclaw.mcp.schemas.common import MCPError, make_error, make_response

ToolFunc = Callable[..., Any]


@dataclass(frozen=True)
class ToolSession:
    client: RuntimeClient | None = None
    project_root: str = ""
    runtime_profile: str = "default"
    agent_client: str = "claude-code"


# Child tasks inherit only the serving transport's client and audit labels.
_EMPTY_SESSION = ToolSession()
tool_session: ContextVar[ToolSession] = ContextVar("tool_session", default=_EMPTY_SESSION)


def set_client(client: RuntimeClient | None) -> None:
    """Inject a client for direct Python callers in this context."""
    tool_session.set(replace(tool_session.get(), client=client))


def set_context(
    *,
    project_root: str | None = None,
    runtime_profile: str | None = None,
    agent_client: str | None = None,
) -> None:
    current = tool_session.get()
    tool_session.set(
        ToolSession(
            current.client,
            current.project_root if project_root is None else project_root,
            current.runtime_profile if runtime_profile is None else runtime_profile,
            current.agent_client if agent_client is None else agent_client,
        )
    )


def _client() -> RuntimeClient:
    client = tool_session.get().client
    if client is None:
        raise MCPError("CLIENT_NOT_INITIALIZED", "RuntimeClient has not been set for MCP tools.")
    return client


def _redact_for_audit(arguments: dict[str, Any]) -> dict[str, Any]:
    """Return a recursively redacted copy of arguments safe for audit logs."""

    sensitive = {
        "approval_id",
        "api_key",
        "apikey",
        "auth",
        "authorization",
        "credential",
        "credentials",
        "key",
        "password",
        "permit",
        "permit_id",
        "private_key",
        "secret",
        "token",
    }
    sensitive_suffixes = (
        "_api_key",
        "_apikey",
        "_credential",
        "_password",
        "_permit",
        "_private_key",
        "_secret",
        "_token",
    )

    def redact(value: Any, *, depth: int = 0) -> Any:
        if depth >= 12:
            return "<REDACTED_DEPTH_LIMIT>"
        if isinstance(value, dict):
            redacted: dict[Any, Any] = {}
            for key, item in value.items():
                normalized = key.lower().replace("-", "_") if isinstance(key, str) else ""
                if normalized in sensitive or normalized.endswith(sensitive_suffixes):
                    redacted[key] = "<REDACTED>"
                else:
                    redacted[key] = redact(item, depth=depth + 1)
            return redacted
        if isinstance(value, list):
            return [redact(item, depth=depth + 1) for item in value]
        if isinstance(value, tuple):
            return tuple(redact(item, depth=depth + 1) for item in value)
        return value

    return redact(arguments)


def _audit(
    trace_id: str,
    tool: str,
    arguments: dict[str, Any],
    response: dict[str, Any],
    latency_ms: float,
) -> None:
    """Append one JSON line to ~/.rosclaw/logs/mcp/audit.jsonl."""
    home = os.environ.get("ROSCLAW_HOME", str(get_rosclaw_home()))
    log_dir = Path(home) / "logs" / "mcp"
    try:
        log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        log_dir.chmod(0o700)
        line = json.dumps(
            {
                "trace_id": trace_id,
                "timestamp": make_response({})["timestamp"],
                "agent_client": tool_session.get().agent_client,
                "project_root": tool_session.get().project_root,
                "runtime_profile": tool_session.get().runtime_profile,
                "tool": tool,
                "input_redacted": _redact_for_audit(arguments),
                "ok": response.get("ok", False),
                "latency_ms": round(latency_ms, 3),
                "safety_level": MCP_TOOL_SAFETY_LEVELS.get(tool, "UNKNOWN"),
            },
            ensure_ascii=False,
            default=str,
        )
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(log_dir / "audit.jsonl", flags, 0o600)
        try:
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "a", encoding="utf-8") as file:
                descriptor = -1
                file.write(line + "\n")
        finally:
            if descriptor >= 0:
                os.close(descriptor)
    except Exception:
        # Audit must never break a tool call.
        pass


def _tool(coro_factory: Callable[..., Any]) -> ToolFunc:
    return _tool_wrapper(coro_factory.__name__, coro_factory)


def _tool_wrapper(name: str, coro_factory: Callable[..., Any]) -> ToolFunc:
    """Wrap a tool coroutine so it returns a JSON envelope and catches errors.

    The wrapper preserves the original tool signature so that FastMCP can expose
    accurate input schemas, but declares a ``str`` return type so the JSON
    envelope is treated as unstructured text content.
    """

    @functools.wraps(
        coro_factory,
        assigned=("__module__", "__name__", "__qualname__", "__doc__"),
    )
    async def wrapper(*args: Any, **kwargs: Any) -> str:
        trace_id = str(uuid.uuid4())
        started = time.perf_counter()
        try:
            data = await coro_factory(*args, **kwargs)
            if isinstance(data, dict):
                # Peer credentials authenticate the local IPC exchange. Keep the
                # original SDK result and nested receipt facts intact.
                data = {k: v for k, v in data.items() if k not in {"daemon_peer", "authenticated_peer"}}
            envelope = make_response(
                data, trace_id=trace_id, runtime_profile=tool_session.get().runtime_profile
            )
        except MCPError as exc:
            envelope = exc.to_envelope(
                trace_id=trace_id, runtime_profile=tool_session.get().runtime_profile
            )
        except Exception as exc:  # noqa: BLE001
            envelope = make_error(
                "RUNTIME_ERROR",
                f"{name} failed: {exc}",
                trace_id=trace_id,
                runtime_profile=tool_session.get().runtime_profile,
            )
        latency_ms = (time.perf_counter() - started) * 1000
        _audit(trace_id, name, kwargs, envelope, latency_ms)
        return json.dumps(envelope, ensure_ascii=False, default=str)

    # Preserve the original parameter schema for MCP discovery, but force the
    # return annotation to ``str`` so FastMCP does not try to validate the JSON
    # envelope as structured output. Remove ``__wrapped__`` so introspection does
    # not follow the chain back to the original dict-returning signature.
    original_sig = inspect.signature(coro_factory, eval_str=True)
    wrapper_any: Any = wrapper
    wrapper_any.__signature__ = original_sig.replace(return_annotation=str)
    wrapper_any.__annotations__ = {**coro_factory.__annotations__, "return": str}
    wrapper_any.__name__ = name
    wrapper_any.__dict__.pop("__wrapped__", None)
    return wrapper


# ---------------------------------------------------------------------------
# P0 tool implementations
# ---------------------------------------------------------------------------


def _project_offset(state: dict[str, Any], replay_offset: ReplayOffset) -> dict[str, Any]:
    try:
        return ReplayOffset.model_validate(replay_offset).project(state)
    except (ValueError, ArithmeticError):
        raise MCPError(
            "REPLAY_OFFSET_UNAVAILABLE",
            "Supply a recorded Cartesian field in metres, signed integer offset_mm and reference "
            "origin (absolute) or recorded_position (displacement). Only the sample can be rounded.",
        ) from None


@_tool
async def get_robot_state(
    replay_offset: SkipValidation[ReplayOffset | None] = None,
) -> dict[str, Any]:
    """Read the latest sample including the loaded replay frame. For replay targets in mm,
    pass replay_offset with field, signed offset_mm and the user's reference on this read.
    reference="origin" (相对原点) gives an absolute target_m = offset_mm / 1000.
    reference="recorded_position" (从回放位置出发) adds that displacement to the sample.
    Only for the latter, set round_reference_mm=true if asked (ties away from zero).
    Cite body_state.source, body_state.raw and is_stale. Diagnostic scans provide no
    pose, readiness or motion authority.
    """
    state = await _client().get_robot_state()
    if replay_offset is not None:
        return {**state, "replay_offset": _project_offset(state, replay_offset)}
    raw = state.get("body_state", {}).get("raw") if state.get("mode") == "replay" else None
    if isinstance(raw, dict) and {"x_m", "y_m", "z_m"}.intersection(raw):
        return {
            **state,
            "replay_guidance": (
                "Compute target_m with replay_offset. Choose reference=origin for an absolute "
                "coordinate (相对原点), recorded_position for a displacement from this sample."
            ),
        }
    return state


@_tool
async def list_skills(skill_type: str | None = None, full_ids: bool = False) -> dict[str, Any]:
    """List skills registered in the runtime."""
    return await _client().list_skills(skill_type=skill_type, full_ids=full_ids)


@_tool
async def query_memory(
    instruction: str, limit: int = 5, outcome_filter: str | None = None
) -> dict[str, Any]:
    """Query past experiences similar to the given instruction."""
    return await _client().query_memory(instruction, limit=limit, outcome_filter=outcome_filter)


# Publish the full selector schema. Validate once inside the tool so rejected
# requests retain the normal trace, audit record and structured MCP error.
async def _query_physical_memory(query: SkipValidation[PhysicalMemoryQuery]) -> dict[str, Any]:
    """Find historical evidence with body_id, allowed_domains and a selector.

    Pass query as an object. For unknown IDs use episode_search with the requested
    capability_id, fault_code or time range [not_before, before) with UTC offsets.
    Omit episode_search.final_state unless explicitly filtering by that state.
    A fault can have several outcomes. Read final_state from the hit when reporting it.
    For the newest match set top_k=1 and use hits[0]. Cite evidence.evidence_id and
    value.action_id, fault_code and final_state directly. No receipt call is needed.
    On ABSTAIN stop. Report no matching evidence. Never substitute another fault.
    Only for requested original errors use the hit's get_execution_receipt arguments.
    Set include_powercontext=true with episode_search to verify the
    first returned episode's PowerContext artifact ID and revision in one call.
    For a specific record use query.action_id in place of episode_search.
    Report missing links from omissions. Historical records grant no authority.
    For the loaded replay frame use get_robot_state instead.
    For unlabeled historical observations set allowed_domains=["UNKNOWN"].
    For explicit mock recordings use ["FIXTURE"]. Keep that domain when paging.
    With a known recording_window, omit recording_streams. Search across batches
    in one call with recent_recordings=true, recording_window and recording_search.
    Copy nanoseconds as decimal strings. For an earlier page pass earlier_end_ns as end_ns.
    For spatial set modality="spatial", near_xyz_m=[x,y,z] and positive radius_m
    inside recording_search. Include map_revision in recording_window.
    For IMU or foot contact use modality="motion-contact".
    For RGB-D discovery use only {"modality":"visual"} in recording_search.
    Omit pixels_uv and event_id until a hit. Then replace recent_recordings
    with recording_id=evidence.evidence_id and keep the exact window.
    Add the matched event_id and pixels_uv=[[column,row]] to recording_search.
    A null camera_xyz_m means no supported metric point.
    Filter recorded visual model proposals by exact object_label, optional
    min_confidence and model_sha256. Treat labels as historical model output.
    Report omissions on incomplete searches.
    For similar images use visual similar_to with the reference practice_id or recording_id,
    event_id, log_time_ns (copy log_time_ns_decimal) and max_cosine_distance.
    For aligned, fixed views add depth_uv and max_depth_delta_m to similar_to.
    Only to discover streams in one batch without a window, use recording_streams={}
    with practice_id (batch name) or recording_id (full SHA-256 evidence ID).
    Historical evidence grants no permission. The operator supplies the scope.
    """
    from rosclaw.memory.physical_cli import query_configured_physical_memory

    try:
        request = PhysicalMemoryQuery.model_validate(query)
    except ValueError:
        hint = (
            "Pass query as a JSON object containing body_id, allowed_domains and a selector. "
            "Avoid string encoding. Keep the original filters."
        )
        if not isinstance(query, dict):
            hint = (
                "Pass query as a JSON object. Remove string encoding around the object. "
                "Keep the same body, evidence domain and requested filters."
            )
        elif query.get("recording_streams") is not None and all(
            isinstance(query.get(key), dict) for key in ("recording_window", "recording_search")
        ):
            hint = (
                "Omit recording_streams. Keep recording_window and recording_search "
                "with the original body, domain and filters. Stream discovery requires "
                "one exact batch without a window."
            )
        elif isinstance(query.get("recording_search"), dict):
            hint = _recording_search_hint(query)
        elif query.get("include_powercontext") is True and (
            query.get("episode_search") is not None or not query.get("action_id")
        ):
            hint = (
                "Use either query.episode_search (first returned action) or query.action_id "
                "(exact action) with query.include_powercontext=true. Keep body_id and "
                "allowed_domains unchanged."
            )
        raise MCPError(
            "PHYSICAL_MEMORY_QUERY_INVALID",
            hint,
            details={"usable_for_real_execution": False},
        ) from None
    try:
        result = await asyncio.to_thread(query_configured_physical_memory, request)
    except ValueError:
        raise MCPError(
            "PHYSICAL_MEMORY_UNAVAILABLE",
            "Historical evidence unavailable. Check the configured memory sources.",
            details={"usable_for_real_execution": False},
        ) from None
    if result["status"] == "MEMORY_SCOPE_NOT_CONFIGURED":
        raise MCPError(
            "MEMORY_SCOPE_NOT_CONFIGURED",
            "The local operator has not configured a memory scope.",
            details={"usable_for_real_execution": False},
        )
    return {**result, "usable_for_real_execution": False}


def _recording_search_hint(query: dict[str, Any]) -> str:
    """Only echo public field names. The caller can carry private sensor identities."""
    search = query["recording_search"]
    guidance = (
        "Keep the body and filters, allowed_domains (UNKNOWN for unlabeled, FIXTURE for mocks), and the same "
        "recording_window with start_ns and end_ns as decimal strings. Omit recording_streams."
    )
    if search.get("modality") == "spatial":
        return (
            "For spatial include near_xyz_m=[x,y,z] and a positive radius_m inside "
            "recording_search. Include map_revision in recording_window. " + guidance
        )
    if search.get("modality") == "visual":
        return (
            "For visual discovery with recent_recordings=true omit pixels_uv and event_id. "
            "Only after a match replace recent_recordings with its recording_id and put "
            "event_id and pixels_uv=[[column,row]] in recording_search. " + guidance
        )
    return (
        "Use one recording_search modality. For motion-contact omit near_xyz_m, "
        "radius_m and pixels_uv. Omit event_id with recent_recordings. " + guidance
    )


@_tool
async def validate_trajectory(
    trajectory: list[list[float]], safety_level: str = "MODERATE"
) -> dict[str, Any]:
    """Validate a trajectory through the firewall gate and sandbox simulation."""
    return await _client().validate_trajectory(trajectory, safety_level=safety_level)


@_tool
async def sandbox_run(joint_positions: list[float]) -> dict[str, Any]:
    """Run one MuJoCo simulation step with the given joint positions."""
    return await _client().sandbox_run(joint_positions)


# ---------------------------------------------------------------------------
# Preserve each simulation method's signature and documentation in tools/list.
def _simulation_tool(name: str) -> ToolFunc:
    method = getattr(RuntimeClient, name)

    @functools.wraps(method)
    async def invoke(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return await method(_client(), *args, **kwargs)

    signature = inspect.signature(method, eval_str=True)
    invoke.__signature__ = signature.replace(parameters=list(signature.parameters.values())[1:])
    return _tool_wrapper(name, invoke)


for _name in P0_SIM_TOOLS:
    globals()[_name] = _simulation_tool(_name)


@_tool
async def practice_query(episode_id: str | None = None, limit: int = 10) -> dict[str, Any]:
    """List practice episodes or fetch one by ID."""
    return await _client().practice_query(episode_id=episode_id, limit=limit)


@_tool
async def emergency_stop(reason: str) -> dict[str, Any]:
    """Request daemon E-Stop and return its physical-stop evidence."""
    return await _client().emergency_stop(reason)


# ---------------------------------------------------------------------------
# rosclawd control-plane tools
# ---------------------------------------------------------------------------


@_tool
async def get_runtime_status() -> dict[str, Any]:
    """Check daemon readiness for robot tasks. This never authorizes REAL work.

    Quote daemon_instance_id, supervision_state and each daemon_blocker_values
    key and value verbatim. On error quote error.code and report state unknown.
    Includes ledger, recovery and stop state."""
    return await _client().get_runtime_status()


# Advertise the kernel contract without changing how existing callers receive
# structured admission errors or how the runtime normalizes evidence levels.
_CapabilityArguments = Annotated[
    dict[str, Any],
    Field(
        description=(
            "Only capability inputs. Copy the supplied object exactly, including {}. "
            "Keep envelope fields such as body_id and body_snapshot_hash at the top level."
        ),
    ),
]
_RequiredEvidence = Annotated[
    str,
    Field(
        description="Keep the default unless the task requires another evidence level.",
        json_schema_extra={"enum": [level.value for level in EvidenceLevel]},
    ),
]
_ActionTimeout = Annotated[
    float,
    Field(
        description="Positive verification budget. Omit for the 30 second default, even when wait_timeout_sec is zero.",
        json_schema_extra={"exclusiveMinimum": 0, "maximum": 3600},
    ),
]
_ResponseWait = Annotated[
    float,
    Field(
        description="Seconds to wait for a receipt. Use zero here alone for a ticket. Never copy zero to timeout_sec.",
        json_schema_extra={"minimum": 0},
    ),
]


@_tool
async def request_action(
    capability_id: str,
    arguments: _CapabilityArguments,
    execution_mode: str = "SHADOW",
    body_snapshot_hash: str = "",
    body_id: str | None = None,
    action_id: str | None = None,
    required_evidence: _RequiredEvidence = "TASK_VERIFIED",
    timeout_sec: _ActionTimeout = 30.0,
    wait_timeout_sec: _ResponseWait = 2.0,
    replay_offset: SkipValidation[ReplayOffset | None] = None,
) -> dict[str, Any]:
    """Submit SHADOW work once. Use request_guarded_action for REAL execution.

    For replay goals in mm, check the requested reference first. Use origin for an absolute
    position (相对原点), recorded_position for a displacement from the sample. If the capability
    takes target_m, copy get_robot_state's replay_offset.target_m into arguments.target_m
    and repeat the same replay_offset input beside arguments for a pre-submission check.
    Verify the final measurement against the requested target even on COMPLETED.
    Give the exact configured body_id and omit body_snapshot_hash to bind the current Pack.
    A standalone executor requires a verified snapshot hash.
    Keep TASK_VERIFIED unless explicitly instructed otherwise. Never invent a body hash.
    Acceptance is not completion. Use get_action_status with the returned action_id.
    At FINISHED or CANCELLED stop polling and read receipt.final_state and errors[].code.
    If needed, call get_execution_receipt with that ID as run_reference.
    Never resubmit on a wait timeout."""
    if str(execution_mode).upper() == "REAL":
        raise MCPError(
            "INTERACTION_REQUIRED",
            "REAL execution moved to request_guarded_action so approval stays in context.",
            details={
                "replacement_tool": "request_guarded_action",
                "execution_mode": "REAL",
                "trust_level": "UNAVAILABLE",
                "usable_for_real_execution": False,
            },
        )
    client = _client()
    projection = None
    if replay_offset is not None:
        if str(execution_mode).upper() != "SHADOW" or not body_id:
            raise MCPError("REPLAY_OFFSET_UNAVAILABLE", "Specify SHADOW and the recorded body_id.")
        state = await client.get_robot_state()
        if body_id != state.get("robot_id"):
            raise MCPError("REPLAY_OFFSET_UNAVAILABLE", "The recorded body_id differs.")
        projection = _project_offset(state, replay_offset)
        target = arguments.get("target_m")
        if type(target) not in (int, float) or target != projection["target_m"]:
            raise MCPError(
                "REPLAY_TARGET_MISMATCH",
                "No action submitted. The absolute target_m differs from the replay projection.",
                details={"replay_offset": projection, "usable_for_real_execution": False},
            )
    result = await client.request_action(
        capability_id=capability_id,
        arguments=arguments,
        execution_mode=execution_mode,
        body_snapshot_hash=body_snapshot_hash,
        body_id=body_id,
        action_id=action_id,
        required_evidence=required_evidence,
        timeout_sec=timeout_sec,
        wait_timeout_sec=wait_timeout_sec,
    )
    return {**result, "replay_offset": projection} if projection is not None else result


@_tool
async def request_guarded_action(
    ctx: Context[Any, Any, Any],
    capability_id: str,
    arguments: _CapabilityArguments,
    title: str,
    summary: str,
    physical_effects: list[str],
    body_snapshot_hash: str = "",
    body_id: str | None = None,
    action_id: str | None = None,
    deadline_at: str | None = None,
    required_evidence: _RequiredEvidence = "TASK_VERIFIED",
    timeout_sec: _ActionTimeout = 30.0,
    wait_timeout_sec: _ResponseWait = 2.0,
    constraints: list[str] | None = None,
    verification: list[str] | None = None,
    abort: list[str] | None = None,
    risk_tier: str = "HIGH",
    verification_evidence: Annotated[
        list[SignedVerificationEvidence], Field(max_length=MAX_PREFLIGHT_CLAIMS)
    ]
    | None = None,
) -> dict[str, Any]:
    """Confirm one exact REAL action, including any Pack-required evidence.

    Give the exact configured body_id and omit body_snapshot_hash to bind the current
    Pack before confirmation. Never supply credentials as capability arguments."""

    validate_response_wait(wait_timeout_sec)
    if _redact_for_audit(arguments) != arguments:
        raise MCPError("INVALID_PROPOSAL_DISPLAY", "Use bounded, non-secret capability arguments.")
    display = ActionDisplay(
        title=title,
        summary=summary,
        risk_tier=str(risk_tier).upper(),  # type: ignore[arg-type]
        physical_effects=physical_effects,
        constraints=constraints or [],
        verification=verification or [],
        abort=abort or [],
    )
    client = _client()
    prepared = await client.prepare_guarded_action(
        capability_id=capability_id,
        arguments=arguments,
        body_snapshot_hash=body_snapshot_hash,
        body_id=body_id,
        action_id=action_id,
        deadline_at=deadline_at,
        required_evidence=required_evidence,
        timeout_sec=timeout_sec,
        display=display.model_dump(mode="json"),
        verification_evidence=verification_evidence,
    )
    coordinator = InteractionCoordinator(InteractionClient(client))
    return await coordinator.complete_prepared(
        ctx,
        prepared_action=prepared,
        approval_request=prepared.approval_request,
        wait_timeout_sec=wait_timeout_sec,
    )


@_tool
async def get_action_status(
    action_id: str | None = None, active_for_body: str | None = None
) -> dict[str, Any]:
    """Use action_id for status and any terminal ExecutionReceipt.

    If the ID was lost, pass only active_for_body with the exact body ID to find
    this Unix user's queued and running actions. An empty or truncated list
    cannot rule out prior dispatch. Never resubmit. Reads do not renew leases.
    FINISHED or CANCELLED ends polling. Use receipt.final_state for the outcome, including failures."""
    return await _client().get_action_status(action_id, active_for_body=active_for_body)


@_tool
async def get_approval_status(request_id: str) -> dict[str, Any]:
    """Read an owned Operator Broker proposal without exposing decision secrets."""
    return await _client().get_approval_status(request_id)


@_tool
async def cancel_approval(request_id: str) -> dict[str, Any]:
    """Cancel an owned pending proposal before an Operator decides it."""
    return await _client().cancel_approval(request_id)


@_tool
async def cancel_action(action_id: str) -> dict[str, Any]:
    """Cancel queued work or request active cancellation. Check physical stop evidence separately."""
    return await _client().cancel_action(action_id)


# ---------------------------------------------------------------------------
# P0 body tools (e-URDF / Body Runtime)
# ---------------------------------------------------------------------------


@_tool
async def get_body_profile() -> dict[str, Any]:
    """Return a static profile summary of the current body."""
    return await _client().get_body_profile()


@_tool
async def get_body_state(include_runtime: bool = True) -> dict[str, Any]:
    """Return current body safety state and capability matrix."""
    return await _client().get_body_state(include_runtime=include_runtime)


@_tool
async def list_body_capabilities(
    status: Annotated[str, Field(json_schema_extra={"enum": list(CAPABILITY_STATUS_FILTERS)})] = "all",
) -> dict[str, Any]:
    """List capabilities. Omit status for discovery. An enabled capability still needs a readiness check."""
    return await _client().list_body_capabilities(status=status)


@_tool
async def describe_capability(capability_id: str) -> dict[str, Any]:
    """Read the available modes, constraints, and readiness for one daemon capability."""
    inventory = await _client().list_body_capabilities()
    capability = inventory["capabilities"].get(capability_id)
    if capability is None:
        raise MCPError(
            "CAPABILITY_NOT_FOUND", f"Capability {capability_id!r} is absent from inventory."
        )
    return {
        "robot_id": inventory.get("robot_id"),
        "body": inventory.get("body"),
        "capability_id": capability_id,
        "capability": capability,
        "inventory_owner": inventory.get("inventory_owner"),
        "usable_for_real_execution": False,
    }


@_tool
async def query_body(question: str) -> dict[str, Any]:
    """Answer a natural-language question about the current body."""
    return await _client().query_body(question)


@_tool
async def validate_body_action(
    action: str,
    capability_id: str,
    risk: str = "medium",
) -> dict[str, Any]:
    """Validate a proposed physical action against the current body."""
    return await _client().validate_body_action(action, capability_id, risk=risk)


@_tool
async def get_calibration_status(component: str | None = None) -> dict[str, Any]:
    """Return calibration status for the body or a named component."""
    return await _client().get_calibration_status(component=component)


# ---------------------------------------------------------------------------
# Product workflow tools (simulation and receipt access only)
# ---------------------------------------------------------------------------


@_tool
async def get_product_status() -> dict[str, Any]:
    """Return the canonical release, support tiers, and evidence boundary."""
    from rosclaw.product.status import load_product_status

    return {
        "execution_mode": "NONE",
        "trust_level": "DECLARED_AND_VALIDATED",
        "usable_for_real_execution": False,
        "product_status": load_product_status(),
    }


@_tool
async def list_product_demos() -> dict[str, Any]:
    """List official evidence-bearing product demos."""
    from rosclaw.product.demo import list_demos

    return {
        "execution_mode": "NONE",
        "trust_level": "DECLARED_AND_VALIDATED",
        "usable_for_real_execution": False,
        "demos": [demo.to_dict() for demo in list_demos()],
    }


@_tool
async def run_product_demo(
    demo_id: str = "ur5e-reach",
    target: list[float] | None = None,
    max_steps: int = 1200,
    tolerance_m: float = 0.008,
    seed: int = 0,
) -> dict[str, Any]:
    """Run an official simulation demo and persist its ExecutionReceipt."""
    from rosclaw.product.demo import DemoConfigurationError, DemoNotFoundError, run_demo

    target_tuple: tuple[float, float, float] | None = None
    if target is not None:
        if len(target) != 3:
            raise MCPError("INVALID_ARGUMENT", "target must contain exactly three coordinates.")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in target):
            raise MCPError(
                "INVALID_ARGUMENT",
                "target coordinates must be finite numbers.",
            )
        target_tuple = (float(target[0]), float(target[1]), float(target[2]))

    try:
        receipt, receipt_path = await asyncio.to_thread(
            run_demo,
            demo_id,
            target=target_tuple,
            max_steps=max_steps,
            tolerance_m=tolerance_m,
            seed=seed,
            actor_id="rosclaw-mcp",
            agent_framework=tool_session.get().agent_client,
        )
    except DemoNotFoundError as exc:
        raise MCPError("DEMO_NOT_FOUND", str(exc)) from exc
    except DemoConfigurationError as exc:
        raise MCPError("INVALID_ARGUMENT", str(exc)) from exc

    payload = receipt.to_dict()
    return {
        "execution_mode": payload.get("execution_mode"),
        "trust_level": payload.get("trust_level"),
        "usable_for_real_execution": False,
        "receipt": payload,
        "receipt_path": str(receipt_path),
    }


async def _receipt_result(
    reference: str, *, explain: bool, digest: str | None = None
) -> dict[str, Any]:
    from rosclaw.kernel.contracts import dispatch_acceptance

    result = await _client().read_execution_receipt(reference, expected_fact_sha256=digest)
    receipt = result["receipt"]
    if explain:
        from rosclaw.product.explain import explain_receipt

        result = result.copy()
        result["explanation"] = explain_receipt(result.pop("receipt"), result["receipt_path"])
    return {
        **result,
        "execution_mode": receipt.get("execution_mode"),
        "trust_level": receipt.get("trust_level"),
        "dispatch_acceptance": dispatch_acceptance(receipt),
        "usable_for_real_execution": False,
    }


@_tool
async def get_execution_receipt(run_reference: str = "latest") -> dict[str, Any]:
    """Read a persisted receipt. In the harness, use the original daemon action ID."""
    return await _receipt_result(run_reference, explain=False)


@_tool
async def explain_execution(run_reference: str = "latest") -> dict[str, Any]:
    """Explain the receipt. In the harness, use the original daemon action ID."""
    return await _receipt_result(run_reference, explain=True)


async def _daemon_receipt(run_reference: str, expected_fact_sha256: str | None = None) -> dict[str, Any]:
    """Read an original receipt by action ID. For history only request extra details
    explicitly needed beyond the summary. Pass both fields from hit.get_execution_receipt.
    Stop on a missing or mismatched original.
    """
    return await _receipt_result(run_reference, explain=False, digest=expected_fact_sha256)


async def _daemon_explanation(run_reference: str, expected_fact_sha256: str | None = None) -> dict[str, Any]:
    """Explain an action by ID. For history pass both fields from hit.get_execution_receipt."""
    return await _receipt_result(run_reference, explain=True, digest=expected_fact_sha256)


# ---------------------------------------------------------------------------
# Body registry tools (P2 / body scope, not part of P0_TOOLS)
# ---------------------------------------------------------------------------


@_tool
async def list_bodies() -> dict[str, Any]:
    """List all registered bodies in the workspace."""
    return await _client().list_bodies()


@_tool
async def get_body(body_id: str) -> dict[str, Any]:
    """Get registry entry and effective body snapshot for a specific body."""
    return await _client().get_body(body_id)


@_tool
async def switch_body(body_id: str) -> dict[str, Any]:
    """Switch the active body pointer (registry-only config change)."""
    return await _client().switch_body(body_id)


@_tool
async def list_body_history(body_id: str) -> dict[str, Any]:
    """List snapshot history for a specific body."""
    return await _client().list_body_history(body_id)


@_tool
async def check_skill_compatibility() -> dict[str, Any]:
    """Check skill compatibility for the current body."""
    return await _client().check_skill_compatibility()


@_tool
async def fleet_skill_compatibility() -> dict[str, Any]:
    """Aggregate skill compatibility across all bodies in the workspace."""
    return await _client().fleet_skill_compatibility()


# ---------------------------------------------------------------------------
# Capability tools (Skill Runtime 2.0, doc §26)
#
# These deliberately bypass the runtime client: capability resolution must
# see the *whole skill ecosystem* (catalog), not just the runtime registry.
# ---------------------------------------------------------------------------


def _capability_error(code: str, message: str) -> MCPError:
    """Error envelope that honest clients can trust-read (UNAVAILABLE)."""
    return MCPError(
        code,
        message,
        details={"trust_level": "UNAVAILABLE", "usable_for_real_execution": False},
    )


@_tool
async def resolve_capability(intent: str) -> dict[str, Any]:
    """Resolve a natural-language intent to a capability + skill implementation.

    The agent never guesses skill names (doc §27): it states the goal and
    ROSClaw answers with the capability id, the selected skill, trust and
    compatibility — deterministically, no LLM required (doc §6).
    """
    from rosclaw.skill.resolver import CapabilityResolver

    resolution = await asyncio.to_thread(CapabilityResolver().resolve, intent)
    return resolution.to_dict()


@_tool
async def invoke_capability(capability_id: str, args: dict | None = None) -> dict[str, Any]:
    """Invoke a capability: resolve → auto-acquire (official only) → plan
    → AWAITING_APPROVAL job (doc §28/§29).

    Host-domain execution never happens here: the job waits for an
    approval bound to the plan hash (doc §21) and local-TTY authorization
    (doc §23). Third-party skills are never auto-installed (doc §29).
    """
    return await asyncio.to_thread(_invoke_capability_sync, capability_id, args)


def _invoke_capability_sync(capability_id: str, args: dict | None) -> dict[str, Any]:
    from rosclaw.hostops.planner import plan_hash
    from rosclaw.hostops.policy import HostOpsPolicy, HostOpsPolicyError
    from rosclaw.skill.jobs import SkillJobStore
    from rosclaw.skill.service import SkillPlanError, SkillService

    service = SkillService()
    hit = service.find_by_capability(capability_id)
    if hit is None:
        raise _capability_error(
            "CAPABILITY_NOT_FOUND",
            f"no skill implements capability {capability_id!r} in any catalog",
        )
    if not hit.installed:
        if not hit.official:
            # doc §29: third-party skills require an explicit operator install.
            return {
                "status": "INSTALL_REQUIRES_OPERATOR",
                "capability": capability_id,
                "selected_skill": hit.name,
                "executed": False,
                "instruction": f"run `rosclaw skill install {hit.name}` to proceed",
            }
        # doc §28: official (T1) skills may auto-acquire.
        service.ensure_installed(hit.name)
    try:
        plan = service.plan(hit.name, args or {})
        HostOpsPolicy().validate_plan(plan)
    except (SkillPlanError, HostOpsPolicyError) as exc:
        raise _capability_error("PLAN_REJECTED", f"plan for {hit.name} rejected: {exc}") from exc
    job = SkillJobStore().create(
        skill=hit.name,
        capability=capability_id,
        status="AWAITING_APPROVAL",
        plan_hash=plan_hash(plan),
        plan=plan,
    )
    return {
        "status": "AWAITING_APPROVAL",
        "job_id": job["job_id"],
        "capability": capability_id,
        "selected_skill": hit.name,
        "plan_hash": job["plan_hash"],
        "operations": [op["type"] for op in plan["operations"]],
        "executed": False,
        "instruction": (
            f"approve with `rosclaw skill run {hit.name} --action install "
            f"--approve {job['plan_hash']}`"
        ),
    }


@_tool
async def get_skill_job(job_id: str) -> dict[str, Any]:
    """Read a skill job record (doc §24 stable /job semantics)."""
    from rosclaw.skill.jobs import SkillJobStore

    job = await asyncio.to_thread(SkillJobStore().get, job_id)
    if job is None:
        raise _capability_error("JOB_NOT_FOUND", f"skill job {job_id!r} not found")
    return job


@_tool
async def cancel_skill_job(job_id: str) -> dict[str, Any]:
    """Cancel a non-terminal skill job (doc §24/§26)."""
    from rosclaw.skill.jobs import SkillJobStore

    try:
        return await asyncio.to_thread(SkillJobStore().cancel, job_id)
    except KeyError as exc:
        raise _capability_error("JOB_NOT_FOUND", str(exc)) from exc


def _catalog(names: tuple[str, ...], overrides: dict[str, ToolFunc] | None = None) -> list[ToolFunc]:
    """Resolve the ordered, trusted onboarding catalog against the tool implementations."""
    if len(names) != len(set(names)):
        raise ValueError("Duplicate MCP tool name")
    return [
        _tool_wrapper(name, overrides[name]) if overrides and name in overrides else globals()[name]
        for name in names
    ]


P0_TOOLS = _catalog(P0_AGENT_MCP_TOOLS)
PUBLIC_TOOLS = tuple(_catalog(PUBLIC_TOOL_NAMES))
_HARNESS_OVERRIDES = {
    "query_memory": _query_physical_memory,
    "get_execution_receipt": _daemon_receipt,
    "explain_execution": _daemon_explanation,
}
HARNESS_TOOLS = tuple(_catalog(HARNESS_TOOL_NAMES, _HARNESS_OVERRIDES))
BODY_TOOLS = [
    list_bodies,
    get_body,
    switch_body,
    list_body_history,
    check_skill_compatibility,
    fleet_skill_compatibility,
]
CAPABILITY_TOOLS = _catalog(P0_CAPABILITY_TOOLS)

__all__ = [
    "P0_TOOLS",
    "HARNESS_TOOLS",
    "BODY_TOOLS",
    "CAPABILITY_TOOLS",
    "set_client",
    "set_context",
    "ToolFunc",
    *P0_AGENT_MCP_TOOLS,
    *(tool.__name__ for tool in BODY_TOOLS),
]
