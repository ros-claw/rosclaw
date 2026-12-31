"""P0 MCP tool registration."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import json
import os
import stat
import threading
import time
import uuid
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any

from mcp.server.mcpserver import Context
from pydantic import Field, SkipValidation, StrictBool, ValidationError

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
from rosclaw.daemon.client import STOP_WARNING
from rosclaw.daemon.protocol import CAPABILITY_STATUS_FILTERS
from rosclaw.firstboot.workspace import get_rosclaw_home
from rosclaw.interaction import ActionDisplay, InteractionClient, InteractionCoordinator
from rosclaw.interaction.results import redact_for_audit as _redact_for_audit
from rosclaw.interaction.results import safe_arguments
from rosclaw.kernel.contracts import EvidenceLevel
from rosclaw.mcp._offload import offload
from rosclaw.mcp.adapters.runtime_client import RuntimeClient, validate_response_wait
from rosclaw.mcp.schemas.common import MCPError, make_error, make_response
from rosclaw.utils.files import open_directory

ToolFunc = Callable[..., Any]
_AUDIT_SLOTS = threading.BoundedSemaphore(4)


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
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NONBLOCK | os.O_NOFOLLOW
        with open_directory(log_dir.absolute(), create=True) as directory:
            if os.fstat(directory).st_uid != os.geteuid():
                return
            os.fchmod(directory, 0o700)
            descriptor = os.open("audit.jsonl", flags, 0o600, dir_fd=directory)
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1:
                return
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

    The wrapper preserves the original tool signature so that MCPServer can expose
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
                private_fields = {"daemon_peer", "authenticated_peer", "receipt_feed_scope"}
                data = {k: v for k, v in data.items() if k not in private_fields}
            envelope = make_response(
                data, trace_id=trace_id, runtime_profile=tool_session.get().runtime_profile
            )
            if name == "emergency_stop" and data.get("ok") is not True:
                envelope.update(
                    ok=False,
                    error={
                        "code": data.get("error_code", "STOP_UNVERIFIED"),
                        "message": STOP_WARNING,
                        "details": {"usable_for_real_execution": False},
                    },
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
        # This redacted diagnostic log is best effort. The execution ledger
        # and permit consumption remain synchronous inside rosclawd.
        # Never serialize the injected SDK request, session or transport
        # metadata into a diagnostic record.
        kwargs.pop("ctx", None)
        with contextlib.suppress(Exception):
            async with asyncio.timeout(0.1):
                await offload(
                    _AUDIT_SLOTS, "mcp-audit", _audit, trace_id, name, kwargs, envelope, latency_ms
                )
        return json.dumps(envelope, ensure_ascii=False, default=str)

    # Preserve the original parameter schema for MCP discovery, but force the
    # return annotation to ``str`` so MCPServer does not try to validate the JSON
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
    Both references return absolute target_m. Only use reference="origin" (相对原点)
    for offsets from zero, target_m = offset_mm / 1000.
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
                "Both references yield absolute target_m. Use replay_offset with origin "
                "only from zero (相对原点), recorded_position from the sample (以该帧为参照点)."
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
    """Physical history only. Report absent documents as unknown. No free-text search.
    Supply query as an object with body_id and allowed_domains.
    For actions choose one execution domain and either action_id or episode_search.
    Pin an action_id with evidence.digest_sha256 as expected_fact_sha256.
    Keep body and domain fixed.
    Preserve capability_id, fault_code and time filters. Omit episode_search.final_state
    unless explicitly requested. For newest use top_k=1. Cite hits[0].value.action_id,
    final_state, fault_code and hits[0].evidence.evidence_id directly. Only for original
    errors use the hit's get_execution_receipt arguments. include_powercontext verifies
    the first action's artifact and original Source. When the Source is required,
    set include_powercontext="required" with action_id or episode_search and top_k=1.
    Stop on ABSTAIN. Report missing sources separately.
    Never infer permission or retry unrelated searches.

    Recordings use UNKNOWN for unlabeled or FIXTURE for mocks. Discover streams with
    practice_id or recording_id and recording_streams={}. With recording_window
    omit recording_streams. Copy nanoseconds as decimal strings. Use recent_recordings and
    recording_search across batches. Spatial requires near_xyz_m and radius_m inside
    recording_search and map_revision in the window. Use motion-contact for IMU or feet.
    Omit event_id and pixels_uv for discovery. For pixels select recording_id and event_id.
    For readback copy evidence.digest_sha256 to
    expected_recording_fact_sha256. Pin the reference separately inside similar_to.
    """
    from rosclaw.memory.physical_cli import query_configured_physical_memory
    from rosclaw.memory.runtime_retrieval.physical import fit_physical_report

    try:
        request = PhysicalMemoryQuery.model_validate(query)
    except ValueError as exc:
        hint = (
            "Pass query as a JSON object containing body_id, allowed_domains and a selector. "
            "Avoid string encoding. Keep the original filters. This tool cannot search "
            "documents. If a document is missing, report that gap and stop searching for it."
        )
        if not isinstance(query, dict):
            hint = (
                "Pass query as a JSON object. Remove string encoding around the object. "
                "Keep the same body, evidence domain and requested filters."
            )
        elif isinstance(exc, ValidationError) and any(
            error["type"] == "execution_domain_count"
            for error in exc.errors(include_input=False, include_context=False)
        ):
            hint = (
                "For episode_search or action_id use exactly one execution domain in "
                'allowed_domains, e.g. ["SHADOW"] for a SHADOW action. UNKNOWN alone is '
                "insufficient. Keep the requested body and filters. If the domain is "
                "unclear, ask instead of guessing."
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
        elif query.get("include_powercontext") == "required":
            hint = (
                "Keep include_powercontext='required', body_id and allowed_domains. "
                "Use action_id or episode_search with top_k=1, without other selectors."
            )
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
    response = {**result, "usable_for_real_execution": False}
    guidance = None
    if request.include_powercontext == "required" and result["status"] == "ABSTAIN":
        guidance = (
            "Stop. No verified PowerContext Source for this action. Report the evidence gap. "
            "Do not infer an outcome or decision, change filters or relax verification."
        )
    elif result["status"] == "ABSTAIN":
        guidance = (
            "Stop this search. Report the evidence gap and any independently supported "
            "answers. Do not broaden filters or switch to sensor data for documents. "
            "This result does not establish that an event never happened."
        )
    elif request.include_powercontext and result.get("hits"):
        reason = result["omissions"].get("powercontext")
        if reason:
            guidance = (
                "Report omissions.powercontext and cite the historical SQL evidence separately. "
                + (
                    "The artifact was withdrawn. Do not use it to support a recommendation."
                    if reason == "ARTIFACT_WITHDRAWN"
                    else "The link is unverified. Do not infer withdrawal or cite a Source."
                )
            )
        elif any("powercontext" in hit for hit in result["hits"]):
            guidance = (
                "For the linked hit only, cite powercontext.source_id for the original Source "
                "and artifact_id with revision for the artifact. Keep these separate from "
                "value.action_id and evidence.evidence_id."
            )
    elif (
        result["status"] == "FOUND"
        and request.episode_search is not None
        and any("task-episodic" in hit["experts"] for hit in result["hits"])
    ):
        guidance = (
            "Cite the matching episode's value.action_id and evidence.evidence_id directly. "
            "No receipt lookup is needed for these IDs. Report missing documents separately "
            "as unknown. Repeating an action search cannot retrieve them."
        )
    # Optional MCP hints must never displace evidence or consume its remaining budget.
    if guidance:
        enriched = {**response, "guidance": guidance}
        if len(json.dumps(enriched, ensure_ascii=False).encode()) <= request.max_bytes:
            return enriched
    return fit_physical_report(response, request.max_bytes)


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
        if "log_time_ns" in search:
            return (
                "For raw pixels select one practice_id or recording_id. Copy event_id and "
                "log_time_ns from raw_frames into the visual recording_search with pixels_uv. "
                "Omit recording_streams, recording_window, labels and recent_recordings."
            )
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
    vars(invoke)["__signature__"] = signature.replace(parameters=list(signature.parameters.values())[1:])
    return _tool_wrapper(name, invoke)


for _name in P0_SIM_TOOLS:
    globals()[_name] = _simulation_tool(_name)


@_tool
async def practice_query(episode_id: str | None = None, limit: int = 10) -> dict[str, Any]:
    """List practice episodes or fetch one by ID."""
    return await _client().practice_query(episode_id=episode_id, limit=limit)


@_tool
async def emergency_stop(reason: str = "MCP emergency stop") -> dict[str, Any]:
    """Stop all drivers on the connected daemon. Check data.robot_id and data.stopped.

    Acknowledgement alone leaves physical motion unknown. On error follow the
    site's emergency procedure immediately. Do not wait for another model turn.
    """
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

    Both references yield absolute target_m. Use origin only from zero (相对原点),
    recorded_position from the sample (以该帧为参照点). If the capability
    takes target_m, copy get_robot_state's replay_offset.target_m into arguments.target_m
    and repeat the same replay_offset input beside arguments for a pre-submission check.
    Verify the final measurement against the requested target even on COMPLETED.
    Give the exact configured body_id and omit body_snapshot_hash to bind the current Pack.
    A standalone executor requires a verified snapshot hash.
    Keep TASK_VERIFIED unless explicitly instructed otherwise. Never invent a body hash.
    Acceptance is not completion. Use get_action_status with the returned action_id.
    Save action_ref for expected_action_ref on subsequent reads.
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
    ctx: Context[Any, Any],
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
    Pack before confirmation. For camera.capture_rgbd use arguments={} and
    required_evidence="PHYSICALLY_OBSERVED". Never supply credentials as capability arguments."""

    validate_response_wait(wait_timeout_sec)
    if not safe_arguments(arguments):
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
    action_id: str | None = None,
    active_for_body: str | None = None,
    expected_action_ref: str | None = None,
) -> dict[str, Any]:
    """Use action_id for status and any terminal ExecutionReceipt.

    Pair the ID with expected_action_ref from the original action_ref when available.
    If the ID was lost, pass only active_for_body with the exact body ID to find
    this Unix user's queued and running actions. An empty or truncated list
    cannot rule out prior dispatch. Never resubmit. Reads do not renew leases.
    FINISHED or CANCELLED ends polling. Use receipt.final_state for the outcome, including failures."""
    return await _client().get_action_status(
        action_id, active_for_body=active_for_body, expected_action_ref=expected_action_ref
    )


@_tool
async def get_approval_status(
    request_id: str, expected_daemon_instance_id: str | None = None
) -> dict[str, Any]:
    """Match the original proposal.daemon_instance_id. Save action_id and action_ref after submission."""
    return await _client().get_approval_status(
        request_id, expected_daemon_instance_id=expected_daemon_instance_id
    )


@_tool
async def cancel_approval(request_id: str, expected_daemon_instance_id: str) -> dict[str, Any]:
    """Withdraw a pending proposal with its original daemon_instance_id. Never retry a lost reply."""
    return await _client().cancel_approval(
        request_id, expected_daemon_instance_id=expected_daemon_instance_id
    )


@_tool
async def cancel_action(action_id: str, expected_action_ref: str) -> dict[str, Any]:
    """Cancel queued or request active cancellation with the ticket's action_ref. Verify stop separately."""
    return await _client().cancel_action(action_id, expected_action_ref=expected_action_ref)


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
    reference: str,
    *,
    explain: bool,
    digest: str | None = None,
    verify_rgbd: bool = False,
    expected_action_ref: str | None = None,
) -> dict[str, Any]:
    from rosclaw.kernel.contracts import dispatch_acceptance

    result = await _client().read_execution_receipt(
        reference,
        expected_fact_sha256=digest,
        verify_rgbd=verify_rgbd,
        expected_action_ref=expected_action_ref,
    )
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


async def _daemon_receipt(
    run_reference: str,
    expected_fact_sha256: str | None = None,
    verify_rgbd: StrictBool = False,
    expected_action_ref: str | None = None,
) -> dict[str, Any]:
    """Read an original receipt by action ID. For history only request extra details
    explicitly needed beyond the summary. Pass both fields from hit.get_execution_receipt.
    Pass the original action_ref as expected_action_ref when available.
    Stop on a missing or mismatched original. For an explicit recheck of a completed
    camera.capture_rgbd action use verify_rgbd=true to have rosclawd verify both
    original PNGs. The separate rgbd_verification result never starts a new capture.
    """
    return await _receipt_result(
        run_reference,
        explain=False,
        digest=expected_fact_sha256,
        verify_rgbd=verify_rgbd,
        expected_action_ref=expected_action_ref,
    )


async def _daemon_explanation(
    run_reference: str,
    expected_fact_sha256: str | None = None,
    expected_action_ref: str | None = None,
) -> dict[str, Any]:
    """Explain an action by ID and optional expected_action_ref. For history pass both fields from hit.get_execution_receipt."""
    return await _receipt_result(
        run_reference,
        explain=True,
        digest=expected_fact_sha256,
        expected_action_ref=expected_action_ref,
    )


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
_HARNESS_OVERRIDES: dict[str, ToolFunc] = {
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
