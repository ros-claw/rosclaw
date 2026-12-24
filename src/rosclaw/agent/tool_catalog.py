"""Canonical MCP tool catalog advertised to agent clients."""

from __future__ import annotations

ROBOT_SKILL_URI = "rosclaw://skills/rosclaw-robot/SKILL.md"

# Codex loads project instructions even for unrelated work. Keep only the
# safety boundary and resource routes here. Tool details travel with MCP.
PROJECT_GUIDE = (
    "Use ROSClaw MCP directly, never shell commands. Missing tools mean unavailable. "
    "Readiness only: read_mcp_resource "
    '{"server":"rosclaw","uri":"rosclaw://daemon/status"} once. '
    "Report daemon_instance_id, supervision_state and daemon_blockers with exact "
    "daemon_blocker_values or error.code and unknown state. Never move for a check. "
    "Status and history grant no authority. Respect read-only tasks. For original errors filtered only by body, "
    "domain and terminal state read "
    '{"server":"rosclaw","uri":"rosclaw://history/{body_id}/{domain}/{final_state}"}. '
    "SHADOW uses request_action once with TASK_VERIFIED by default. REAL requires "
    "request_guarded_action and operator approval. Check get_action_status by original "
    "action_id after timeouts. Never resubmit to recover a result."
)

READINESS_GUIDE = (
    f"{PROJECT_GUIDE}\n"
    f'Skill examples via read_mcp_resource {{"server":"rosclaw","uri":"{ROBOT_SKILL_URI}"}}. '
    "On APPROVAL_PENDING save proposal.request_id and proposal.daemon_instance_id. "
    "Pass both as request_id and expected_daemon_instance_id to get_approval_status or cancel_approval. "
    "Without resources use get_runtime_status for readiness and get_execution_receipt "
    "with run_reference and expected_fact_sha256 from query_memory for historical errors. "
    "Report receipt.action_id, final_state and errors[].code. Blockers prevent REAL work.\n"
    "Read get_robot_state once for a sample. Cite body_state.raw, body_state.source "
    "and is_stale. REPLAY is historical. For replay_offset both references yield absolute "
    "target_m. Use recorded_position from the sample (以该帧为参照点), round_reference_mm "
    "only if requested. Use origin only from zero (相对原点), offset_mm / 1000. "
    "Check bounds and final measured effect. Never invent a snapshot hash. "
    "Keep action_id and action_ref. Pass the latter as expected_action_ref on status, receipt, "
    "explanation and cancel_action. Never drop a mismatched reference. "
    "For a lost ID use get_action_status(active_for_body=body_id). Empty or truncated "
    "results cannot rule out dispatch. Never take over supervision. "
    "camera.capture_rgbd requires PHYSICALLY_OBSERVED and empty arguments. "
    "Recheck both images with get_execution_receipt(verify_rgbd=true).\n"
    "For history use query_memory with one execution domain. For newest use top_k=1, "
    "cite hits[0].value and hits[0].evidence.evidence_id. Stop on ABSTAIN. "
    "Answer supported parts now. If a source is absent, report the gap and stop. Preserve filters. With recording_window omit "
    "recording_streams. Spatial needs near_xyz_m, radius_m and map_revision. "
    "Use motion-contact for IMU, pixels_uv only after visual discovery."
)

P0_CORE_TOOLS: tuple[str, ...] = (
    "get_robot_state",
    "list_skills",
    "query_memory",
    "validate_trajectory",
    "sandbox_run",
    "practice_query",
    "emergency_stop",
)

P0_BODY_CONTEXT_TOOLS: tuple[str, ...] = (
    "get_body_profile",
    "get_body_state",
    "list_body_capabilities",
    "query_body",
    "validate_body_action",
    "get_calibration_status",
)

P0_CONTROL_PLANE_TOOLS: tuple[str, ...] = (
    "get_runtime_status",
    "request_action",
    "request_guarded_action",
    "get_action_status",
    "get_approval_status",
    "cancel_approval",
    "cancel_action",
)

P0_PRODUCT_TOOLS: tuple[str, ...] = (
    "get_product_status",
    "list_product_demos",
    "run_product_demo",
    "get_execution_receipt",
    "explain_execution",
)

# Legacy skill discovery is read-only. Physical work goes through rosclawd.
P0_CAPABILITY_TOOLS: tuple[str, ...] = ("resolve_capability",)

# MuJoCo Simulation Harness tools (PR-MH6, ADR-0014, 规格 §25/§26):
# Agent 原生物理实验面；全部 <= S1，usable_for_real_execution=false。
P0_SIM_TOOLS: tuple[str, ...] = (
    "sim_get_capabilities",
    "sim_load_model",
    "sim_inspect_model",
    "sim_patch_model",
    "sim_snapshot",
    "sim_observe",
    "sim_rollout",
    "sim_audit",
    "sim_compare",
    "sim_render",
    "sim_branch_experiment",
    "sim_compile_world",
    "sim_interact",
)

P0_AGENT_MCP_TOOLS: tuple[str, ...] = (
    P0_CORE_TOOLS
    + P0_BODY_CONTEXT_TOOLS
    + P0_CONTROL_PLANE_TOOLS
    + P0_PRODUCT_TOOLS
    + P0_CAPABILITY_TOOLS
    + P0_SIM_TOOLS
)

OBSERVATION_TOOL_NAMES = (
    "get_runtime_status",
    "get_robot_state",
    "list_body_capabilities",
    "describe_capability",
)
HARNESS_TOOL_NAMES = OBSERVATION_TOOL_NAMES + (
    "query_memory",
    "request_action",
    "request_guarded_action",
    "get_action_status",
    "cancel_action",
    "emergency_stop",
    "get_execution_receipt",
    "explain_execution",
    "get_approval_status",
    "cancel_approval",
)
PUBLIC_TOOL_NAMES = ("get_product_status", "list_product_demos")


def default_tool_names(transport: str) -> tuple[str, ...]:
    """Return the tool catalog available over the configured transport."""
    return HARNESS_TOOL_NAMES if transport == "stdio" else PUBLIC_TOOL_NAMES


MCP_TOOL_SAFETY_LEVELS: dict[str, str] = {
    "get_robot_state": "S0_READ_ONLY",
    "list_skills": "S0_READ_ONLY",
    "query_memory": "S0_READ_ONLY",
    "practice_query": "S0_READ_ONLY",
    "get_body_profile": "S0_READ_ONLY",
    "get_body_state": "S0_READ_ONLY",
    "list_body_capabilities": "S0_READ_ONLY",
    "describe_capability": "S0_READ_ONLY",
    "query_body": "S0_READ_ONLY",
    "validate_body_action": "S0_READ_ONLY",
    "get_calibration_status": "S0_READ_ONLY",
    "validate_trajectory": "S2_VALIDATED_PLAN",
    "sandbox_run": "S1_SIMULATION_ONLY",
    "emergency_stop": "S4_EMERGENCY",
    # MuJoCo Simulation Harness（规格 §26）：只读 S0，写/跑/审 S1；
    # 永不生成 REAL permit。
    "sim_get_capabilities": "S0_READ_ONLY",
    "sim_inspect_model": "S0_READ_ONLY",
    "sim_observe": "S0_READ_ONLY",
    "sim_compare": "S0_READ_ONLY",
    "sim_load_model": "S1_SIMULATION_ONLY",
    "sim_patch_model": "S1_SIMULATION_ONLY",
    "sim_snapshot": "S1_SIMULATION_ONLY",
    "sim_rollout": "S1_SIMULATION_ONLY",
    "sim_audit": "S1_SIMULATION_ONLY",
    "sim_render": "S1_SIMULATION_ONLY",
    "sim_branch_experiment": "S1_SIMULATION_ONLY",
    "sim_compile_world": "S1_SIMULATION_ONLY",
    "sim_interact": "S1_SIMULATION_ONLY",
    "get_runtime_status": "S0_READ_ONLY",
    "request_action": "S3_GUARDED_ACTION",
    "request_guarded_action": "S3_GUARDED_ACTION",
    "get_action_status": "S0_READ_ONLY",
    "get_approval_status": "S0_READ_ONLY",
    "cancel_approval": "S3_GUARDED_ACTION",
    "cancel_action": "S3_GUARDED_ACTION",
    "get_product_status": "S0_READ_ONLY",
    "list_product_demos": "S0_READ_ONLY",
    "run_product_demo": "S1_SIMULATION_ONLY",
    "get_execution_receipt": "S0_READ_ONLY",
    "explain_execution": "S0_READ_ONLY",
    # Body registry tools are not registered in the P0 server, but keeping
    # levels here prevents audit drift when they are enabled by a later server.
    "list_bodies": "S0_READ_ONLY",
    "get_body": "S0_READ_ONLY",
    "switch_body": "S0_CONFIG",
    "list_body_history": "S0_READ_ONLY",
    "check_skill_compatibility": "S0_READ_ONLY",
    "fleet_skill_compatibility": "S0_READ_ONLY",
    "rosclaw_know_research": "S0_READ_ONLY",
    "rosclaw_know_build_reference_pack": "S0_READ_ONLY",
    "rosclaw_know_open_reference_pack": "S0_READ_ONLY",
    "rosclaw_how_advice": "S0_ADVISORY",
    "resolve_capability": "S0_READ_ONLY",
}


def compact_safety_level(tool_name: str) -> str:
    """Return the short S-level used in agent context snapshots."""
    level = MCP_TOOL_SAFETY_LEVELS.get(tool_name, "UNKNOWN")
    return level.split("_", 1)[0]


__all__ = [
    "P0_CORE_TOOLS",
    "P0_BODY_CONTEXT_TOOLS",
    "P0_CONTROL_PLANE_TOOLS",
    "P0_PRODUCT_TOOLS",
    "P0_AGENT_MCP_TOOLS",
    "MCP_TOOL_SAFETY_LEVELS",
    "compact_safety_level",
]
