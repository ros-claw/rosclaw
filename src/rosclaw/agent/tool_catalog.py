"""Canonical MCP tool catalog advertised to agent clients."""

from __future__ import annotations

ROBOT_SKILL_URI = "rosclaw://skills/rosclaw-robot/SKILL.md"

READINESS_GUIDE = (
    "For ROSClaw tasks use the advertised MCP functions directly. Never use a shell or "
    "call the namespace mcp__rosclaw itself. If the required tool is missing, report it.\n"
    f'If skill instructions are needed, use read_mcp_resource with {{"server":"rosclaw","uri":"{ROBOT_SKILL_URI}"}}.\n'
    "For a ROSClaw readiness check only, call the host function read_mcp_resource with "
    'arguments {"server":"rosclaw","uri":"rosclaw://daemon/status"}. '
    "Use get_runtime_status on tool-only hosts. "
    "Do not submit an action for this check. "
    "After one read, end the turn with the evidence. For an error, quote error.code exactly "
    "and say the current state is unknown. For success, copy daemon_instance_id, "
    "supervision_state and each daemon_blockers entry with its exact value from daemon_blocker_values. Null means unknown. "
    "Any blocker prevents REAL work. An empty list still requires capability checks and "
    "operator approval. Status never grants permission to move.\n"
    "For the latest sample including a loaded replay frame use get_robot_state once. "
    "Read body_state.raw and cite body_state.source exactly with is_stale. REPLAY is historical "
    "even if fresh. For replay goals in mm pass replay_offset with field, signed offset_mm and "
    "reference to get_robot_state. Choose origin (相对原点) for an absolute coordinate in metres "
    "(offset_mm / 1000). Choose recorded_position for displacement from the sample (从当前位置位移). "
    "Only there set round_reference_mm if asked to round first. For SHADOW capabilities taking "
    "target_m, copy replay_offset.target_m "
    "exactly into arguments.target_m and repeat the replay_offset input at the top level. "
    "Check bounds before submitting and compare the final observation to the requested goal.\n"
    "After context loss, use get_action_status with only active_for_body set to the exact body ID "
    "to find unfinished work. Check the original action_id. Empty or truncated results cannot "
    "rule out a dispatch. Never submit a replacement or take over supervision.\n"
    "Use the exact configured body_id. The daemon's Robot Pack supplies the snapshot before "
    "confirmation. Keep an explicit snapshot unchanged. Standalone executors require a verified hash. "
    "For an authorized SHADOW task, submit request_action once. Never invent a body hash. "
    "Keep required_evidence at TASK_VERIFIED unless explicitly instructed otherwise. "
    "Use get_action_status with the original action_id. At FINISHED or CANCELLED, stop polling and "
    "report receipt.final_state and errors[].code. For a missing receipt use "
    "get_execution_receipt with run_reference set to that ID. Never resubmit to recover a result. "
    "REAL requests require request_guarded_action and operator approval.\n"
    "Call query_memory with a query object. Use episode_search.capability_id and fault_code "
    "for a named fault. Omit episode_search.final_state unless the user explicitly filters "
    "by that state. For the newest match set top_k=1. Read hits[0].value and "
    "hits[0].evidence.evidence_id directly. Stop on ABSTAIN. Report gaps and preserve filters. "
    'For historical streams use body_id and allowed_domains=["UNKNOWN"]. For mocks use ["FIXTURE"]. '
    "With a known recording_window, omit recording_streams. Search across batches with "
    "recent_recordings=true, recording_window and recording_search. "
    "For spatial include near_xyz_m and radius_m in recording_search and map_revision in the window. "
    "For IMU or feet use motion-contact. For visual first omit event_id and pixels_uv. "
    "Sample pixels only after selecting one recording_id and event_id. For image similarity, "
    "use the installed skill's example. Only to discover windows in one named batch "
    "use practice_id and recording_streams={}. Never guess a recording hash.\n"
    "Only for original errors with a specified body, domain and terminal state, "
    'call read_mcp_resource with {"server":"rosclaw","uri":"rosclaw://history/{body_id}/{domain}/{final_state}"}. '
    "Substitute the exact body ID, uppercase domain and state. Read once and report receipt.action_id, "
    "final_state and errors[].code as history only. Current readiness and permissions remain unknown. "
    "On error quote error.code and say outcome unknown. "
    "On tool-only hosts use get_execution_receipt once with run_reference and expected_fact_sha256 "
    "from query_memory for these details. Never infer results from filters."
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

# Skill Runtime 2.0 capability tools (doc §26): agents resolve/invoke
# capabilities without guessing skill names.
P0_CAPABILITY_TOOLS: tuple[str, ...] = (
    "resolve_capability",
    "invoke_capability",
    "get_skill_job",
    "cancel_skill_job",
)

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
    # Skill Runtime 2.0 capability tools (doc §26): resolution is read-only;
    # invoke only ever creates an AWAITING_APPROVAL job — execution needs a
    # plan-hash approval plus local-TTY authorization (§21/§23).
    "resolve_capability": "S0_READ_ONLY",
    "get_skill_job": "S0_READ_ONLY",
    "invoke_capability": "S3_GUARDED_ACTION",
    "cancel_skill_job": "S3_GUARDED_ACTION",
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
