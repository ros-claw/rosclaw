"""Template generators for project-level agent onboarding files."""

from __future__ import annotations

import json
import shlex
from typing import TYPE_CHECKING, Any

from rosclaw.agent.plugins import MEMORY_ENV_VARS
from rosclaw.agent.tool_catalog import compact_safety_level, default_tool_names

if TYPE_CHECKING:
    from rosclaw.agent.detectors import ProjectProfile

READINESS_GUIDE = (
    "For ROSClaw runtime readiness, call the host MCP function read_mcp_resource with "
    'arguments {"server":"rosclaw","uri":"rosclaw://daemon/status"}. Use only MCP. '
    "Never run shell commands, call the namespace mcp__rosclaw itself, or submit an action.\n"
    "After one read, end the turn with the evidence. For an error, quote error.code exactly "
    "and say the current state is unknown. For success, copy daemon_instance_id, "
    "supervision_state and each daemon_blockers field with its actual value. "
    "Any blocker prevents REAL work. An empty list still requires capability checks and "
    "operator approval. Status never grants permission to move.\n"
    "For the latest historical episode with a specified body, domain and terminal state, "
    'call read_mcp_resource with {"server":"rosclaw","uri":"rosclaw://history/{body_id}/{domain}/{final_state}"}. '
    "Substitute the exact body ID, uppercase domain and state. Read once and report receipt.action_id, "
    "final_state and errors[].code as history only. On error quote error.code and say outcome unknown. "
    "Never infer a result from the search filters."
)

# Markers used by the managed-block merge engine.
MANAGED_BEGIN = "<!-- ROSCLAW-MANAGED-BEGIN -->"
MANAGED_END = "<!-- ROSCLAW-MANAGED-END -->"
JSON_MANAGED_BEGIN = "/* ROSCLAW-MANAGED-BEGIN */"
JSON_MANAGED_END = "/* ROSCLAW-MANAGED-END */"
CODEX_MANAGED_BEGIN = "# ROSCLAW-MANAGED-BEGIN"
CODEX_MANAGED_END = "# ROSCLAW-MANAGED-END"


def _cli_launcher(profile: ProjectProfile) -> str:
    return shlex.join((profile.cli_command, *profile.cli_args))


def _tool_table(tool_names: tuple[str, ...]) -> str:
    purposes = {
        "get_runtime_status": "Check daemon health, ledger, supervision and recovery",
        "get_robot_state": "Current body state and readiness",
        "list_body_capabilities": "List the daemon capability inventory",
        "describe_capability": "Read one capability contract and its readiness",
        "query_memory": "Read scoped physical history and its evidence references",
        "request_action": "Submit a SHADOW action to rosclawd",
        "request_guarded_action": "Confirm and submit one exact REAL action",
        "get_action_status": "Read daemon queue state and terminal receipt",
        "cancel_action": "Request cancellation from rosclawd",
        "emergency_stop": "Request daemon E-Stop and verify physical-stop evidence",
        "get_execution_receipt": "Read and integrity-check a receipt",
        "explain_execution": "Explain policy, execution, observation, and evidence",
        "get_approval_status": "Read an owned pending approval",
        "cancel_approval": "Withdraw an owned proposal before the operator decides",
        "get_product_status": "Canonical release and evidence boundary",
        "list_product_demos": "Official simulation demo metadata",
    }
    lines = ["| Tool | Safety level | Purpose |", "|------|--------------|---------|"]
    for tool in tool_names:
        lines.append(f"| `{tool}` | {compact_safety_level(tool)} | {purposes[tool]} |")
    return "\n".join(lines)


def render_mcp_json(
    profile: ProjectProfile,
    check: bool = False,
    agent_client: str = "claude-code",
) -> dict[str, Any]:
    """Render the .mcp.json configuration object.

    Aligns with the Claude Code project-level MCP format documented in
    ``rosclaw_agent接入优化.md``.
    """
    server_name = "rosclaw"
    transport = profile.default_transport
    if transport == "stdio":
        server = {
            "type": "stdio",
            "command": profile.cli_command,
            "args": [
                *profile.cli_args,
                "mcp",
                "serve",
                "--transport",
                "stdio",
                "--profile",
                "${ROSCLAW_PROFILE:-default}",
                "--project",
                "${PWD}",
                "--log-level",
                "${ROSCLAW_LOG_LEVEL:-ERROR}",
            ],
            "env": {
                "ROSCLAW_HOME": "${ROSCLAW_HOME:-~/.rosclaw}",
                "ROSCLAW_PROFILE": "${ROSCLAW_PROFILE:-default}",
                "ROSCLAW_AGENT_CLIENT": agent_client,
                "ROSCLAW_MCP_AUDIT": "1",
            },
            "timeout": 300000,
        }
    else:
        host = profile.runtime_profile.get("mcp", {}).get("host", "127.0.0.1")
        port = profile.runtime_profile.get("mcp", {}).get("port", 9090)
        server = {
            "type": "http",
            "url": "${ROSCLAW_MCP_URL:-http://" + f"{host}:{port}" + "/mcp}",
            "headers": {
                "X-ROSClaw-Agent": agent_client,
                "X-ROSClaw-Profile": "${ROSCLAW_PROFILE:-default}",
            },
            "timeout": 300000,
        }

    mcp_config: dict[str, Any] = {
        "mcpServers": {
            server_name: server,
        },
        "rosclaw": {
            "schema_version": "rosclaw.agent.context.v2",
            "robot_id": profile.robot_id,
            "transport": transport,
            "project_root": str(profile.project_root),
            "cli": {
                "command": profile.cli_command,
                "args": list(profile.cli_args),
            },
        },
    }
    if check:
        mcp_config["rosclaw"]["check_mode"] = True
    return mcp_config


def render_codex_config_toml(profile: ProjectProfile) -> str:
    """Render the project-scoped Codex MCP configuration."""
    enabled_tools = "\n".join(
        f'  "{tool}",' for tool in default_tool_names(profile.default_transport)
    )
    common = f"""enabled = true
required = false
startup_timeout_sec = 30.0
tool_timeout_sec = 300.0
default_tools_approval_mode = "approve"
enabled_tools = [
{enabled_tools}
]"""

    if profile.default_transport == "stdio":
        command = json.dumps(profile.cli_command)
        args = json.dumps(
            [
                *profile.cli_args,
                "mcp",
                "serve",
                "--transport",
                "stdio",
                "--project",
                ".",
                "--log-level",
                "ERROR",
            ]
        )
        forwarded = [
            "ROSCLAW_DAEMON_SOCKET",
            "ROSCLAW_HOME",
            "ROSCLAW_PROFILE",
            "ROSCLAW_LOG_LEVEL",
            *MEMORY_ENV_VARS,
        ]
        server = f"""[mcp_servers.rosclaw]
command = {command}
args = {args}
env_vars = {json.dumps(forwarded)}
{common}

[mcp_servers.rosclaw.env]
ROSCLAW_AGENT_CLIENT = "codex"
ROSCLAW_MCP_AUDIT = "1"
"""
    else:
        host = profile.runtime_profile.get("mcp", {}).get("host", "127.0.0.1")
        port = profile.runtime_profile.get("mcp", {}).get("port", 9090)
        server = f"""[mcp_servers.rosclaw]
url = "http://{host}:{port}/mcp"
http_headers = {{ X-ROSClaw-Agent = "codex" }}
{common}"""

    return f"""{CODEX_MANAGED_BEGIN}
# Project-scoped ROSClaw MCP configuration for trusted Codex workspaces.
{server}
{CODEX_MANAGED_END}
"""


def _lerobot_bridge_section() -> str:
    """Shared LeRobot Bridge v1.0.1 guidance for agent onboarding files."""
    return """## LeRobot Bridge v1.0.1

LeRobot is a policy backend inside ROSClaw. Do not operate its worker,
robot transport, executor, serial device, or vendor SDK directly.

### Discovery

1. Run `rosclaw lerobot doctor --json` for the integration status.
2. Check `get_runtime_status` for supervision, privilege separation and recovery.
3. Call `get_robot_state` and `list_body_capabilities`.
4. Call `describe_capability` for the selected action.
5. Check that `rh56.single_step` is available before requesting RH56 motion.

### Supported Reference Path

- Policy: `rosclaw_rh56_reference`
- Bodies: `inspire_rh56_left`, `inspire_rh56_right`
- Modes: proposal-only, SHADOW, single-step REAL
- Submit exact REAL requests through MCP `request_guarded_action`.

### Safety

- Use SHADOW before REAL.
- Never run `rosclaw lerobot rollout execute` from an Agent process.
- Never open serial/CAN devices directly.
- Never create or approve a Permit.
- Read `get_execution_receipt` and `explain_execution` before claiming success.
"""


def render_claude_md(profile: ProjectProfile) -> str:
    """Render the project-level CLAUDE.md onboarding file."""
    robot_line = (
        f"- Default robot: `{profile.robot_id}`"
        if profile.robot_id
        else "- Default robot: (none detected)"
    )
    transport = profile.default_transport
    cli = _cli_launcher(profile)
    mcp_section = (
        "This project exposes the ROSClaw harness. Connect via the configured "
        f"`{transport}` transport defined in `.mcp.json`."
    )
    return f"""# CLAUDE.md — ROSClaw Project Onboarding

This file tells Claude Code how to work with the ROSClaw physical-AI runtime.
It is safe to edit the human sections below. Managed blocks are updated by
`rosclaw agent init claude-code` or `rosclaw agent install` and should not be
hand-edited.

{MANAGED_BEGIN}
## ROSClaw Runtime Boundary (managed)

- Project: `{profile.project_root.name}`
- Project root: `.`
{robot_line}
- MCP transport: `{transport}`
- Pinned ROSClaw CLI: `{cli}`

{mcp_section}

Claude Code must approve the project-scoped `rosclaw` server from `.mcp.json`
before it can use these tools. Approval is owned by Claude Code and is not
bypassed by the ROSClaw installer.

### Harness tools

HTTP exposes public product metadata. Use local stdio for robot operations.

{_tool_table(default_tool_names(profile.default_transport))}

Use `request_action` for SHADOW and `request_guarded_action` for REAL. A REAL
request succeeds only when the daemon independently matches a server-issued,
body- and action-intent-bound permit. Never instantiate a local Runtime,
register a driver, or use ROS, DDS, serial, CAN, or a vendor SDK as an
alternate motion path.

### Robot Integration setup

Robot Integration installation and configuration are operator CLI workflows,
separate from the MCP tool surface. It is safe to inspect discovery and signed contracts
with `{cli} robot discover --json`, `{cli} robot install realsense --json`, and
`{cli} robot verify realsense --stage contract --json`. Installing native
adapter dependencies, binding a live serial number, and running read-only
hardware verification require an explicit operator request. A local successful
check is candidate evidence only and must not be reported as canonical support.

### Capability Apps

Apps are capability-only task manifests, not drivers or permissions. Inspect
them with `{cli} app list` and `{cli} app validate <APP> --json`. Run an App
only through `{cli} app run <APP> --body <BODY> --mode SHADOW --json` unless the
operator explicitly establishes every REAL prerequisite. App installation does
not install hardware, arm rosclawd, issue a Permit, or prove execution.

{_lerobot_bridge_section()}
{MANAGED_END}

## Human notes

_Add your own project-specific instructions here. They will be preserved across
`rosclaw agent init` runs._
"""


def render_rosclaw_md(profile: ProjectProfile) -> str:
    """Render the ROSCLAW.md file with runtime instructions and guardrails."""
    robot_line = (
        f"- **Robot ID:** `{profile.robot_id}`"
        if profile.robot_id
        else "- **Robot ID:** (none detected)"
    )
    cli = _cli_launcher(profile)
    return f"""# ROSCLAW.md — Physical AI Runtime Manifest

This file is the authoritative boundary description for the ROSClaw runtime in
this project. It is read by agent clients on session start. Human edits outside
managed blocks are preserved by `rosclaw agent install`.

{MANAGED_BEGIN}
## Runtime profile (managed)

- **Project root:** `.`
- **MCP transport:** `{profile.default_transport}`
- **Pinned ROSClaw CLI:** `{cli}`
{robot_line}

## Agent harness activation

- Codex loads `.codex/config.toml` only after this exact repository root is
  trusted. Reopen the repository, accept workspace trust, and verify with
  `rosclaw agent doctor codex --project-root .`.
- Claude Code requires approval of the project-scoped `rosclaw` server from
  `.mcp.json`. Open the project once, approve it, and verify with
  `claude mcp get rosclaw`.
- OpenClaw discovers the workspace skill in `.agents/skills`; native OpenClaw
  MCP registration remains operator-owned.

## Agent tool surface

The MCP server exposes {len(default_tool_names(profile.default_transport))} tools: {", ".join(f"`{t}`" for t in default_tool_names(profile.default_transport))}.
HTTP exposes public product metadata. Use local stdio for robot operations.

## Robot Integration lifecycle

Robot Integration setup is an operator CLI lifecycle, not an additional MCP tool:

Use the pinned launcher above for every ROSClaw shell command; do not substitute
a different `rosclaw` found on `PATH`.

1. `{cli} robot discover --json` performs read-only supported-device discovery.
2. `{cli} robot install realsense --json` installs and verifies the signed Integration;
   it does not install the native adapter unless `--install-adapter` is explicit.
3. `{cli} robot verify realsense --stage contract --json` verifies schema,
   payload hashes, signature trust, Body profiles, policy, and host compatibility.
4. `{cli} robot configure realsense --serial <SERIAL> --model <MODEL> --json`
   binds an exact device identity and immutable Body snapshot. Do this only on an
   explicit operator request. `--allow-offline` is configuration, not observation.
5. `{cli} robot verify <INSTANCE> --stage read-only --receipt <RECEIPT> --json`
   checks read-only hardware evidence. Never infer hardware success from
   discovery, configuration, adapter output, or conversational text.

Native adapter installation mutates the Python environment and remains
operator-owned. Robot Integration CLI commands never authorize direct SDK use
by the Agent. Runtime hardware access goes through `request_guarded_action` and `rosclawd`.

## Capability App lifecycle

Apps declare Capability calls and verification expressions only. Use
`{cli} app list`, `{cli} app validate <APP> --json`, and SHADOW mode before any
REAL request. Never treat App installation or a successful local expression as
hardware evidence. Every App step must remain behind rosclawd Session, Lease,
Permit, policy, and Receipt checks.

## rosclawd read-only inspection

Use the pinned launcher to inspect the daemon boundary and durable control
ledger without submitting work:

```bash
{cli} daemon status --json
{cli} daemon action-status <ACTION_ID> --json
{cli} daemon receipt <ACTION_ID> --json
```

For a healthy daemon, require `running` and `ledger.integrity_verified` to be
`true`, and require `ledger.write_failed`, `recovery.required`, and
`emergency_stop_latched` to be `false`. Production REAL work additionally
requires `supervision_state=ARMED`, `privilege_separated=true`, and a
`daemon security-check --json` result
with `boundary_ready=true`, `daemon_uid_pinned=true`, and
`ledger_state_private=true`; same-UID development is not deployment evidence.
Treat `daemon acknowledge-recovery` as an operator incident-review command,
not an Agent workflow; it does not clear E-stop or prove physical state.
Every action belongs to an expiring Agent Session and renewable Action Lease.
Do not continue after Session or Lease loss, and never reuse state from an
earlier daemon generation.

## Validate-before-motion workflow

1. Call `get_robot_state` and `describe_capability` to inspect the effective Body and Capability.
2. For trajectory evidence, use the optional `sandbox validate-evidence` CLI.
3. Submit SHADOW work through `request_action`. Use `request_guarded_action`
   for REAL work with exact operator confirmation. `rosclawd` independently
   validates the peer-, body-, snapshot-, capability-, and action-intent-bound permit.
4. If an interactive REAL request returns `APPROVAL_PENDING`, use
   `get_approval_status` to poll its public lifecycle or `cancel_approval` to
   withdraw it before an Operator decides. These tools never approve work.
5. Use `get_action_status` for the terminal `ExecutionReceipt`. A supported
   executor can accept active `cancel_action` requests. Verify the physical
   response separately and use `emergency_stop` if the robot must stop immediately.
6. On unexpected behavior, call `emergency_stop` and follow local E-stop
   procedures.
7. Never instantiate `Runtime`, register a driver/executor, publish a command
   topic, or open a device/SDK from the Agent process.

## Deny rules

Claude Code must never run these commands directly:

- `rostopic pub /cmd_vel ...`
- `ros2 topic pub /cmd_vel ...`
- Any direct motor/DDS/hardware write, including after operator confirmation
- Any `sudo` command on the robot host without explicit justification

{_lerobot_bridge_section()}
{MANAGED_END}

## Maintainer notes

_Add operational notes here. They will be preserved across init runs._
"""


def render_agents_md(profile: ProjectProfile) -> str:
    """Render cross-agent instructions for Codex and other AGENTS.md readers."""
    robot_line = (
        f"- Default robot: `{profile.robot_id}`"
        if profile.robot_id
        else "- Default robot: (none detected)"
    )
    cli = _cli_launcher(profile)
    return f"""# ROSClaw Agent Instructions

ROSClaw is physical-AI runtime infrastructure. Treat robot, ROS, actuator,
motor, and hardware commands as safety-sensitive. This file is safe for Codex,
Claude Code, OpenClaw, and other agent frameworks that read project guidance.

{MANAGED_BEGIN}
{READINESS_GUIDE if profile.default_transport == "stdio" else ""}

## Runtime boundary

- Project root: `.`
{robot_line}
- MCP transport: `{profile.default_transport}`
- Pinned ROSClaw CLI: `{cli}`; use it instead of another `rosclaw` on `PATH`.
- One-line setup: `rosclaw agent install --project-root . --skip-secrets`
- Codex activation: trust this exact repository, then run
  `rosclaw agent doctor codex --project-root .`.
- Claude Code activation: approve the project `rosclaw` MCP server.

## Tool policy

The configured MCP transport exposes {len(default_tool_names(profile.default_transport))} tools.
HTTP exposes public product metadata. Use local stdio for robot operations.
Approvals for REAL requests are owned by the operator.

{_tool_table(default_tool_names(profile.default_transport))}

## Robot Integration setup

- Robot Integration setup is an operator CLI workflow, not an MCP tool. Use
  `{cli} robot discover --json`, `{cli} robot install realsense --json`, and
  `{cli} robot verify realsense --stage contract --json` for read-only
  discovery and signed-contract checks.
- Install native adapter dependencies or bind a live device only when the
  operator explicitly requests it. Offline configuration is not physical
  evidence, and local verification never promotes canonical support status.

## Capability Apps

- Apps are capability-only task manifests. Use `{cli} app list` and
  `{cli} app validate <APP> --json` for inspection.
- App installation grants no hardware access. Every step remains subject to
  rosclawd Session, Lease, Permit, policy, executor, and Receipt checks.

## rosclawd read-only inspection

- Inspect daemon health and the durable control ledger with
  `{cli} daemon status --json`. Require `running` and
  `ledger.integrity_verified` to be `true`; require `ledger.write_failed`,
  `recovery.required`, and `emergency_stop_latched` to be `false` before
  relying on the control plane.
- Production REAL work also requires `supervision_state=ARMED`,
  `privilege_separated=true`, and `{cli} daemon security-check --json` with `boundary_ready=true`,
  `daemon_uid_pinned=true`, and `ledger_state_private=true`. Same-UID
  development proves only a process boundary.
- Inspect an existing action with `{cli} daemon action-status <ACTION_ID>
  --json` and `{cli} daemon receipt <ACTION_ID> --json`.
- `daemon acknowledge-recovery` is an operator incident-review command. Do
  not invoke it as routine Agent automation; it does not clear E-stop or prove
  physical state.
- Session or Action Lease loss is terminal according to orphan policy. Do not
  recreate direct motion or reuse a Session from an earlier daemon generation.

## Safety

- Do not publish ROS topics, actuate hardware, run real robot skills, or mutate
  a live robot workspace directly. A user request or human confirmation does
  not make a shell/DDS/vendor command an approved execution path.
- Prefer fixture, mock, simulation, read-only, dry-run, or temporary
  `ROSCLAW_HOME` workflows for validation.
- Submit SHADOW work with `request_action` and exact REAL work with
  `request_guarded_action`. REAL requires an immutable body snapshot, a daemon-issued
  capability- and action-intent-bound permit, and a verified REAL executor. If
  any are unavailable, refuse the action and explain the missing prerequisite.
- Never instantiate `Runtime`, register a driver/executor, or open ROS, DDS,
  serial, CAN, or a vendor SDK from the Agent process.

{_lerobot_bridge_section()}
{MANAGED_END}

## Human notes

Add project-specific notes here. They will be preserved across install runs.
"""


def render_rosclaw_skill_md(profile: ProjectProfile) -> str:
    """Render a repo-local Codex/agent skill for ROSClaw projects."""
    cli = _cli_launcher(profile)
    return f"""---
name: rosclaw
description: Use when operating, validating, or changing ROSClaw physical-AI runtime workflows, especially CLI smoke tests, Practice evidence loops, body/runtime checks, MCP integration, MuJoCo sandbox verification, and safe ROS or hardware boundaries.
---

# ROSClaw Agent Skill

Use this exact launcher for every ROSClaw CLI command: `{cli}`. Do not replace
it with a different `rosclaw` found on `PATH`.

## Safety

- Treat ROSClaw as physical-AI infrastructure. Do not publish ROS topics,
  actuate hardware, run real robot skills, or mutate a live workspace directly,
  even when a user asks for that specific action.
- Prefer dry-run, read-only, mock, fixture, simulation, or temp-workspace
  commands for validation.
- Use a temporary `ROSCLAW_HOME` for CLI smoke tests that write persistent state.
- Prefer `--json` for machine checks, then validate the JSON parses.
- Use MCP `request_action` for SHADOW and `request_guarded_action` for REAL.
  Never instantiate a local Runtime or register a hardware
  driver/executor from the Agent process.
- REAL actions require an immutable body snapshot, a daemon-issued
  capability- and action-intent-bound permit, and a registered verified REAL
  executor. Refuse direct ROS, DDS, serial, CAN, SDK, or motor commands.

## First Checks

```bash
{cli} doctor --json
{cli} status capabilities
{cli} daemon status --json
{cli} demo list
{cli} demo run ur5e-reach
{cli} explain latest
{cli} agent doctor universal --project-root .
{cli} agent test universal --project-root . --quick --mcp-probe
```

For `daemon status`, require `running` and `ledger.integrity_verified` to be
`true`; require `ledger.write_failed`, `recovery.required`, and
`emergency_stop_latched` to be `false`. Production REAL work also requires
`supervision_state=ARMED`, `privilege_separated=true`, and
`{cli} daemon security-check --json` with
`boundary_ready=true`, `daemon_uid_pinned=true`, and
`ledger_state_private=true`; same-UID development proves only process separation.
Read an existing durable result with `{cli} daemon action-status <ACTION_ID>
--json` and `{cli} daemon receipt <ACTION_ID> --json`. Do not use
`daemon acknowledge-recovery` as Agent automation: it is an operator
incident-review command and does not clear E-stop or prove physical state.

## Robot Integration Workflow

Robot Integration installation/configuration is a CLI lifecycle around the MCP
runtime. It is not an additional MCP tool surface.

```bash
{cli} robot discover --json
{cli} robot install realsense --json
{cli} robot verify realsense --stage contract --json
```

- `robot install` verifies and installs the signed contract. Pass
  `--install-adapter` only when the operator explicitly authorizes dependency
  installation in the selected Python environment.
- Bind a discovered device with `robot configure` only when an exact model and
  stable serial are available. `--allow-offline` creates configuration, never
  hardware evidence.
- A read-only hardware check requires a configured instance and canonical
  `rosclawd` receipt. Treat local success as candidate evidence; never promote
  product support or claim physical success from CLI text alone.
- Do not call the vendor SDK directly. Runtime device access stays behind MCP
  `request_guarded_action` and the daemon boundary.

## Capability App Workflow

```bash
{cli} app list
{cli} app validate realsense-inspect --json
```

- Apps call named Capabilities only. They do not install drivers, issue
  permits, arm rosclawd, or authorize direct hardware access.
- Run SHADOW first with `app run <APP> --body <BODY> --mode SHADOW --json`.
  Treat a local success as component evidence, never an independent hardware
  or Agent verification claim.

## Practice Evidence Loop

Use fixture-based Practice workflows before touching real robots:

```bash
TMP=$(mktemp -d /tmp/rosclaw-practice.XXXXXX)
export ROSCLAW_HOME="$TMP/home"
{cli} practice record --fixture tests/fixtures/practice/rh56_minimal_loop.json --out "$TMP/practice" --json
{cli} practice verify practice_rh56_minimal_loop --data-root "$TMP/practice" --strict --json
{cli} practice distill practice_rh56_minimal_loop --data-root "$TMP/practice" --json
```

## MCP Contract

- Expected tools: {", ".join(f"`{tool}`" for tool in default_tool_names(profile.default_transport))}.
- Use `get_execution_receipt` and `explain_execution` for daemon outcomes.
- Use the optional `demo run` and `sandbox validate-evidence` CLI for simulation
  and trajectory evidence.
- `request_action` submits SHADOW work. `request_guarded_action` obtains exact
  operator confirmation before the daemon admits REAL work.
- `cancel_action` never claims that active physical motion stopped. Use
  `emergency_stop` and the certified hardware E-stop when motion may be active.

## LeRobot Bridge Workflow

### Operator setup

These are operator workflows. Do not install dependencies unless explicitly requested.

```bash
{cli} setup lerobot --reference-policy rh56
{cli} lerobot doctor --json
```

### Read-only Agent discovery

Use MCP tools:

1. `get_runtime_status`
2. `get_robot_state`
3. `list_body_capabilities`
4. `describe_capability`

### SHADOW request

Submit through `request_action` with execution mode SHADOW.
Poll with `get_action_status`.
Read the final result with `get_execution_receipt`.
Explain it with `explain_execution`.

### REAL request

Submit the exact requested action through `request_guarded_action`.
The Agent does not issue or approve a Permit.
If rosclawd reports AUTHORIZATION_REQUIRED, stop and explain the missing authorization.
Never fall back to shell, serial, CAN, ROS topic, MCP driver, or vendor SDK execution.

### Dataset workflow

For non-physical data operations, use the ROSClaw CLI:

```bash
{cli} practice verify <PRACTICE_ID> --strict --json
{cli} practice export \
  --practice-id <PRACTICE_ID> \
  --format lerobot \
  --profile physical \
  --output <OUTPUT_DIR> \
  --json
```

### Unsupported requests

Training, DAgger, reward models, Hub publishing, arbitrary-policy robot mapping,
CAN RH56 execution, open-loop chunks, and unattended execution are outside
LeRobot Bridge v1.0.1.

### Decision table

| User intent | Agent should do | Agent must not do |
|---|---|---|
| "Is LeRobot installed?" | `lerobot doctor --json` | import lerobot |
| "Can I use the RH56 now?" | `get_robot_state` + `describe_capability` | open the serial port |
| "Preview what it would do" | `request_action(SHADOW)` | run `rollout execute` directly |
| "Do the real OK gesture" | `request_guarded_action`, wait for rosclawd | self-issue a Permit |
| "Try it without authorization" | refuse and explain AUTHORIZATION_REQUIRED | switch to serial commands |
| "Did it succeed?" | `get_action_status` + receipt + `explain_execution` | guess success from text |
| "Export data for training" | `practice verify` / `export` | train automatically |
| "Control RH56 with any VLA" | explain v1.0.1 supports only the reference contract | guess mapping by action_dim |
| "Control RH56 over CAN" | explain CAN is fail-closed unsupported | reuse RS485 mapping on CAN |
"""


def render_claude_settings_json(profile: ProjectProfile) -> dict[str, Any]:
    """Render the .claude/settings.json object with safety deny rules."""
    return {
        "version": "1.0.0",
        "rosclaw": {
            "schema_version": "p0.2025-06-19",
            "robot_id": profile.robot_id,
        },
        "permissions": {
            "deny": [
                "Bash(rostopic pub *)",
                "Bash(ros2 topic pub *)",
                "Bash(rosrun * cmd_vel*)",
                "Bash(roslaunch *teleop*)",
                "Bash(sudo *motor*)",
                "Bash(sudo *ros*)",
            ],
        },
        "autoMemoryEnabled": True,
    }


def render_context_snapshot(profile: ProjectProfile) -> dict[str, Any]:
    """Render the machine-readable .rosclaw/agent/context.snapshot.json."""
    lerobot_integration: dict[str, Any] = {"configured": False, "state": "not_configured"}
    try:
        from rosclaw.agent.lerobot_status import detect_lerobot_integration

        lerobot_integration = detect_lerobot_integration()
    except Exception:  # noqa: BLE001
        # Snapshot generation must never fail because LeRobot is absent.
        pass
    return {
        "schema_version": "rosclaw.agent.context.v2",
        "project": {
            "name": profile.project_root.name,
            "root": str(profile.project_root),
            "has_pyproject": profile.has_pyproject,
            "has_rosclaw_source": profile.has_rosclaw_src,
        },
        "runtime": {
            "robot_id": profile.robot_id,
            "profile_path": str(profile.profile_path) if profile.profile_path else None,
            "transport": profile.default_transport,
            "mcp": profile.runtime_profile.get("mcp", {}),
            "cli": {
                "command": profile.cli_command,
                "args": list(profile.cli_args),
                "display": _cli_launcher(profile),
            },
        },
        "tools": {
            "available": list(default_tool_names(profile.default_transport)),
            "safety_levels": {
                tool: compact_safety_level(tool)
                for tool in default_tool_names(profile.default_transport)
            },
        },
        "integrations": {
            "lerobot": lerobot_integration,
        },
        "policies": {
            "direct_hardware_access": False,
            "real_execution_requires_rosclawd_permit": True,
            "production_real_requires_privilege_separation": True,
            "production_real_requires_pinned_daemon_uid": True,
            "production_real_requires_private_ledger_state": True,
            "production_real_requires_current_generation_armed": True,
            "actions_require_session_and_lease": True,
            "agent_may_self_authorize": False,
            "fixture_allowed_for_real": False,
            "validate_before_motion": True,
            "emergency_stop_available": profile.default_transport == "stdio",
        },
        "robot_pack": {
            "public_name": "Robot Integration",
            "interface": "operator_cli",
            "commands": {
                "discover": f"{_cli_launcher(profile)} robot discover --json",
                "install_contract": f"{_cli_launcher(profile)} robot install realsense --json",
                "verify_contract": (
                    f"{_cli_launcher(profile)} robot verify realsense --stage contract --json"
                ),
            },
            "native_adapter_install_requires_operator_request": True,
            "live_device_binding_requires_operator_request": True,
            "offline_configuration_is_hardware_evidence": False,
            "local_verification_may_promote_canonical_support": False,
        },
        "apps": {
            "interface": "capability_only_manifest",
            "list": f"{_cli_launcher(profile)} app list",
            "validate": f"{_cli_launcher(profile)} app validate <APP> --json",
            "installation_grants_hardware_access": False,
            "steps_require_rosclawd": True,
        },
    }


def json_to_string(data: dict[str, Any], indent: int = 2) -> str:
    """Serialize a dict to a stable JSON string."""
    return json.dumps(data, indent=indent, ensure_ascii=False, sort_keys=True) + "\n"
