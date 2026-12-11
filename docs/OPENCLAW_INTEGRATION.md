# OpenClaw Integration

ROSClaw integrates with OpenClaw in two distinct ways:

1. a workspace skill teaches the Agent the ROSClaw safety and evidence workflow;
2. OpenClaw's operator-owned MCP registry exposes the bounded ROSClaw tool
   surface to OpenClaw-managed runs.

The project installer creates the workspace files. It deliberately does not
edit the user's global OpenClaw configuration.

## Safety Boundary

The local harness exposes robot state, capability contracts, guarded action,
and execution evidence. Submit SHADOW work with `request_action`. Use
`request_guarded_action` to request one exact REAL action with independent
operator confirmation. The daemon checks the body snapshot, capability,
permit, safety policy, and executor before dispatch.

Migrate existing `rosclaw-ur5-mcp` configurations to `rosclaw mcp serve`
with an operator-configured `rosclawd` and Robot Pack.

## 1. Install ROSClaw Into an OpenClaw Workspace

Run this from the OpenClaw workspace:

```bash
rosclaw agent install openclaw --project-root . --skip-secrets
```

This writes:

- `.agents/skills/rosclaw/SKILL.md`, which OpenClaw discovers as a workspace
  skill;
- `ROSCLAW.md` and `AGENTS.md`, which state the runtime and deny boundaries;
- `.rosclaw/agent/context.snapshot.json`, which records the advertised tools
  and safety levels;
- cross-agent Codex and Claude Code files for the same project.

Start a new OpenClaw session after installation so the workspace skill is
included in the session's skill snapshot.

Validate the generated project files and the ROSClaw stdio server:

```bash
rosclaw agent doctor openclaw --project-root .
rosclaw agent test openclaw --project-root . --quick --mcp-probe
```

The second command checks the configured MCP catalog and readiness. Run
`rosclaw demo run ur5e-reach` separately to verify the optional simulation
installation.

## 2. Register the Native MCP Server

OpenClaw stores outbound MCP servers in its global operator configuration.
Review the command and run it explicitly from the intended workspace:

```bash
openclaw mcp add rosclaw \
  --command rosclaw \
  --arg mcp \
  --arg serve \
  --arg=--project \
  --arg "$PWD" \
  --arg=--log-level \
  --arg ERROR \
  --cwd "$PWD" \
  --env ROSCLAW_AGENT_CLIENT=openclaw \
  --env ROSCLAW_MCP_AUDIT=1 \
  --timeout 300 \
  --include \
  'get_robot_state,list_body_capabilities,describe_capability,query_memory,request_action,request_guarded_action,get_action_status,cancel_action,emergency_stop,get_execution_receipt,explain_execution,get_approval_status,cancel_approval'
openclaw mcp doctor rosclaw --probe
```

`openclaw mcp doctor rosclaw --probe` must report a live server with exactly
the harness tools listed above. If it reports more tools, remove the server and
investigate before giving it to an Agent:

```bash
openclaw mcp unset rosclaw
```

The project installer does not run these global commands because it cannot
know which OpenClaw agent, workspace, or security policy should own the server.

## 3. Agent Evidence Workflow

Ask the OpenClaw agent to use the local daemon-backed MCP tools.

1. Call `get_robot_state` and `list_body_capabilities`.
2. Use `describe_capability` to inspect the exact action contract.
3. Submit SHADOW work with `request_action`.
4. Keep the action ID and use `get_action_status` until a terminal result is recorded.
5. Use `get_execution_receipt` and `explain_execution` with that ID.

Use the receipt's execution mode, terminal state, and verification fields
to judge the result.

## Tool Boundary

| Category | Tools | Meaning |
|---|---|---|
| Body context | `get_robot_state`, `list_body_capabilities`, `describe_capability` | Inspect current state and action contracts |
| Emergency | `emergency_stop` | Request daemon E-Stop and inspect physical-stop evidence |
| Guarded control | `request_action`, `request_guarded_action`, `get_action_status`, `cancel_action` | Use rosclawd with operator authorization for REAL |
| Approval status | `get_approval_status`, `cancel_approval` | Read or withdraw owned pending approvals |
| Physical history | `query_memory` | Read physical memory by exact evidence reference in the configured scope |
| Execution evidence | `get_execution_receipt`, `explain_execution` | Read the outcome of an owned action |

OpenClaw's MCP registry and skill behavior can change between releases. Check
the current OpenClaw MCP and Skills documentation before automating global
installation.

## Current Verification Status

- The workspace skill and ROSClaw MCP protocol probe are covered by automated
  tests.
- The full product evidence workflow and daemon authorization block have been
  exercised through separate, developer-observed local Codex CLI processes.
- OpenClaw native registry configuration is documented but has not been
  independently verified in this repository's CI because OpenClaw is not a
  test dependency.
- Real actuation through OpenClaw remains unverified.
