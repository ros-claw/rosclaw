# ROSCLAW.md — Physical AI Runtime Manifest

This file is the authoritative boundary description for the ROSClaw runtime in
this project. It is read by Claude Code on every session start. Human edits
outside managed blocks are preserved by `rosclaw agent init claude-code`.

<!-- ROSCLAW-MANAGED-BEGIN -->
## Runtime profile (managed)

- **Project root:** `.`
- **MCP transport:** `stdio`
- **Pinned ROSClaw CLI:** `.venv/bin/python -m rosclaw.entrypoint`
- **Robot ID:** (none detected)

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

The MCP server exposes 14 tools: `get_runtime_status`, `get_robot_state`, `list_body_capabilities`, `describe_capability`, `query_memory`, `request_action`, `request_guarded_action`, `get_action_status`, `cancel_action`, `emergency_stop`, `get_execution_receipt`, `explain_execution`, `get_approval_status`, `cancel_approval`.
HTTP exposes public product metadata. Use local stdio for robot operations.

## Robot Integration lifecycle

Robot Integration setup is an operator CLI lifecycle, not an additional MCP tool:

Use the pinned launcher above for every ROSClaw shell command; do not substitute
a different `rosclaw` found on `PATH`.

1. `.venv/bin/python -m rosclaw.entrypoint robot discover --json` performs read-only supported-device discovery.
2. `.venv/bin/python -m rosclaw.entrypoint robot install realsense --json` installs and verifies the signed Integration;
   it does not install the native adapter unless `--install-adapter` is explicit.
3. `.venv/bin/python -m rosclaw.entrypoint robot verify realsense --stage contract --json` verifies schema,
   payload hashes, signature trust, Body profiles, policy, and host compatibility.
4. `.venv/bin/python -m rosclaw.entrypoint robot configure realsense --serial <SERIAL> --model <MODEL> --json`
   binds an exact device identity and immutable Body snapshot. Do this only on an
   explicit operator request. `--allow-offline` is configuration, not observation.
5. `.venv/bin/python -m rosclaw.entrypoint robot verify <INSTANCE> --stage read-only --receipt <RECEIPT> --json`
   checks read-only hardware evidence. Never infer hardware success from
   discovery, configuration, adapter output, or conversational text.

Native adapter installation mutates the Python environment and remains
operator-owned. Robot Integration CLI commands never authorize direct SDK use
by the Agent. Runtime hardware access goes through `request_guarded_action` and `rosclawd`.

## Capability App lifecycle

Apps declare Capability calls and verification expressions only. Use
`.venv/bin/python -m rosclaw.entrypoint app list`, `.venv/bin/python -m rosclaw.entrypoint app validate <APP> --json`, and SHADOW mode before any
REAL request. Never treat App installation or a successful local expression as
hardware evidence. Every App step must remain behind rosclawd Session, Lease,
Permit, policy, and Receipt checks.

## rosclawd read-only inspection

Use the pinned launcher to inspect the daemon boundary and durable control
ledger without submitting work:

```bash
.venv/bin/python -m rosclaw.entrypoint daemon status --json
.venv/bin/python -m rosclaw.entrypoint daemon action-status <ACTION_ID> --json
.venv/bin/python -m rosclaw.entrypoint daemon receipt <ACTION_ID> --json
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
4. On `APPROVAL_PENDING`, save `proposal.request_id` and `proposal.daemon_instance_id`.
   Pass them as `request_id` and `expected_daemon_instance_id` to `get_approval_status`
   or to `cancel_approval` before a decision. Never substitute a new instance ID.
   These tools never approve work.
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

## LeRobot Bridge v1.0.1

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

<!-- ROSCLAW-MANAGED-END -->

## Maintainer notes

_Add operational notes here. They will be preserved across init runs._

## ROS expert evidence boundary

Use `ros inspect-system`, `ros diagnose`, `ros resolve`, `ros context`, and `ros mission plan` for read-only engineering. Deep inspection requires the optional native probe; absent evidence is UNKNOWN. ROS graph interfaces and semantic readiness do not confer Body truth or physical authority. Coverage calculations from supplied traces remain NOT_VERIFIED without independent canonical daemon receipt bindings. See [ROS Expert Harness](docs/ROS_EXPERT_HARNESS.md).
