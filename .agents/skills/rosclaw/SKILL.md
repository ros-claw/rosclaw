---
name: rosclaw
description: Use when operating, validating, or changing ROSClaw physical-AI runtime workflows, especially CLI smoke tests, Practice evidence loops, body/runtime checks, MCP integration, MuJoCo sandbox verification, and safe ROS or hardware boundaries.
---

# ROSClaw Agent Skill

Use this exact launcher for every ROSClaw CLI command: `.venv/bin/python -m rosclaw.entrypoint`. Do not replace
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

## Capability First (Skill Runtime 2.0)

Before solving a system, robot, environment, device, perception, navigation
or manipulation task ad-hoc:

1. Use `list_body_capabilities` and `describe_capability` for robot tasks. For host skills use
   `.venv/bin/python -m rosclaw.entrypoint skill search "<intent>"`.
2. Prefer an applicable verified capability/skill over hand-rolled commands.
3. Use generic tools only when no capability exists, the capability is
   incompatible, or it failed after its recovery path.

Never guess skill names: state the goal ("帮我安装 ROS2") and let the
resolver pick the implementation. Host-domain skills execute only through
typed HostOps plans with plan-hash approval — never improvise
`sudo apt install ...` / `curl ... | bash` in a shell. When the sandboxed
shell refuses a host mutation, treat it as a signal to check the approved host skill catalog, not as a prompt to work around the sandbox.
Sudo authentication is a local-TTY operator step; never ask for, accept, or
log a sudo password.

## First Checks

```bash
.venv/bin/python -m rosclaw.entrypoint doctor --json
.venv/bin/python -m rosclaw.entrypoint status capabilities
.venv/bin/python -m rosclaw.entrypoint daemon status --json
.venv/bin/python -m rosclaw.entrypoint demo list
.venv/bin/python -m rosclaw.entrypoint demo run ur5e-reach
.venv/bin/python -m rosclaw.entrypoint explain latest
.venv/bin/python -m rosclaw.entrypoint agent doctor universal --project-root .
.venv/bin/python -m rosclaw.entrypoint agent test universal --project-root . --quick --mcp-probe
```

For `daemon status`, require `running` and `ledger.integrity_verified` to be
`true`; require `ledger.write_failed`, `recovery.required`, and
`emergency_stop_latched` to be `false`. Production REAL work also requires
`supervision_state=ARMED`, `privilege_separated=true`, and
`.venv/bin/python -m rosclaw.entrypoint daemon security-check --json` with
`boundary_ready=true`, `daemon_uid_pinned=true`, and
`ledger_state_private=true`; same-UID development proves only process separation.
Read an existing durable result with `.venv/bin/python -m rosclaw.entrypoint daemon action-status <ACTION_ID>
--json` and `.venv/bin/python -m rosclaw.entrypoint daemon receipt <ACTION_ID> --json`. Do not use
`daemon acknowledge-recovery` as Agent automation: it is an operator
incident-review command and does not clear E-stop or prove physical state.

## Robot Integration Workflow

Robot Integration installation/configuration is a CLI lifecycle around the MCP
runtime. It is not an additional MCP tool surface.

```bash
.venv/bin/python -m rosclaw.entrypoint robot discover --json
.venv/bin/python -m rosclaw.entrypoint robot install realsense --json
.venv/bin/python -m rosclaw.entrypoint robot verify realsense --stage contract --json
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
.venv/bin/python -m rosclaw.entrypoint app list
.venv/bin/python -m rosclaw.entrypoint app validate realsense-inspect --json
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
.venv/bin/python -m rosclaw.entrypoint practice record --fixture tests/fixtures/practice/rh56_minimal_loop.json --out "$TMP/practice" --json
.venv/bin/python -m rosclaw.entrypoint practice verify practice_rh56_minimal_loop --data-root "$TMP/practice" --strict --json
.venv/bin/python -m rosclaw.entrypoint practice distill practice_rh56_minimal_loop --data-root "$TMP/practice" --json
```

## MCP Contract

- Expected tools: `get_runtime_status`, `get_robot_state`, `list_body_capabilities`, `describe_capability`, `query_memory`, `request_action`, `request_guarded_action`, `get_action_status`, `cancel_action`, `emergency_stop`, `get_execution_receipt`, `explain_execution`, `get_approval_status`, `cancel_approval`.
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
.venv/bin/python -m rosclaw.entrypoint setup lerobot --reference-policy rh56
.venv/bin/python -m rosclaw.entrypoint lerobot doctor --json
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
.venv/bin/python -m rosclaw.entrypoint practice verify <PRACTICE_ID> --strict --json
.venv/bin/python -m rosclaw.entrypoint practice export   --practice-id <PRACTICE_ID>   --format lerobot   --profile physical   --output <OUTPUT_DIR>   --json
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
