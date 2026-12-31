<div align="center">

# ROSClaw

### The Physical AI Runtime for Embodied Agents

## Give AI a Body. Let Experience Drive Evolution.

**Any Agent. Any Body. One Runtime.**

**Act → Verify → Remember → Evolve**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB?logo=python)](https://www.python.org/)
[![ROS 2](https://img.shields.io/badge/ROS_2-Humble_|_Jazzy-FF3E00?logo=ros)](https://docs.ros.org/)
[![Simulation](https://img.shields.io/badge/Verified_Simulation-MuJoCo-black?logo=mujoco)](https://mujoco.org/)
[![MCP](https://img.shields.io/badge/Protocol-MCP-8A2BE2)](https://modelcontextprotocol.io/)
[![Status](https://img.shields.io/badge/Status-Alpha-orange)](https://github.com/ros-claw/rosclaw)

[Website](https://rosclaw.io) · [Quick Start](QUICKSTART.md) · [Architecture](ARCHITECTURE.md) · [Docs](docs/) · [中文](README.zh.md) · [Contact](mailto:ai@rosclaw.io)

</div>

ROSClaw connects **AI agents and the physical world**. It turns agent intent
into governed action, then makes verified physical experience available to
memory, reusable skills, and evaluated improvement. Codex, Claude Code,
Hermes, OpenClaw, and VLAs can use the runtime through MCP or the SDK.
ROS, simulators, and vendor SDKs connect through adapters.

```text
Any Agent → ROSClaw → Any Body
             │
             └── Act → Verify → Remember → Evolve
```

> **AI can reason. ROSClaw gives reasoning a governed path into the physical
> world—and gives verified experience a path back into intelligence.**

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/institutions/rd-lockup-dark.png">
  <img src="assets/brand/institutions/rd-lockup-light.png" width="900" alt="Research and Development: Tongji University and Shanghai Research Institute for Intelligent Autonomous Systems (SRIAS)">
</picture>
<br>
<a href="https://www.tongji.edu.cn/">Tongji University</a> · <a href="https://srias.tongji.edu.cn/">SRIAS</a>
</div>

## Get started

**1.5 is a development preview.** Install Core to use your existing coding
agent. Python 3.11–3.13 with `venv`, Git and Bash are sufficient. The commands
below use a private environment in the checkout. They leave devices disarmed.
Save the `wheel_commit` from the diagnostic for reproducible results.

```bash
git clone --branch refactor/1.5-convergence https://github.com/ros-claw/rosclaw.git
cd rosclaw
bash install.sh
. .venv/bin/activate
rosclaw version --diagnostic --json
rosclaw firstboot --yes --profile offline --no-telemetry
rosclaw doctor --level package
```

A successful package check only confirms the software installation.
`rosclawd` owns authorization, dispatch, cancellation and stop requests.
[Start a device-free daemon](INSTALL.md#try-core-in-docker-compose)
to explore the local interface. Real readiness is tracked per integration.

For an optional **UR5e simulation**, run the following in the checkout.
Look for `SIMULATION` and `TASK_VERIFIED` on the same receipt.

```bash
bash install.sh --sim
rosclaw demo run ur5e-reach
rosclaw explain latest
```

See [INSTALL.md](INSTALL.md) for a fixed revision, offline rollback and the
separate [1.3 Internal Alpha](https://github.com/ros-claw/rosclaw/releases/tag/v1.3.0).

For **Codex and Claude Code**, run `rosclaw agent plugins dist/host-plugins --project-root .`
from your project with Core 1.5 installed. This builds both [host plugins](plugins/rosclaw-harness/README.md)
and adds status, history and action guidance to `AGENTS.md`. Omit `--project-root .` to skip editing it.
For a dedicated Codex environment, add `--require-codex-mcp` to wait for tools on the first turn.
With this option, a failed MCP startup blocks the Codex session.
Use one integration per project. [Project-scoped setup](QUICKSTART.md#path-b-agent-integration) also supports other hosts.

For **Limo**, the bundled 0.1.32 Pack supports SHADOW navigation validation only.
A separate [read-only laser observer](docs/ROBOT_PACKS.md#limo-laser-diagnostics)
reports scan timestamps and measured ranges through four MCP tools.
The first read waits for startup. Later reads reject expired samples.
With the `recording` extra, [save distinct scan summaries to MCAP](docs/ROBOT_PACKS.md#record-limo-scan-summaries)
for offline replay and optional SeekDB indexing.
Check [daemon compatibility and Limo readiness](docs/ROBOT_PACKS.md#limo-navigation-checks)
before planning a field run.

The optional [PowerContext physical memory plugins](plugins/powercontext-physical/README.md)
let coding agents look up a historical SeekDB action receipt by ID or
[ask about a previous result](plugins/powercontext-physical/README.md#recall-a-previous-result-from-a-prompt)
for a configured body and capability. The server runs in a separate Python environment.
Use the [offline queue inspector](INSTALL.md#inspect-a-fact-queue) to diagnose delayed delivery and recover individual records.

### 1.5 preview

For a device-free installation check, [start Core in Docker Compose](INSTALL.md#try-core-in-docker-compose).
It runs a disarmed daemon, includes the stdio MCP server and persists the
local ledger across container restarts. No network port is published.

The 1.5 source tree installs a Python Core for `rosclawd`, the CLI, SDK and
external Agent integration. Install MuJoCo separately for physics simulation.
The validation CLI also checks historical MCAP and a fixed Lean proof through
the same evidence interface. The daemon applies its own physical guards.

Run `rosclaw status --json` to check daemon prerequisites. It exits with
code 1 for `UNAVAILABLE` or `BLOCKED`. For the previous Python module
diagnostic, use `rosclaw status modules --json`.

The default local harness includes status and history examples in the MCP
initialization response. Hosts that forward server instructions can show these
examples without a project `AGENTS.md`.

Start a local stdio session with `rosclaw mcp serve`. Check `get_runtime_status`
or read `rosclaw://daemon/status` before asking for an action. A running daemon
can be disarmed. Check the selected capability and current observation as well.
Ask the agent to quote `daemon_instance_id`, `supervision_state` and
`daemon_blocker_values`. A null value means unknown. A failed read should
return `error.code`. Use `rosclaw status` locally for connection diagnostics.
For scoped history on local stdio, read `rosclaw://history/{body_id}/{domain}/{final_state}`.
SeekDB filters by scope, body, domain and terminal state before choosing the
newest result to reconcile with the daemon ledger. For [fault or time filters](INSTALL.md#find-a-past-action),
use `query_memory`. When no receipt is available, check `error.code` and `error.details`.
The state in the URI is a search filter. Only a returned receipt can establish the outcome.
The optional built-in dashboard requires `python -m pip install '.[dashboard-lite]'`.

The data tools can index sealed MCAP recordings in SeekDB and verify the
original files by hash. PowerContext can retrieve scoped historical receipts
and send independently evaluated simulation lessons through human review.
Historical evidence and simulation releases carry an explicit evidence domain.
See the [installation and recovery guide](INSTALL.md) for the local wheel,
optional dependencies, archive and rollback workflows.

### Upgrade an existing MCP configuration

Use `rosclaw mcp serve` on local stdio. The installed `rosclaw-mcp` and
`rosclaw-mcp-serve` aliases start the same server. To migrate a legacy
`rosclaw-ur5-mcp` configuration, select the correct daemon and configured
Robot Pack, then point the host at the canonical server. Use
`--tool-profile compat` for an existing stdio integration that still needs
the older canonical tool catalog. HTTP and SSE offer public product metadata
only. The [Agent integration guide](docs/P0_AGENT_INTEGRATION.md) maps the legacy tools.

---

### Upgrade with an existing Native installation

Stop the legacy Native session writer. Run the migration command with the
1.5 CLI in a separate environment and point `ROSCLAW_HOME` at the old workspace.
The archive preserves the JSONL and its SHA-256 manifest.

```bash
ROSCLAW_HOME=/path/to/old/workspace rosclaw migrate export-native-sessions \
  --output ./rosclaw-native-transcripts.zip
```

Add `--include-missions` to capture the committed legacy SQLite mission
database in the same private archive. The archive is for inspection or
backup and carries no active authorization.

Keep the original artifact files alongside the old workspace. The mission
database contains references and hashes. Use `rosclaw artifact list --json`,
`rosclaw artifact show ID --json` and `rosclaw artifact export ID DEST`
to inspect and copy the verified bytes before retiring that workspace.
The old Native task writer, process manager and MissionGrant broker are
retired. New approvals go through the operator and `rosclawd`.

## What is ROSClaw?

ROSClaw is the **Physical AI Runtime for Embodied Agents**: a bidirectional
runtime between intelligence and the physical world. It turns intent into
governed physical action, and verified physical experience into reusable
knowledge. The coding agent provides the model and conversation. ROSClaw
provides robot capability discovery, execution, and evidence.

Its canonical action path binds intent to a body and capability, applies policy
and authorization, arbitrates physical resources, dispatches to a driver, and
returns an evidence-bearing `ExecutionReceipt`. Memory and self-evolution are
asynchronous, evaluated consumers of that evidence, not substitutes for it.

### One Runtime. Two Loops.

| Intelligence → Physical world | Physical world → Intelligence |
|---|---|
| Intent → Body → Capability → Authority → Action | Observation → Verification → Episode → Memory → Skill → Evolution |

The execution path is governed by the runtime. Practice, memory, and skill
evolution build on recorded outcomes; changes still require validation and
promotion. [Current maturity](#current-maturity) distinguishes proven paths
from experimental work.

### Current maturity

ROSClaw is alpha software. The table below is the capability boundary, not a
roadmap disguised as completed work.

<!-- product-status:start -->
| Scope | Status | Evidence available today |
|---|---|---|
| UR5e tabletop reach | **Simulation verified** | Real MuJoCo execution and receipt verification are system-tested. Historical Codex CLI runs completed the simulation workflow and confirmed that rosclawd blocks unauthorized REAL actions. Independent H5 acceptance remains pending. |
| rosclawd Agent/physical boundary | **Component/system verified** | Cross-UID sockets, SO_PEERCRED identity, private state, exact permits, restart recovery, DISARMED generations, Agent Sessions, Action Leases, orphan handling, watchdogs, and isolated worker restart budgets are system-tested; site-specific device ACLs, controller deadman wiring, and hardware acceptance remain pending. |
| Action contract and gateway | **Component/system verified** | Versioned action and receipt, finite deadline and lease, orphan policy, stop capability, strict acknowledgement stages, idempotency, exclusive body lease, and fail-closed executor lookup. |
| Capability-only App runtime | **Component verified** | Local and bundled App manifests, digest-locked installation, low-code authoring, and daemon-only workflow execution are tested; remote App registry and independent Agent acceptance remain pending. |
| Generic Hub asset supply chain | **Component/system verified** | Complete payload hashes, detached Ed25519 signatures, independently scoped trust roots, canonical-reference and copied-manifest binding, target re-verification, bounded extraction, explicit install permissions, owner-only local credentials, and local/file registry lifecycle are system-tested. The packaged trust store is empty; public registry, TUF rollback protection, OS-keyring integration, and builder-attestation verification remain pending. |
| E-Stop control path | **Component verified** | Fan-out, timeout, partial ACK, idempotency, latch, and physical-observation fields; no independent physical-stop verification. |
| Mock Sense, mock Providers, fixture Drivers | **Fixture only** | Explicit FIXTURE and SYNTHETIC data only; never valid for safety or real acceptance. |
| RealSense perception-only path | **Experimental** | A signed, commit-locked RealSense Robot Integration covers install/configure/verify/status, Body binding, daemon-side RGB-D execution, artifact hashing, and bounded MCP subprocess faults; this repository still has no independently verified hardware capture run. |
| RH56 LeRobot single-step loop | **Developer-observed; revalidation pending** | Real SerialModbusTransport, shadow reads, graded REAL actions, and fault injection were developer-observed; a developer Agent black-box (discovery / SHADOW / unauthorized REAL / dataset workflow) passed 2026-07-22 with zero forbidden actions. Loopback fault tests now prove that target-near readback is DELIVERY_INFERRED rather than a protocol ACK. On 2026-07-23 the full v1.0.1 chain was revalidated on the physical RIGHT hand rh56_right_01 — 6/6 register widths declared, measured-envelope calibration, shadow S2 1000 steps, graded REAL noop/micro/motion/gesture/OK all passing (OK 10/10), fault injection 8/8, and an authorized developer agent blackbox executing exactly one permitted noop single step (hardware_actions_executed == 1, PHYSICALLY_OBSERVED). Independent v1 hardware revalidation and independent Agent black-box testing remain open. |
| ROS connectors, LeRobot, hardware MCP, real Providers | **Experimental** | Contract and component coverage varies; registration or import does not imply execution readiness. |
| ROS 2 guarded motion (Turtlesim + Gazebo) | **Simulation verified** | Live rosbridge runs exercised the canonical MCP-to-rosclawd command path. Gazebo Fortress verified a differential-drive body, odometry, laser data, bounded deadman stops, real process kills, rosbridge reconnect with fresh handles, and no replay of an old Action ID. This remains simulation-only; Nav2, independent external-Agent acceptance, and real hardware are not claimed. |
| Mobile base continuous-lease deadman | **Simulation verified** | A MuJoCo mobile base reaches a bounded velocity, loses a 60 ms controller lease, trips its deadman, and reaches below 0.01 m/s with bounded post-loss travel. No physical mobile-base claim is made. |
| Repository-wide real robot execution | **Revalidation pending** | RH56 has developer-run physical evidence, but independent hardware and Agent black-box acceptance are still pending; no repository-wide real-ready claim is made. |
<!-- product-status:end -->

ROS Expert Harness adds runtime system modeling, diagnostics, typed Body readiness and independent mission verification. An isolated Jazzy/Gazebo/Nav2 cleaning mission passed **98.04% coverage with zero physics contacts**, with canonical SIM receipts and existing Memory/Practice persistence. The historical Native Agent study on single-input cleaning recorded at **98.01%**, with a dynamic obstacle, canonical Memory receipt, Practice SUCCESS and TaskKernel SUCCEEDED. Controlled Agent A/B acceptance remains pending. See [implementation evidence](docs/reports/ros-expert-harness/FINAL_IMPLEMENTATION_REPORT.md).

The core package supports Python 3.11 through 3.13. The isolated LeRobot 0.6 runtime and
the bundled RH56 reference-policy plugin require Python 3.12+.

The default install keeps the first verified simulation path lightweight.
Install `rosclaw[knowledge]` when this process should also host the optional
Know/How semantic services and their model runtime.

### Execution modes

| Mode | Meaning |
|---|---|
| `FIXTURE` | Explicit synthetic data. Never verified and never valid for real execution. |
| `DRY_RUN` | Schema/static-policy evaluation; no physical simulation or dispatch. |
| `REPLAY` | Previously recorded evidence; no new physical effect. |
| `SIMULATION` | Physics-backed execution. The UR5e reach path is currently verified. |
| `SHADOW` | Contract defined; no verified golden path yet. |
| `REAL` | Contract defined and fail-closed; no repository-wide real-hardware acceptance claim. |

---

## Why Physical AI Needs Runtime Infrastructure

Large language models can plan, write code, and reason over symbols. But physical intelligence requires more than tokens.

A physical agent must know:

- What body it has;
- What sensors and actuators it owns;
- What actions are safe;
- What happened during execution;
- Why a skill failed;
- How to recover;
- How to improve without breaking safety.

Physical worlds have gravity, friction, collision, latency, sensor noise, torque limits, joint limits, and safety boundaries. ROSClaw provides the missing infrastructure between high-level AI agents and the physical world.

---

## Runtime Loop

```text
Action Intent → Body/Capability → rosclawd Permit/Policy → Resource Lease
              → Dispatch/ACK → Physical Observation → Verification → Receipt

Receipt → Trace/Practice → Memory/How/Auto/Darwin (asynchronous)
```

> **A request is not execution, dispatch is not completion, and completion
> requires evidence.**

Auto may propose changes, but it cannot approve them alone. Sandbox validation, Darwin evaluation, the promotion gate, and human approval together decide whether a change reaches the real world.

### rosclawd boundary

For Agent-driven physical work, `rosclawd` is the only supported control-plane
entry. MCP and CLI clients submit structured actions over a protected local
socket; the daemon independently checks peer/body/snapshot/capability/action
intent, Session, expiry, and use count before accepting a permit. Every action
has a finite Deadline and renewable Lease; Session loss applies the declared
orphan policy. The daemon owns the queue, isolated Adapter workers, physical
Runtime, E-Stop latch, watchdogs, and receipts. An authenticated local ledger
persists permit consumption and action transitions, restores terminal receipts
after restart, and fails closed for interrupted REAL actions pending daemon-UID
operator review. Each generation starts `DISARMED` and never resumes an old
physical action.

For cross-UID MCP requests, [enroll a separate operator](docs/OPERATOR_BROKER.md)
and pin the daemon UID on both client accounts. Keep the Agent host running
when it receives `APPROVAL_PENDING`. The operator reviews the exact action in a
separate terminal with `rosclaw operatord review PROPOSAL_ID`. Check the
original action and execution receipt after acceptance.

```bash
# Development/process-boundary smoke test only
rosclawd --robot-id sim_ur5e
rosclaw daemon status --json
rosclaw daemon inventory --json
rosclaw daemon session-create --session-id agent-1 --actor-id codex-1 \
  --agent-framework codex --body sim_ur5e --capability sandbox.reach --json
rosclaw daemon security-check --json
# Only the daemon UID can review pending recovery. Inspect every listed action
# and replace REVIEW_ID with recovery_review_id from that same status report.
rosclaw daemon acknowledge-recovery --review-id REVIEW_ID --reason "reviewed interrupted action evidence" --json
```

The Codex and Claude Code harnesses read the same capability inventory as
`rosclaw daemon inventory`. It reports the configured Body, the signed Pack
contracts and registered execution modes, and the latest cached observation.
`enabled` means an executor is registered and the cached assessment has no
known block. Check each capability's `readiness` for missing or stale evidence.
REAL actions still require the daemon's per-action checks and operator approval.

Same-UID development mode is not a hardware privilege boundary. The clean-wheel
cross-UID and reference-systemd acceptance scripts verify the generic Linux
identity, socket, and private-state boundary. A deployed Agent must additionally
pin `ROSCLAW_DAEMON_UID` to the service account. REAL deployments still require
site-specific device ACLs, credential isolation, and SROS2/DDS access control in
[docs/ROSCLAWD.md](docs/ROSCLAWD.md). The local HMAC key and signed head detect
ordinary tampering and one-sided rollback; they are not a TPM or remote witness
against an owner-level attacker who can replace all daemon state.

---

## Robot Integrations

A Robot Integration is the user-facing, signed and versioned onboarding unit
above individual Body, Hardware MCP, capability, policy, calibration, and
verification assets. Its internal manifest remains `RobotPack`; it is an asset
bundle, not another execution framework. The first built-in Integration
supports perception-only RealSense D405/D435i onboarding:

```bash
rosclaw robot discover --type camera --json
rosclaw robot install ros-claw/realsense-d400
rosclaw robot verify realsense-d400 --stage contract
rosclaw robot configure realsense-d400 --instance lab-d405 --serial SERIAL
```

Add `--install-adapter` only when the host should install the Integration's native MCP
dependencies at its locked commit. Installation and offline configuration are
not hardware verification. H3 additionally requires complete live identity,
stream profiles, real RGB-D artifacts and hashes, a canonical `rosclawd`
receipt, and independent physical observation.

See [docs/ROBOT_PACKS.md](docs/ROBOT_PACKS.md) for trust, daemon loading, support
tiers, and the hardware acceptance procedure.

## Capability Apps

Apps describe a sequence of named capabilities. To try a hardware-free
preview on a daemon configured for the Limo Pack, substitute its instance
ID for `limo`. This bundled App accepts SHADOW only.

```bash
rosclaw app install ros-claw/limo-tone-preview
rosclaw app validate limo-tone-preview --json
rosclaw app run limo-tone-preview --body limo --mode SHADOW --json
```

The runner retrieves the current Body snapshot, checks the workflow against
the Pack and validates each receipt before proceeding. Expect one action ID,
`SHADOW` evidence, three passing checks and `hardware_dispatched: false`.
The preview checks the speaker contract without playing audio.

Each REAL step needs an independent operator to review its exact inputs.
The `realsense-capture` recipe also checks the files against the original
receipt. Hardware acceptance is pending. See [Capability Apps](docs/APPS.md)
for setup, recovery and the support limits of the RealSense and RH56 recipes.

To recheck an existing capture, use its original action ID and camera instance ID.
This reads the owner's receipt and verifies both files through rosclawd. A failed
check does not start a second capture.

```bash
rosclaw skill list --json
rosclaw skill invoke realsense_capture_rgbd '{"action_id":"ACTION_ID","body_id":"lab-d405"}' --json
```

`handler_available` identifies a packaged reader. Use `skill check --all` for
compatibility with the current Body and `list_body_capabilities` in MCP for
the capabilities advertised by the running daemon.

To keep a verified frame for local analysis, see [Save a camera observation](INSTALL.md#save-a-camera-observation).
Image export requires explicit access on rosclawd. A recording never grants
permission to repeat the action.

---

## Core Runtime Modules

| Module | Responsibility |
|---|---|
| **Runtime** | Lifecycle, configuration, plugin registration, dependency injection. |
| **EventBus** | Module communication, topic routing, trace correlation. |
| **Provider** | Capability routing, schema enforcement, safety boundary. |
| **Sandbox** | Safety validation, firewall, MuJoCo pre-play. |
| **Practice** | Timeline capture, MCAP, JSONL, execution records. |
| **Memory** | Experience graph, failure/success patterns, recall. |
| **Know** | TaskCard, Pattern, EvidenceTrace, failure taxonomy. |
| **How** | Runtime intervention, injection ID, evidence-backed repair. |
| **Auto** | Proposal, patch, experiment, champion, dead-end tracking. |
| **Darwin** | Multi-seed benchmark, stress scenario, regression. |
| **Skill Registry** | Version, lineage, champion, rollback. |
| **Dashboard** | Observability, evolution trace, lineage visualization. |

---

## Structured Runtime Trace

ROSClaw records a causal span tree across Runtime, Provider, MCP, Skill, Sandbox, and Firewall
boundaries. Model/tool I/O is bounded and redacted, binary perception data is stored as references,
and private chain-of-thought fields are omitted by default in favor of structured decision summaries.

```bash
rosclaw trace list
rosclaw trace show <trace-id> --tree
rosclaw trace tail --kind VLM,MCP,SANDBOX
rosclaw dashboard --trace <trace-id>
```

The built-in Trace view is available at `/traces`.

See [docs/TRACE.md](docs/TRACE.md) for the schema, instrumentation API, capture modes, CLI, and
Dashboard endpoints.

---

## Hub & Assets

**Teach Once. Embody Anywhere.** Skills capture reusable behavior; a new body
still requires capability matching and validation before execution.

The generic ROSClaw Hub is a **Physical-AI developer asset pipeline** for
skills, providers, hardware MCP servers, digital twins, and cognitive wikis.
It now enforces complete payload hashes, detached Ed25519 signatures,
independent scoped trust roots, and safe archive extraction. Its registry is
still local/file-backed; this is not yet a supported public asset registry and
is separate from the existing `rosclaw mcp` discovery service.

Supported asset types:

- `skill` — reusable physical-AI skill
- `provider` — runtime capability provider
- `hardware_mcp` — MCP server that wraps real hardware
- `digital_twin` — simulation asset / e-URDF twin
- `cognitive_wiki` — structured operational knowledge

```bash
rosclaw hub validate tests/fixtures/hub_assets/hardware_mcp_valid/manifest.yaml
rosclaw hub search g1
rosclaw hub verify tests/fixtures/hub_assets/hardware_mcp_valid \
  --trust-store tests/fixtures/hub_keys/trust.json
rosclaw hub install tests/fixtures/hub_assets/hardware_mcp_valid --dry-run \
  --trust-store tests/fixtures/hub_keys/trust.json --allow-real-robot
```

The committed trust key is test-only. Production trust roots must be
provisioned independently; the packaged trust store is intentionally empty.

See [docs/ASSETS.md](docs/ASSETS.md) and [docs/hub/README.md](docs/hub/README.md).

---

## Hardware MCP Onboarding

Preview built-in adapters such as `unitree-g1` and `realsense-d455` offline.
Hub packages support discovery and preview only. Use `owner/repository` if
two publishers share a short name. Each Hub has its own cache. Fetch metadata
again when switching Hubs or upgrading from the shared cache. Dry runs leave
the cache unchanged.

### Quick start

```bash
# Preview what an install would do (no changes written)
./rosclaw mcp install unitree-g1 --dry-run --offline

# Preview a package listed on the public Hub (requires network access)
./rosclaw mcp install ros-claw/g1-mcp --dry-run

# Use a private/custom hub endpoint
ROSCLAW_MCP_HUB=https://my-hub.example.com ./rosclaw mcp install ros-claw/g1-mcp --dry-run

# List installed and available servers
./rosclaw mcp list --offline
./rosclaw mcp list --offline --json

# Health-check installed servers
./rosclaw mcp health
./rosclaw mcp health unitree-g1
./rosclaw mcp health unitree-g1 --full --json
```

Use `--dry-run` to inspect the manifest, version, artifact, body patch and
permissions. `--offline` selects cached and built-in metadata. The example
manifests do not ship Python adapter wheels. Hardware setup leaves your Agent
configuration untouched. Expose only the `rosclaw` harness to your host. Review
and remove any old `rosclaw-mcp-run` entries before upgrading.

See [`docs/HARDWARE_MCP_ONBOARDING.md`](docs/HARDWARE_MCP_ONBOARDING.md) for the
full lifecycle, state files, permissions, and troubleshooting.

---

## Install and Configure ROSClaw for Any Agent

Paste this setup prompt into Codex, Claude Code, OpenClaw, or another
MCP-aware agent:

> Install and configure ROSClaw for this repository. Run
> `rosclaw agent install --project-root . --skip-secrets`, then read
> `ROSCLAW.md`, `AGENTS.md`, `.codex/config.toml`, and
> `.agents/skills/rosclaw/SKILL.md`. Validate
> the setup with `rosclaw agent test universal --project-root . --quick
> --mcp-probe`. For Codex, reopen this exact repository and accept workspace
> trust; for Claude Code, approve the project-scoped `rosclaw` MCP server.
> After that, use ROSClaw through its CLI and MCP tools for robot
> state, skills, memory, sandbox simulation, practice records, and safety
> checks. Use `request_action` for SHADOW or `request_guarded_action` for an
> exact REAL request with operator confirmation. Use the daemon's action ID
> to check status, cancel eligible work, and read its receipt.

**Binding the body.** With a configured Robot Pack, supply the exact `body_id` to
either action tool. ROSClaw reads the installed body snapshot from the daemon
before confirmation. An explicit snapshot stays pinned. A stale value blocks
the request. Standalone executors need a verified `body_snapshot_hash`.

**Resuming after a context reset.** Save both `action_id` and `action_ref` from
the ticket. Pass the saved reference as `expected_action_ref` with the ID on
status, receipt and explanation reads. The CLI supports `--expected-action-ref`
on `daemon action-status` and `daemon receipt`. For `cancel_action` the reference
is required. Both `daemon cancel` and `daemon renew-action` now require
`--expected-action-ref`. Upgrade the client and daemon together. A lost cancel
reply calls for a status check with the original pair. Emergency stop stays
independent of any ticket. The reference identifies one
submission across restarts and grants no authority. Keep any historical
`expected_fact_sha256` too. If a reference is missing from an older record or
doesn't match, report the uncertainty. Never retry without the saved reference.

If the action ID is missing, call
`get_action_status` with `{"active_for_body":"lab-limo"}` or run
`rosclaw daemon action-status --active-for-body lab-limo --json`. Replace
`lab-limo` with your body ID. The daemon returns up to eight queued or running
actions for the same Unix user. Check the daemon instance, capability, body
snapshot and deadline. Match the saved reference exactly before following an
ID. Without a saved reference even one candidate may belong to another task.
Use the original ID to read the receipt. An empty or
truncated list cannot rule out earlier dispatch. Never resend to check.
The original supervisor still owns the lease and disconnect policy.
The MCP host creates one session per action and ignores the legacy
`ROSCLAW_AGENT_SESSION` environment variable. A short response wait returns
the admitted ticket. Keep the host running while the action is active.
Reading status or recovering a duplicate ticket does not take over renewal.

The low-level `rosclaw daemon request-action` command renews during its
synchronous wait only. With `--wait 0` or an expired wait it returns the
original ID, `wait_status` and `client_renews_after_exit: false`. Exit code zero
can mean admission. Check the terminal receipt for the outcome. Use a live
stdio host when work needs supervision beyond the command's lifetime.

After a lost confirmation, `OUTCOME_UNKNOWN` means the request may already
have been submitted. Query `get_approval_status` with the returned `request_id`
and `get_action_status` with the original `action_id`. A submitted proposal
confirms daemon admission. Check the receipt for evidence of physical effects.

For `APPROVAL_PENDING`, save `proposal.request_id` and `proposal.daemon_instance_id`.
Pass them as `request_id` and `expected_daemon_instance_id` to `get_approval_status`
or `cancel_approval`. Withdrawal requires both. If the reply is lost, query the
original pair. Never substitute the current daemon ID or retry the withdrawal.

If you are doing the setup yourself, the core install command is:

```bash
rosclaw agent install --project-root . --skip-secrets
```

This installs and configures the agent-facing ROSClaw integration files:
`.mcp.json`, `.codex/config.toml`, `AGENTS.md`, `ROSCLAW.md`, `CLAUDE.md`,
`.agents/skills/rosclaw/SKILL.md`, and
`.rosclaw/agent/context.snapshot.json`.

It does not install ROSClaw itself and does not install a native plugin for one
specific agent framework. ROSClaw remains an independent CLI, Python package,
MCP server, and robotics infrastructure layer; this command teaches agent
harnesses how to discover and use it. Claude Code receives `.mcp.json`, Codex
receives a trusted-project `.codex/config.toml`, and OpenClaw discovers the
workspace skill under `.agents/skills`.

The installer cannot bypass harness security prompts. Codex ignores the
project `.codex/config.toml` until the exact Git repository root is trusted;
check it with `rosclaw agent doctor codex --project-root .`. Claude Code shows
the project server as pending until the user approves it; check it with
`claude mcp get rosclaw`.

For stdio, `doctor` checks registration without starting a process. From the
same environment and `PATH` as your Agent, run
`rosclaw agent test codex --project-root . --quick --mcp-probe` in a trusted
project. This launches the command in `.codex/config.toml`, checks the tool
catalog and calls three read-only tools. Use `claude-code` or `universal` to
probe `.mcp.json`. A successful handshake can still report an unavailable
daemon or missing observations.

---

## Read physical memory

Set `ROSCLAW_MEMORY_SCOPE` and a scoped, SELECT-only `ROSCLAW_MEMORY_SEEKDB_URL`.
If sites share a database, [create scoped views](INSTALL.md#isolate-site-history-in-seekdb)
before granting access. A table-wide SELECT grant exposes every site to that account.
The CLI can recover an exact action receipt and compare its Body revision with
the daemon's current inventory.

```bash
rosclaw memory physical --action-id ACTION_ID --body ROBOT_INSTANCE \
  --domain SHADOW --compare-current-body
```

Add [`--include-powercontext`](plugins/powercontext-physical/README.md#verify-an-artifact-as-a-viewer)
to verify the corresponding artifact and source lineage using a scoped viewer.
With `--episode-search`, the same flag checks the first returned action.
In MCP use `include_powercontext: true` alongside `episode_search` or `action_id`.
If the answer depends on the original PowerContext Source, use
`--require-powercontext` or `include_powercontext: "required"` instead. Supply
one action ID or an episode search with `top_k: 1` (`--top-k 1`). On `ABSTAIN`,
report the gap. Do not infer a decision from an independent action record.

The CLI and `query_memory` return the same evidence references and body revisions. `expert_status` and `omissions` identify unavailable sources, budget
limits and timeouts. The same query can use `--recording-id` with `--domain UNKNOWN`
to retrieve a sealed Practice recording reference. Set `ROSCLAW_PRACTICE_DATA_ROOT`
to the trusted local asset root. Add [`--recording-streams`](INSTALL.md#follow-sealed-recordings)
to get verified windows for that recording. Use the returned window in place
of the example below, including its map revision when present.

```bash
rosclaw memory physical --body ROBOT_INSTANCE --domain UNKNOWN \
  --recording-id RECORDING_FACT_ID \
  --recording-window '{"start_ns":100,"end_ns":200,"stream_id":"camera-a","clock_id":"capture-clock","clock_epoch":0,"frame_id":"camera_optical","tf_revision":"tf-v3","calibration_revision":"cal-v2"}'
```

For large recordings, include `--index-chunks` when [first staging the sealed
recording](INSTALL.md). The reader verifies selected chunks within a 64 MiB
budget. Unindexed recordings must fit entirely in that budget.

The window uses MCAP log time. Matches require the recorded Body, stream, clock
epoch, frame and revisions. Use `UNKNOWN` for unlabeled recordings and
`FIXTURE` for labeled mock recordings.
For historical odometry, include `map_revision` in the window and pass
`--recording-search '{"modality":"spatial","near_xyz_m":[1,2,0],"radius_m":0.5}'`.
Matches are ordered by distance within the same map and calibration. The
`visual` and `motion-contact` selectors return time-ordered event references
for RGB-D, IMU and foot contact. Each reference carries the MCAP digest, event
ID and timestamps so the source can be located with authorized recording access.
For aligned RGB-D stored inside the MCAP, [sample up to 64 pixels](INSTALL.md#sample-historical-rgb-d)
per event. External frame references alone cannot supply pixels.

For planning, use `--purpose PLAN --domain SIMULATION --skill-id SKILL_ID`
with `--body-snapshot-hash sha256:DIGEST` and a configured signed release registry.
The procedural expert returns the active release and its signed provenance.
These reads work without a model or PowerContext connection and confer no action
authority. Python callers use `MemoryRetrievalFacade.retrieve_physical` with
`PhysicalMemoryQuery` and a trusted scope.

## Persist Practice to SeekDB

New workspaces use SeekDB Server for structured Practice and Memory data.
The `mysql` backend label refers to the SQL protocol on port 2881. Supply
`ROSCLAW_SEEKDB_URL` through the environment for each role, for example
`seekdb://rosclaw_app@127.0.0.1:2881/rosclaw`. Without a configured server,
database commands report a configuration error. No local business database
is created automatically. Python callers using `MemoryInterface`,
`PracticeQuery` or `PracticeFactIngestor` share this selection. Use
`MemoryInterface.in_memory("sim")` only for disposable tests.

For hybrid search, install `.[seekdb]` and run
`bash .github/fixtures/prepare-minilm.sh` from a checkout as the account
that will use the model. This setup step can download the six pinned assets.
The default native index checks them locally before encoding documents or
queries. Missing assets cause an embedding availability error. A checksum
mismatch blocks use of those weights. SQL receipt reads and full-text
search do not need the model. Enable `storage.retrieval.enabled` in
`~/.rosclaw/config/rosclaw.yaml` (under `$ROSCLAW_HOME` for a custom home). The optional index lives in
`<database>_index` on the same server.

When the runtime has both `storage.retrieval.enabled` and `storage.outbox.enabled`
set to true, it queues committed memory IDs for indexing. Use a separate queue
path for each workspace and SQL destination. An unavailable index or embedding
provider leaves notifications in retry. The writer reloads the latest SQL row
and checks the indexed text, metadata or removal before acknowledging it.
SQL search can still return a memory while the index catches up. If queue
creation or enqueue fails, repair the queue and sync the index from SQL.
Run [`rosclaw db runtime-outbox`](INSTALL.md#review-a-runtime-queue)
before upgrading a nonempty queue. The read-only report distinguishes an
unbound queue, changed destinations and a matching workspace.

Hybrid, BM25 and source-only searches reread selected records by ID before
returning results. This check also runs when the optional ranking worker is
absent or fails. Indexed searches recheck the active collection first.
With `safety_filter=True`, each SQL read captures both the record and its
supporting evidence in one snapshot. A task reassignment, changed calibration,
replaced link or other revision drops the hit and sets `attempts[].reason`
to `candidate_invalidated`. The remaining hits keep their relative order,
so a search can return fewer results than requested.

An index switch or a failed recheck returns `abstain` and blocks a retry
through legacy history. These checks describe the last read. A client
holding a result for later use must revalidate it at that time.

```bash
# Migration role with DDL privileges. Omit --with-index for SQL only.
rosclaw db provision --with-index

# Writer role, using the ID of a completed recording.
rosclaw practice ingest-seekdb "$practice_id"
# Optional import from a closed, checkpointed copy of the legacy experience_graph archive.
rosclaw memory migrate --source-sqlite "$legacy_path" --json

# Index maintenance role, after active memory items exist.
rosclaw memory index rebuild
rosclaw memory index sync

# Reader role with SELECT on both databases for hybrid search.
rosclaw db status --json
rosclaw practice query failures --robot-id rh56 --json
rosclaw memory query --v2 "contact failure" --robot-id rh56
```

Run `rosclaw memory verify` to check **all active memories in the configured
database** against their evidence links. A gap returns exit code 1, the full
count and up to 20 example IDs. The check covers links only. It does not
open the referenced recordings or validate their contents.

Use `--safety-filter` on `memory query --v2` and `memory explain --v2` to
require evidence references for failures and interventions. With SeekDB SQL
the record also needs a linked evidence row. The filter excludes explicit
historical notices on semantic, failure and intervention records. Ordinary
search still includes these documents until the source retires them.

For a fault lookup, try
`memory query --v2 "CH340 EIO" --purpose how_intervention --robot-id rh56`.
This purpose enables the safety filter and checks the requested device,
fault codes and named joints before ranking. Check `attempts` and
`retrieval.degraded` on empty results. A rejected match cannot supply a
recovery suggestion via legacy history. Repeat the same query text,
purpose and scope when explaining a hit. An ID outside the result set returns
`found: false` without a trace. Lexical fallback ranks up to 1,000 recent
candidates after SQL filtering. Retrieval never grants permission to act.

Identical text retains separate evidence by task, skill, policy, joint,
gesture, fault and outcome. Existing document hashes remain readable.
HOW discloses unverified identities such as a missing calibration and
caps the decision at SUGGEST. A malformed applicability record, more than
1,000 envelopes for a memory, or a matching veto causes abstention.
A veto never supplies positive evidence.

Use `memory index status` to inspect the active index. After concurrent edits,
run `memory index sync` again once writes settle. A successful sync reports
`verified: true`. A repeat with unchanged records should report zero missing,
stale and extra rows. Rollback checks the previous index against current SQL
records before switching. It preserves edits made since that index was built.

`memory forget <memory_id>` deletes the SQL memory, its evidence links and
applicability rules in one transaction. It keeps the original recording and
experience history for audit. SeekDB keeps a digest of each linked robot
and source event ID. History search, failure analogies and legacy imports
exclude these pairs even after a restart. A new event with the same text
can create a new memory with a different ID. Other memories with their
own evidence remain available. This operation does not erase raw data.

Check `deleted` and `index_synced` separately. If the
deletion committed and index removal is unconfirmed, run `memory index sync`
when the index is available. Earlier index generations may still contain copies.

To make a completed recording searchable by an agent, use its episode ID.
The recording supplies the robot and body identity.

```bash
rosclaw memory ingest --episode-id "$episode_id" --data-root "$recording_root"
rosclaw memory status --v2 --robot-id rh56
rosclaw memory query --v2 "contact" --robot-id rh56
```

SeekDB commits the summary, evidence, experience and camera references together.
The original files stay in the recording directory. Repeating the same import
returns the original memory ID. A changed manifest, event stream or provider
result under that ID is rejected. The digest covers the recording metadata
and references. It does not verify the bytes of linked images.

Without a SeekDB URL, `memory status --v2` reports `unconfigured` with null
counts. Queries and writes still require a configured store.

`practice ingest-seekdb` commits the episode and its facts in one SQL transaction.
In JSON output, `committed` confirms the database commit and `replayed` identifies
a retry. If the local checkpoint fails after commit, rerun the same command on
the unchanged recording. Conflicting IDs and incomplete recordings fail the
import. Keep numbered segments such as `events.jsonl.001` beside `events.jsonl`.
Use `db reconcile --all --remote` to check the recorded facts against SeekDB.
Without `--data-root`, input comes from `ROSCLAW_PRACTICE_DATA_ROOT` or
`$ROSCLAW_HOME/data/practice` (default `~/.rosclaw/data/practice`).

SeekDB holds domain records. When enabled, the ACTIVE search index is rebuilt
from those records. A missing index allows SQL keyword search. A missing
SeekDB connection cannot create a local business database. The SDK's
`MemoryInterface.in_memory(...)` is an explicit, ephemeral test fixture.

[Apply migration 042](INSTALL.md#upgrade-a-seekdb-memory-store) before
resuming memory operations on an existing database. Remove old SQLite
settings and set `ROSCLAW_SEEKDB_URL`. The migration
above reads a snapshot of `experience_graph` into `memory_items`. Repeated
experiences can share a memory. Each source ID remains traceable through
its evidence. SQL history searches exclude events linked to a memory for
the same robot, including a superseded memory. This keeps the raw event
available for audit without returning it as a separate recovery suggestion.
Rerun the same snapshot to repair missing references from an
earlier import. The report counts previously forgotten sources under
`suppressed`. These exclusions alone return exit code 0. Investigate
`skipped` rows before relying on an import. Retain the archive for other tables
and individual event times. SQLite URLs, fixture flags and
`--backend sqlite` cannot reactivate the retired backend.

For a [full 1.3 domain migration](INSTALL.md#migrate-a-frozen-rosclaw-13-database),
use `db legacy-export`, `db legacy-verify` and `db legacy-restore` with a frozen
source and an empty provisioned SeekDB. Keep the export digest separately.
SQLite imports and compatibility reads require a checkpointed, standalone
copy. Preserve the original database and its journal files together.
The bundle preserves historical references. Transfer raw recordings separately.

Local SQLite transactions remain for action recovery, bounded delivery
queues and Practice recording catalogs. These must work during a server
outage. Use `rosclaw practice list` to inspect existing local recordings and
`rosclaw practice query episodes` for episodes ingested into SeekDB.
Each recorded event and its JSONL offset share a single catalog transaction.
[Recording import](INSTALL.md) requires a successful flush and matching event
and index rows. Keep older captures missing that evidence for offline review.
A SeekDB outage never switches memory queries to the local catalog.
[Follow sealed MCAP recordings](INSTALL.md#follow-sealed-recordings) with
`rosclaw db practice-recordings --follow`. The harness can discover their IDs
through `query_memory` using `recent_recordings` and the `UNKNOWN` domain
for unlabeled captures. Use `FIXTURE` for new mock sessions and fixture
imports. A successful mock episode cannot establish hardware success.
If you know the capture batch name, use `practice_id` and `recording_streams={}`
to go straight to its sensor streams. For follow-up reads, pass the hit's
`evidence.digest_sha256` as `expected_recording_fact_sha256` with its ID.
You can [sample historical RGB-D
pixels](INSTALL.md#sample-historical-rgb-d), inspect recorded detections
or [find similar views](INSTALL.md#find-similar-views) using features produced
by an external model worker.

Save the returned `recovery_sha256` separately from the sealed `sessions/`
archive. With that digest you can [import the archive directly into SeekDB or
rebuild its local index and JSONL](INSTALL.md#recover-a-sealed-practice-recording).

When delivery is enabled, `rosclaw db status` and `rosclaw db doctor` inspect
the queue read-only. They report `initialized: false` for a missing queue
without creating or upgrading the queue file.

After upgrading, run `rosclaw hub sync` to rebuild the registry manifest.
Search matches literal terms in that manifest. Robot inspection reads installed assets.

---

## Safety Model

ROSClaw's core safety rule:

> **No model output should directly control a robot.**

The new canonical physical-action path is:

1. Provider produces a structured action proposal.
2. Sandbox / Firewall checks it against the effective body model and safety policy.
3. The decision is one of `ALLOW`, `MODIFY`, `BLOCK`, or `REQUIRE_HUMAN_CONFIRMATION`.
4. `rosclawd` authenticates the peer and matches an expiring, use-bounded permit
   to the Body Snapshot, explicit Capability, and exact Action Intent.
5. `ActionGateway` acquires an exclusive resource lease and dispatches a daemon-owned executor.
6. Driver ACK, observations, verification, trace, and artifacts are assembled into a receipt.
7. Practice, Memory, How, Auto, and Darwin may consume the receipt asynchronously.

Legacy execution adapters are still being migrated to this gateway. Do not
assume that every historical CLI, Skill, ROS connector, or vendor path is
already non-bypassable. `REAL` deployments must pass body-specific acceptance
tests and keep southbound credentials outside the agent process.

The known MCPHub low-level actions, standalone UR5 MCP motion tools, and ROS
connector capability execution now fail closed instead of dispatching directly.
The ROS connector still supports discovery, validation, explicit dry runs, and
daemon-backed emergency-stop request receipts while its executors are migrated.

ROSClaw is research infrastructure. It does not replace certified industrial safety systems. Always test in simulation first, keep emergency stops engaged, and use human supervision.

Read [docs/SAFETY.md](docs/SAFETY.md) for the full safety model.

---

## Documentation

- [QUICKSTART.md](QUICKSTART.md) — 5-minute quick start.
- [INSTALL.md](INSTALL.md) — Detailed installation and troubleshooting.
- [docs/FIRSTBOOT.md](docs/FIRSTBOOT.md) — Bootstrap and first boot reference.
- [docs/CLI.md](docs/CLI.md) — CLI command reference.
- [docs/SAFETY.md](docs/SAFETY.md) — Safety model and deployment rules.
- [docs/ROSCLAWD.md](docs/ROSCLAWD.md) — Agent/physical process and privilege boundary.
- [docs/ASSETS.md](docs/ASSETS.md) — Physical-AI Asset Hub.
- [ARCHITECTURE.md](ARCHITECTURE.md) — Runtime architecture.
- [CONTRIBUTING.md](CONTRIBUTING.md) — Development standards.

---

## Roadmap

| Phase | Focus |
|---|---|
| **Current / Alpha** | rosclawd process boundary and durable local control ledger, truthful action/receipt contracts, fail-closed fixtures/providers/drivers, MuJoCo UR5e Reach and ContactPush failure-to-success simulation paths, ROS 2 Turtlesim/Gazebo guarded motion, and readiness-level Doctor. |
| **Next** | Migrate every remaining physical side-effect path to the gateway; ledger compaction/external witnessing; general cancellation/preemption; Nav2 and independent external-Agent acceptance. |
| **Hardware acceptance** | RealSense read-only capture, then bounded actuator tasks with ACK, feedback, stop verification, and receipts. |
| **Later** | Body-aware skill adaptation, active perception, and broader independently maintained multi-task simulation benchmarks. |

---

## Contributing

We welcome contributions. See [CONTRIBUTING.md](CONTRIBUTING.md) for standards, PR process, and code style.

---

## Contact

- Email: [ai@rosclaw.io](mailto:ai@rosclaw.io)
- Issues: [GitHub Issues](https://github.com/ros-claw/rosclaw/issues)
- Discussions: [GitHub Discussions](https://github.com/ros-claw/rosclaw/discussions)

---

## License

[MIT](LICENSE)

### ROS Expert Harness: scoped SIM engineering

[Final workflow and evidence](docs/ROS_EXPERT_HARNESS_FINAL.md): source-bound diagnosis, known-mechanism conditional repair and protected simulation verification. The final calibration is an original-input **NO-GO**, with no new model/World trial; historical scoped v1 remains verified. General autonomous ROS expertise and Memory benefit are not established.
