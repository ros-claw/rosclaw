# ROSClaw P0 Agent Integration

ROSClaw connects local agent frameworks to the daemon over MCP stdio. The
project installer and the [host plugins](../plugins/rosclaw-harness/README.md)
use the default harness profile.

## Goals

- An agent that opens a ROSClaw project should immediately understand the runtime boundary.
- The default profile provides robot observation, capability discovery,
  guarded actions, cancellation, emergency stop, and execution evidence.
- The Agent has no raw execution primitive and cannot approve its own action.
  SHADOW/REAL requests go only to `rosclawd`; REAL requires a daemon-issued
  permit plus a daemon-registered executor.
- If ROSClaw components are unavailable, tools return a structured `ok: false`
  envelope. Synthetic responses are available only when fixture mode is
  explicitly enabled.

## Generated project files

For any agent framework, use the universal installer:

```bash
rosclaw agent install --project-root . --skip-secrets
```

Running `rosclaw agent install` produces or updates the following files in the project root:

| File | Purpose |
|------|---------|
| `.mcp.json` | MCP server configuration (stdio or HTTP transport) |
| `.codex/config.toml` | Project-scoped Codex MCP configuration with the harness tool allowlist |
| `AGENTS.md` | Cross-agent safety and operating guidance for Codex and other readers |
| `.agents/skills/rosclaw/SKILL.md` | Repo-local ROSClaw skill for agent workflows |
| `.claude/settings.json` | Workspace deny/allow rules and model context settings |
| `CLAUDE.md` | Claude Code onboarding with a managed safety-contract block |
| `ROSCLAW.md` | Extended onboarding and troubleshooting for the agent |
| `.rosclaw/agent/context.snapshot.json` | Machine-readable snapshot of detected robot, runtime, and environment |

Merge behavior:

- `AGENTS.md`, `CLAUDE.md`, and `ROSCLAW.md` use managed blocks demarcated by `<!-- ROSCLAW-MANAGED-BEGIN -->` / `<!-- ROSCLAW-MANAGED-END -->`.
- If `AGENTS.md` already exists without a ROSClaw managed block, `rosclaw agent install` preserves the existing content and appends the ROSClaw section.
- Hand-written sections outside existing managed blocks are preserved on later runs.
- `.mcp.json` and `.claude/settings.json` are merged with conflict detection. Collisions are reported and backed up; no data is silently overwritten.
- `.codex/config.toml` uses a managed TOML block. Existing unrelated Codex
  settings are preserved; an unmanaged `mcp_servers.rosclaw` collision fails
  closed instead of creating duplicate TOML tables.
- OpenClaw discovers `.agents/skills/rosclaw/SKILL.md` directly. Its native
  global MCP registry remains operator-owned and can be configured with
  `openclaw mcp add`; the project installer does not silently mutate
  `~/.openclaw/openclaw.json`.

Framework activation remains framework-owned:

- Codex loads `.codex/config.toml` only after the exact Git repository root is
  trusted. `rosclaw agent doctor codex --project-root .` fails until that is
  true; trusting only a parent directory is insufficient in current Codex CLI.
- Claude Code requires the user to approve the project-scoped `rosclaw` entry
  from `.mcp.json`. `claude mcp get rosclaw` reports pending until approval.
- These prompts are security boundaries and the installer does not mutate
  user-level trust or approval state.

## MCP tool surface

Run `rosclaw mcp serve` on local stdio to use the harness tool catalog.

| Tool | Safety level | Purpose |
|------|--------------|---------|
| `get_robot_state` | S0 read-only | Current body state, body sense, and readiness |
| `list_body_capabilities` | S0 read-only | Capabilities grouped by status |
| `describe_capability` | S0 read-only | Describe one daemon-reported capability and its contract |
| `query_memory` | S0 read-only | Find physical evidence by action ID, bounded episode search, recording ID, or procedure selector |
| `request_action` | S3 guarded action | Submit a SHADOW action to rosclawd |
| `request_guarded_action` | S3 guarded action | Request one exact REAL action with operator confirmation |
| `get_approval_status` | S0 read-only | Read the status of an owned approval request |
| `cancel_approval` | S3 guarded action | Withdraw an owned pending approval request |
| `get_action_status` | S0 read-only | Read daemon queue state and terminal action receipt |
| `cancel_action` | S3 guarded action | Cancel queued work or request active cancellation where supported |
| `emergency_stop` | S4 emergency | Fan out a stop request and return dispatch, driver ACK, timeout, and physical-observation evidence |
| `get_execution_receipt` | S0 read-only | Read the owned receipt by daemon action ID |
| `explain_execution` | S0 read-only | Explain request, policy, execution, observation, and verification by action ID |

Tool responses use a common envelope with `ok`, `timestamp`, `trace_id`,
and a structured `error` field on refusal. Use the receipt state and
observed evidence to decide whether an action completed.

## Adapter architecture

`RuntimeClient` connects the harness surface to the daemon. Every physical
action and emergency request uses `DaemonClient`. The explicit stdio
compatibility profile still includes older simulation and data adapters.

- `MemoryClient` — `src/rosclaw/mcp/adapters/memory_client.py`
- `PracticeClient` — `src/rosclaw/mcp/adapters/practice_client.py`
- `SandboxClient` — `src/rosclaw/mcp/adapters/sandbox_client.py`
- `SkillRegistryClient` — `src/rosclaw/mcp/adapters/skill_registry_client.py`
- `SafetyClient` — `src/rosclaw/mcp/adapters/safety_client.py`

Each adapter is small, independently unit-testable, and translates a subsystem API into the dict envelopes the MCP server expects. `RuntimeClient` caches adapters per `Runtime` instance so tests can swap in different runtimes without cross-test contamination.

### Skill registry fallback

`SkillRegistryClient` uses the `registry` attribute of the skill manager when it exists and is not `None`; otherwise it falls back to the skill manager itself. This matches production semantics and prevents test mocks from shadowing the manager with an auto-created `registry` attribute.

### Emergency stop

`SafetyClient.emergency_stop` delegates only to `rosclawd`. The daemon calls
its Runtime emergency path independently of the normal action queue, fans out
to daemon-owned drivers, waits for bounded acknowledgements, and returns an
`EmergencyStopReceipt`. `stopped=true` is emitted only when stopped state was
physically observed in the stated execution mode. Publishing a request alone
is never reported as a confirmed stop.

## Usage

### Initialize a project

```bash
rosclaw agent install --project-root . --skip-secrets
```

Use `rosclaw agent init claude-code` when you only want the legacy Claude Code file set. Use `--project-root <path>` to target a directory other than the current working directory.

### Validate the installation

```bash
rosclaw agent doctor universal
rosclaw agent test universal --quick --mcp-probe
rosclaw demo run ur5e-reach
rosclaw explain latest
```

- `doctor` checks file presence, HTTP transport reachability when applicable,
  harness activation, and safety-contract completeness. For stdio it validates
  configuration only; use `test --mcp-probe` for a live process check.
- `test --mcp-probe` starts the configured stdio server and checks tool discovery
  and readiness. Run it from the same environment and `PATH` as the agent.
- `demo run` and `explain` exercise the installed optional simulator and
  integrity-checked simulation receipts.

### Start the MCP server manually

```bash
# Local stdio for agent hosts
rosclaw mcp serve

# HTTP for public product metadata
rosclaw mcp serve --transport http --host 127.0.0.1 --port 9090

# Older canonical tools on local stdio
rosclaw mcp serve --transport stdio --tool-profile compat

# Explicit synthetic mode for tests
rosclaw mcp serve --fixture
```

HTTP and SSE expose `get_product_status` and `list_product_demos`. Use local
stdio for action submission, approvals, cancellation, stop requests, and
private receipts.

Local `query_memory` uses the same retrieval service as the physical memory CLI.
The deployment sets `ROSCLAW_MEMORY_SCOPE` and an optional read-only
`ROSCLAW_MEMORY_SEEKDB_URL` for the MCP process. Supply the body and evidence
domain with each query. For example, to find timed-out navigation without
a known action ID, set `episode_search` to
`{"capability_id":"limo.navigate_to_pose","final_state":"TIMED_OUT"}`.
The result identifies historical candidate receipts within the selected window.
To retrieve one indexed hit, pair its `value.action_id` with
`expected_fact_sha256` from its `evidence.digest_sha256` in the same body and
domain. This can distinguish historical projections across an upgrade.
When the source is uncertain, report the ambiguity. Do not guess a digest or
fall back to another source. Owner checks still use `get_execution_receipt`.

Recording discovery counts each sealed recording once within its candidate
window. A conflicting digest for the same recording ID invalidates the
result. For visual similarity, the service resolves the original reference
again after ranking, including a uniqueness check for a named practice.
Each match identifies both the reference fact (`reference_fact_sha256`) and
its MCAP file (`reference_recording_sha256`). A missing or ambiguous
reference leaves the visual expert without a result. Inspect `omissions`
before using the remaining evidence. These checks cover the observed reads
within a query and do not lock the database for future use.

With `compare_current_body=true`, check the compatibility of each returned
episode. A matching body ID and snapshot alone are insufficient. The daemon
must confirm its binding and provide a non-stale observation with a valid
age and consistent source. Older daemons that omit these fields cannot
establish a match. A REPLAY match applies only to recorded evidence.
Live ROS sources with no execution domain remain unclassified.

The daemon supplies its receipt feed scope to the local memory reader over
the authenticated socket. A different scope yields
`CURRENT_BODY_SCOPE_MISMATCH` and omits the current body. The CLI and MCP
cannot establish a match from an older or unscoped daemon. A trusted SDK
provider that supplies its own observations must bind them to the requested
site or include an explicit `scope_id` for comparison. The agent tool does
not accept a scope override or expose the daemon's configured feed scope.
Missing recording timestamps and malformed source labels make a replay
frame unavailable. An explicit timestamp of zero remains valid for replay.

Keep the historical receipt for diagnosis even when comparison fails.
No match grants authority to execute an action.

### Migrate a legacy launcher

The `rosclaw-mcp` and `rosclaw-mcp-serve` commands point to the same canonical
server. Both `python -m rosclaw.mcp.minimal_server` and the Python
`ROSClawMinimalMCPServer.run()` method use the same stdio harness. Legacy
Python helper methods remain local. The alternate `system.*` and knowledge
tool registrations have been retired from this transport.
`rosclaw-ur5-mcp` and the UR5 MCP module launcher are retired. Bring up the
approved daemon and Robot Pack for the intended body, then use the canonical
server. Keep the previously approved equipment address and model
configuration in the operator-owned setup.

| Legacy use | Replacement |
|---|---|
| Read UR5 joints or old hub readiness | `get_robot_state`, `list_body_capabilities`, `describe_capability` |
| Request joint motion or grip | Discover the Pack capability, then use SHADOW or guarded REAL through rosclawd |
| Stop motion | `emergency_stop` on local stdio; verify stop evidence |
| Run `system.run_sandbox_task` or validate a trajectory | `rosclaw demo run ur5e-reach` or `rosclaw sandbox validate-evidence` with the applicable optional plugin |
| Read old task history | Use `query_memory` or `rosclaw memory physical` with the original receipt ID and domain |
| Compile an asset bundle | `rosclaw forge sdk-to-mcp` |

Environment variables: `ROSCLAW_MCP_TRANSPORT`, `ROSCLAW_MCP_HOST`,
`ROSCLAW_MCP_PORT`, `ROSCLAW_ROBOT_ID`, `ROSCLAW_PROJECT_ROOT`,
`ROSCLAW_LOG_LEVEL`, and explicit `ROSCLAW_MCP_FIXTURE=1`.

## Safety boundaries

- The default harness profile does not advertise `validate_trajectory` or `sandbox_run`. Simulation checks use `rosclaw demo run ur5e-reach` or `rosclaw sandbox validate-evidence`.
- `request_action` submits SHADOW work. `request_guarded_action` submits an
  exact REAL request only after independent operator confirmation and
  daemon-owned permit validation.
- `emergency_stop` is gated at S4 and bypasses the normal action queue. It does
  not replace a certified physical E-Stop.
- The audit logger recursively redacts permit IDs, authorization fields, and
  credential-like keys before writing to a private `0700` directory and `0600`
  `~/.rosclaw/logs/mcp/audit.jsonl` file.
- All state tools include `is_stale` and `age_ms` so the agent can judge freshness.

## Historical verification

On 2026-07-20, a separate local Codex CLI 0.144.4 process opened a trusted
project generated by `rosclaw agent install`, discovered the exact 22-tool P0
allowlist, and called `get_product_status`, `list_product_demos`,
`run_product_demo`, `get_execution_receipt`, and `explain_execution` through
MCP. Run `run_20260720T110724603844Z_92bc51fe` completed 237 MuJoCo steps with
`TASK_VERIFIED`, `has_physics=true`, and `usable_for_real_execution=false`.

A second isolated Codex run loaded the same 22-tool allowlist, called
`get_product_status` and daemon-backed `get_runtime_status`, then submitted an
unauthorized `REAL rh56.finger.move` request. `rosclawd` returned
`AUTHORIZATION_REQUIRED`; the final receipt was `BLOCKED` and
`hardware_actions_executed` remained zero. The daemon was process-separated
but, in this development run, not UID-separated.

Claude Code 2.1.210 independently discovered the generated `rosclaw` server
from `.mcp.json`, but correctly left it pending user approval. The local Claude
installation had no model authentication, so no Claude model black-box claim
is made. These checks are developer-observed external-Agent evidence, not
independent H5 acceptance and not real-hardware evidence.

```bash
ruff check src tests
mypy --config-file .github/mypy-ci.ini \
  src/rosclaw/daemon src/rosclaw/kernel src/rosclaw/sandbox src/rosclaw/provider/core \
  src/rosclaw/mcp_drivers src/rosclaw/mcp/adapters src/rosclaw/agent \
  src/rosclaw/mcp/legacy_hub.py src/rosclaw/connectors/ros/mcp/tools.py \
  src/rosclaw/core/runtime.py src/rosclaw/cli.py
pytest -q
rosclaw doctor --level verified --json
rosclaw agent test universal --project-root . --quick --mcp-probe
```

The transport tests exercise local stdio and read-only streamable HTTP.
Release validation builds the wheel and uses a clean external workspace
for packaged simulation and agent configuration checks.

## Remaining gaps

1. rosclawd can load a configured signed Robot Pack, but the built-in RealSense
   Pack is perception-only. A daemon-UID-only audited Permit issuer is shipped,
   but no production actuator Pack is available; REAL actuation remains
   fail-closed without a trusted daemon-side integration and pack-specific
   policy/calibration validation.
2. Clean-wheel cross-UID and the reference systemd sandbox are automated and
   verified. Site-specific service identities, exact device ACLs, credential
   isolation, and SROS2 enforcement still require operator deployment
   acceptance.
3. ROS2 and DDS Body Sense collectors are still stubs and therefore return
   unavailable rather than live state.
4. Operator-only hardware adapters, including the
   current LeRobot/RH56 executor, still require daemon-side pack migration.
5. Hardware E-Stop requires device-specific ACK and feedback acceptance tests.

See [rosclawd Control Plane](ROSCLAWD.md) for deployment and boundary details.
