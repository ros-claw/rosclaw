# ROSClaw CLI Reference

This document lists ROSClaw CLI commands and their implementation status.

## Status Labels

- **Stable** — implemented and tested; API is unlikely to change in patch releases.
- **Experimental** — implemented, but the interface may change.
- **Planned** — documented design, not yet implemented.
- **Research** — exploration-stage workflow; may not exist as a CLI command yet.

---

## Lifecycle & Workspace

| Command | Status | Description |
|---------|--------|-------------|
| `rosclaw --version` | Stable | Show version |
| `rosclaw firstboot` | Stable | Interactive first-boot wizard |
| `rosclaw firstboot --yes` | Stable | Non-interactive first boot |
| `rosclaw doctor` | Stable | Health diagnosis |
| `rosclaw doctor --full` | Stable | Complete check |
| `rosclaw doctor --fix` | Stable | Repair safe local issues only |
| `rosclaw status` | Stable | Runtime status |
| `rosclaw config show` | Stable | Show effective config |
| `rosclaw config path` | Stable | Show config file path |
| `rosclaw profile current` | Stable | Show active profile |

---

## Runtime

| Command | Status | Description |
|---------|--------|-------------|
| `rosclawd [--ledger <db>] [--ledger-key <key>]` | Experimental | Run the least-privilege physical control plane with its durable ledger |
| `rosclaw daemon serve` | Experimental | Run rosclawd through the main CLI |
| `rosclaw daemon status --json` | Experimental | Inspect daemon identity, queue, ledger integrity, recovery gate, permits, and E-Stop latch |
| `rosclaw daemon arm --reason <text>` | Experimental | As daemon UID, arm only the current daemon generation for REAL dispatch |
| `rosclaw daemon permit-issue <action.json> --principal-id <id> --target-uid <uid> --reason <text>` | Experimental | As daemon UID, issue one audited, short-lived, exact-action REAL Permit |
| `rosclaw daemon disarm --reason <text>` | Experimental | As daemon UID, disarm and request a coordinated safety stop |
| `rosclaw daemon session-create ...` | Experimental | Create a UID-bound Agent Session with explicit Body and Capability scope |
| `rosclaw daemon session-heartbeat <session-id>` | Experimental | Renew an active Agent Session |
| `rosclaw daemon session-close <session-id>` | Experimental | Close a Session, revoke permits, and apply orphan policy |
| `rosclaw daemon request-action <action.json>` | Experimental | Submit one canonical ActionEnvelope |
| `rosclaw daemon renew-action <action-id> <session-id> --expected-action-ref <ref>` | Experimental | Renew an active Action Lease and Session heartbeat |
| `rosclaw daemon action-status <action-id>` | Experimental | Read daemon queue state and terminal receipt |
| `rosclaw daemon receipt <action-id>` | Experimental | Read a terminal daemon ExecutionReceipt |
| `rosclaw daemon cancel <action-id> --expected-action-ref <ref>` | Experimental | Cancel queued work or request active cancellation |
| `rosclaw daemon emergency-stop --reason <text>` | Experimental | Request the daemon emergency path |
| `rosclaw daemon acknowledge-recovery --review-id REVIEW_ID --reason <text>` | Experimental | As daemon UID, persist review of interrupted REAL evidence |
| `rosclaw daemon security-check --json` | Experimental | Check pinned daemon identity, socket/runtime ACLs, private ledger state, and client device separation |
| `rosclaw daemon worker-status [worker-id]` | Experimental | Inspect registered Adapter worker generation and heartbeat health |
| `rosclaw daemon stop` | Experimental | As daemon UID, request orderly daemon shutdown |
| `rosclaw run`, `rosclaw start`, `rosclaw runtime start` | Compatibility | Run `daemon serve` in the foreground |
| `rosclaw runtime status` | Compatibility | Query `daemon status` with the live peer identity |
| `rosclaw stop`, `rosclaw runtime stop` | Compatibility | Request `daemon stop` as the service UID |
| `rosclaw logs` | Stable | Show runtime logs |

See [docs/ROSCLAWD.md](ROSCLAWD.md) before using daemon commands with hardware.
The compatibility `rosclaw ros emergency-stop` command is also a rosclawd
client; it no longer advertises or publishes command topics itself. Both
emergency-stop commands exit nonzero unless the receipt confirms physical stop
observation; a dispatch or driver ACK alone is not reported as success.
Recovery acknowledgement clears only the restart review gate; it does not clear
the E-Stop latch or change an unknown-outcome receipt.

---

## Simulation

| Command | Status | Description |
|---------|--------|-------------|
| `rosclaw sandbox run --robot <id> --world <id> --task <id>` | Stable | Run a MuJoCo simulation |
| `rosclaw robot list [--json]` | Stable | List offline profiles grouped by canonical ID and aliases |
| `rosclaw robot inspect <id> [--json]` | Stable | Show complete robot profile |
| `rosclaw robot validate <id> [--json]` | Stable | Validate e-URDF completeness |
| `rosclaw robot discover --type camera` | Experimental | Read-only discovery with complete/partial identity labels |
| `rosclaw robot install <integration>` | Experimental | Verify and transactionally install a signed Robot Integration |
| `rosclaw robot add <integration>` | Experimental | Compatibility alias for `robot install` |
| `rosclaw robot configure <integration>` | Experimental | Bind an Integration, physical identity, and immutable Body snapshot |
| `rosclaw robot rebind <instance> --body-snapshot <hash>` | Experimental | Bind a reviewed Body snapshot |
| `rosclaw robot verify <target> --stage <stage>` | Experimental | Persist evidence without automatic support-tier promotion |

See [ROBOT_PACKS.md](ROBOT_PACKS.md) for the Pack trust model and RealSense path.

## Capability Apps

| Command | Status | Description |
|---------|--------|-------------|
| `rosclaw app install <source>` | Experimental | Digest-lock a bundled or local capability-only App manifest |
| `rosclaw app list` | Experimental | List installed Apps |
| `rosclaw app init <name>` | Experimental | Create a minimal low-code App manifest |
| `rosclaw app add <capability>` | Experimental | Add one declared Capability workflow step |
| `rosclaw app validate <target>` | Experimental | Validate schema, capability declarations, and southbound-data exclusions |
| `rosclaw app run <name> --body <id> --mode <mode>` | Experimental | Run every App step through a rosclawd Agent Session |

See [APPS.md](APPS.md). Installation does not install a Robot Integration,
issue a Permit, arm the Runtime, or prove hardware execution.

---

## Agent & MCP

| Command | Status | Description |
|---------|--------|-------------|
| `rosclaw agent install` | Stable | Generate cross-agent MCP config, AGENTS.md, ROSCLAW.md, and repo skill |
| `rosclaw agent init claude-code` | Stable | Generate MCP config for Claude Code |
| `rosclaw agent test universal --mcp-probe` | Stable | Test files plus live stdio MCP discovery/envelopes |
| `rosclaw agent plugins <output_dir>` | Stable | Build Codex and Claude Code plugins |
| `rosclaw agent doctor universal` | Stable | Validate agent/MCP setup |
| `rosclaw mcp serve` | Stable | Start the ROSClaw MCP server |
| `rosclaw mcp serve --transport http --port 9000` | Stable | HTTP transport |
| `rosclaw mcp install <package>` | Stable | Install a hardware MCP server |
| `rosclaw sandbox verify --case ur5e-joint-preview` | Stable | Run deterministic MuJoCo physics verification |

---

## Body / Embodiment

| Command | Status | Description |
|---------|--------|-------------|
| `rosclaw body init --robot <id>` | Stable | Initialize a body profile |
| `rosclaw body inspect` | Stable | Show effective body model |
| `rosclaw body list` | Stable | List registered bodies |
| `rosclaw body switch <id>` | Stable | Change active body |
| `rosclaw body link-eurdf --body <id> --eurdf <path>` | Stable | Link an e-URDF model |
| `rosclaw body history` | Stable | Show body snapshot history |
| `rosclaw skill check --task <id>` | Stable | Check skill compatibility for the current body |
| `rosclaw body fleet-compat --task <id>` | Stable | Fleet-wide skill compatibility |

---

## Hub

| Command | Status | Description |
|---------|--------|-------------|
| `rosclaw hub validate <manifest.yaml>` | Stable | Validate a local asset manifest |
| `rosclaw hub login --registry <url> --token <token>` | Experimental | Configure the local/file or fixture registry client |
| `rosclaw hub sync` | Experimental | Sync fixture registry metadata into the local catalog |
| `rosclaw hub search <term>` | Experimental | Search the local or synchronized fixture catalog |
| `rosclaw hub verify <asset_dir>` | Stable | Verify complete payload integrity and scoped Ed25519 trust |
| `rosclaw hub publish <asset_dir> --dry-run` | Stable | Prepare and validate a signed asset without bundle or registry output |
| `rosclaw hub policy check <asset_dir>` | Stable | Check license/permission policy |
| `rosclaw hub install <asset_dir-or-bundle>` | Stable | Safely verify and install a local directory or `.rosclaw` bundle |
| `rosclaw hub install <uri>` | Experimental | Install from the local/file or fixture registry |
| `rosclaw hub list --installed` | Stable | List installed assets |
| `rosclaw hub uninstall <uri>` | Stable | Remove an installed asset |
| `rosclaw hub update <uri> <asset_dir>` | Stable | Update an installed asset from a local directory |

The generic Hub has no production public registry or populated packaged trust
root yet. See [ASSETS.md](ASSETS.md) for the boundary between this subsystem
and `rosclaw mcp` discovery.

---

## Provider

| Command | Status | Description |
|---------|--------|-------------|
| `rosclaw provider list` | Stable | List registered providers |
| `rosclaw provider health [provider_id] --json` | Stable | Show built-in provider health and capability contracts |
| `rosclaw provider route --capability <name> --json` | Stable | Explain capability routing and fallbacks |
| `rosclaw provider benchmark --dry-run --json` | Stable | Validate benchmark wiring without external model calls |
| `rosclaw provider invoke <provider_id> [input] --capability <name>` | Stable | Invoke a configured provider capability |
| `rosclaw provider diagnose --body current --json` | Stable | Diagnose provider interfaces against the active body |

---

## Practice

| Command | Status | Description |
|---------|--------|-------------|
| `rosclaw practice record --fixture <json> --out <dir> --json` | Stable | Record a deterministic fixture through RuntimeBus and PracticeRecorder |
| `rosclaw practice verify <practice_id> --strict --json` | Stable | Verify catalog, event envelopes, and artifact hashes |
| `rosclaw practice distill <practice_id> --json` | Stable | Distill failures, cognition, interventions, candidates, and sim2real deltas |
| `rosclaw practice ingest-seekdb <practice_id>` | Stable | Ingest into the provisioned SeekDB workspace |
| `rosclaw practice ingest-seekdb <practice_id> --seekdb-url <mysql-dsn>` | Stable | Ingest into a real SeekDB/OceanBase server |
| `rosclaw practice query <mode> [filters]` | Stable | Query episodes and distilled knowledge |
| `rosclaw practice export <practice_id> --format <parquet\|lerobot>` | Stable | Export training/evaluation artifacts |

---

## Memory

| Command | Status | Description |
|---------|--------|-------------|
| `rosclaw memory query <query>` | Stable | Query spatiotemporal memory |
| `rosclaw memory physical --body <id> --domain FIXTURE --recent-recordings` | Stable | Find synthetic recordings in the authorized scope |
| `rosclaw memory physical --body <id> --domain <domain> --action-id <id>` | Stable | Read evidence for a specific action |

---

## How / Know / Auto / Darwin

| Command | Status | Description |
|---------|--------|-------------|
| `rosclaw how explain <advice_id>` | Stable | Explain recorded advice |
| `rosclaw how recover <episode_id>` | Stable | Recommend recovery actions |
| `rosclaw how advise --task <id> --failure <id>` | Planned | Advise on a failure |
| `rosclaw how inject --proposal <id>` | Planned | Inject a runtime intervention |
| `rosclaw know compile --episode <id>` | Planned | Compile episode into a TaskCard |
| `rosclaw know search --task <id>` | Planned | Search compiled knowledge |
| `rosclaw auto run --task <id>` | Experimental | Run auto evolution for a task |
| `rosclaw auto status` | Stable | Show evolution status |
| `rosclaw auto champion --task <id>` | Experimental | Show the current champion |
| `rosclaw auto deadends` | Experimental | List dead-end experiments |
| `rosclaw auto run --suite <suite>` | Planned | Run a named auto-evolution suite |
| `rosclaw darwin run --task-id <id> --skill-id <id>` | Research | Run a multi-seed Darwin benchmark |
| `rosclaw darwin list-scenarios --json` | Stable | List available stress scenarios |
| `rosclaw darwin history --task-id <id> --json` | Stable | Read recorded benchmark history |

---

## Exit Codes

Many ROSClaw commands use the following exit codes:

| Code | Meaning |
|------|---------|
| `0` | Success |
| `1` | General error |
| `2` | Invalid usage |
| `10` | Python >= 3.11 missing |
| `11` | Unsupported platform |
| `20` | Package install failed |
| `21` | PEP 668 externally-managed environment |
| `30` | Workspace permission denied |
| `40` | Existing install conflict |

---

## JSON Output

Commands that support `--json` emit structured output for scripting:

```bash
rosclaw doctor --full --json
rosclaw firstboot --yes --json
rosclaw profile current --json
```

---

## See Also

- [QUICKSTART.md](../QUICKSTART.md) — 5-minute quick start.
- [INSTALL.md](../INSTALL.md) — Installation and troubleshooting.
- [docs/SAFETY.md](SAFETY.md) — Safety model.
- [docs/ASSETS.md](ASSETS.md) — Physical-AI Asset Hub.
