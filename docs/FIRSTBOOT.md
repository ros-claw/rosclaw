# ROSClaw First Boot Guide

## Overview

[Install Core](../INSTALL.md#install-the-15-preview) in your checkout.
First boot prepares a local runtime profile, MCP configuration and
telemetry preferences. The offline example creates a workspace without
starting a daemon or connecting a device.

## Quick Start

```bash
. .venv/bin/activate
rosclaw firstboot --yes --profile offline --no-telemetry
rosclaw doctor --level package
```

Run `rosclaw firstboot` for guided setup. To check daemon prerequisites,
use `rosclaw status --json`. When the daemon is absent it reports
`UNAVAILABLE` and exits with code 1. See the
[installation guide](../INSTALL.md) for additional options.

Installers can call `rosclaw setup bootstrap --json` to initialize the
directory layout and record the installed build. It preserves completed
setup, creates no runtime profile, and never starts the daemon.

### Testing a reviewed wheel

For the 1.5 preview, use the checkout instructions above or supply a
locally verified Core wheel. The repository bootstrapper defaults to
stable packages in the 1.5 series. Until one is published, specify the
wheel explicitly. Use a fresh absolute path for a side-by-side trial.

```bash
export ROSCLAW_HOME="$HOME/.rosclaw-preview"
export ROSCLAW_INSTALL_BACKEND=venv
export ROSCLAW_PIP_SPEC=/absolute/path/to/reviewed-core.whl
ROSCLAW_DRY_RUN=1 bash scripts/get.sh
bash scripts/get.sh
export PATH="$ROSCLAW_HOME/bin:$PATH"
rosclaw version --diagnostic --json
```

The private venv lives inside the selected workspace. Keep the installation
environment and existing launcher intact when updating it. By default
`scripts/get.sh` selects `uv_tool`, then `pipx`, then `venv`. Both tool
managers use their own installation directories and may update an existing
global tool. Follow the PATH instructions printed by the script.
Set `ROSCLAW_PYTHON` for a specific interpreter or `ROSCLAW_VERSION` for
an exact index version. An explicit wheel takes precedence.

## First Boot Wizard (`rosclaw firstboot`)

### Interactive mode (default on a TTY)

The wizard asks for:

- Workspace location (`~/.rosclaw` by default)
- Operating profile: `offline`, `cloud`, or `hybrid`
- Use cases: sandbox, ROS 2, MCP, practice, memory, auto evolution, real-robot precheck
- Default robot: `sim_ur5e`, `turtlebot`, `unitree_go2`, `unitree_g1`, or custom
- Safety level: `strict`, `moderate`, or `relaxed`
- MCP config generation
- Anonymous install diagnostics opt-in

Before writing anything, a summary is shown and you must confirm.

### Non-interactive / CI mode

Use `--yes` to skip prompts. On non-TTY devices `--yes` is automatic.

```bash
rosclaw firstboot --yes \
  --profile offline \
  --robot sim_ur5e \
  --safety strict \
  --no-telemetry
```

### CLI options

| Option | Description |
|--------|-------------|
| `--yes` | Non-interactive mode |
| `--workspace PATH` | Custom workspace path |
| `--profile {offline,cloud,hybrid}` | Default operating mode |
| `--robot ID` | Default robot profile |
| `--safety {strict,moderate,relaxed}` | Safety policy level |
| `--enable-sandbox` / `--disable-sandbox` | Toggle sandbox |
| `--enable-mcp` / `--disable-mcp` | Toggle MCP config generation |
| `--enable-ros2` | Enable ROS 2 mode |
| `--enable-memory` | Enable memory module |
| `--enable-practice` | Enable practice capture |
| `--enable-auto` | Enable auto evolution / Darwin |
| `--dry-run --json` | Preview the requested choices without creating a workspace, running checks or uploading events |
| `--telemetry` / `--no-telemetry` | Opt in to product telemetry or disable it. Disable wins if both are present |
| `--rich-feedback` / `--no-rich-feedback` | Permit or disable manual feedback to the configured recipient. Disable wins in interactive and scripted setup |
| `--dev` | Developer mode (reserved) |
| `--force` | Skip the prompt to merge an existing workspace. Validation still runs |
| `--json` | Structured JSON output |

### Generated files

After first boot, the workspace contains:

```text
~/.rosclaw/
├── config/
│   ├── rosclaw.yaml        # Main runtime profile
│   ├── mcp.json            # MCP server config (if enabled)
│   └── telemetry.yaml      # Telemetry preferences
├── state/
│   └── install.json        # Install metadata + firstboot flags
├── logs/
├── cache/
└── backups/                # Backups of overwritten configs
```

### Updating an existing workspace

Run `rosclaw firstboot --yes --dry-run --json` to check the saved settings
and preview defaults without writing files. First boot keeps the existing
workspace ID, profile, robot and safety level. It merges missing settings
and saves private copies of replaced configuration files in `backups/`.
Use `rosclaw profile use` to change an existing profile.

`rosclaw profile list` shows the supported names, including the existing
`sim` and `ros2` selections. Switching the saved profile does not start
a simulator or connect to ROS. `rosclaw config show` hides recognized
credential fields and omits comments. Review custom settings before sharing
output. Use `rosclaw config edit` to open the original file. The editor
accepts a program and arguments, with no shell expansion.

New workspaces start with the MCP sample and sandbox configuration enabled.
Practice, memory, ROS 2 and auto evolution require an explicit selection.
On subsequent runs, `--yes` keeps these choices unless a corresponding
flag is supplied. Disable wins for MCP and sandbox if both flags are set.
The MCP sample adds the ROSClaw entry only if missing. Check custom
registrations reported by `rosclaw doctor --bootstrap` before using them.
Disabling sample generation leaves the existing file in place.

Setup stops on conflicting install IDs, invalid settings, linked workspace
paths and concurrent setup. The JSON error includes the affected file when
available. For a legacy SQLite workspace, preserve the original and review
`rosclaw memory migrate --help` and the [migration guide](../README.md)
before configuring SeekDB. First boot never imports the data automatically.

Setup checks the installed Core and workspace before recording completion.
Run `rosclaw doctor --full` separately for optional environment checks.

## Product telemetry

All profiles start with product telemetry off. Running first boot again
without opting in also turns it off. An older installation that enabled
telemetry by default needs a new opt-in. Use these controls in the same
workspace as the installation.

```bash
rosclaw feedback telemetry status
rosclaw feedback telemetry off
rosclaw feedback consent --show
rosclaw feedback consent --revoke-all
```

`rosclaw feedback telemetry on` permits local product event recording
and HTTPS uploads to the endpoints in `config/telemetry.yaml`.
Events can include a stable pseudonymous installation ID, versions,
known robot and sensor categories, command names, outcomes, duration
buckets and a daily heartbeat. Custom robot IDs, free text, arguments,
images and raw traces are excluded. Rotate the identifier with
`rosclaw feedback telemetry reset-id`.

The status command checks both the product settings and the local
installation record. Disabling collection leaves earlier local events
in place. It also prevents queued events from being sent while disabled.
Requests already transmitted cannot be recalled. Control feedback and
Practice recordings have separate settings.

### Review manual feedback

Use `rosclaw feedback export --redact --days 7` for a **local** archive.
This includes historical product events and local feedback. Without
`--redact` it contains raw data. Keep it private. Choose a new path for
`--output`. One day means today in UTC. Each export reads up to 64 MiB
of source events across 1 to 366 days.

Manual upload starts disabled. Every category in `config/feedback.yaml`
starts with `local_only: true`. Before sharing, check `upload.endpoint`
and set `local_only: false` only for the enabled categories you want to
send. Preview the eligible feedback with
`rosclaw feedback upload --redact --dry-run --days 7`. This creates a
private local file. Review the contents and the event count. A preview
with zero events cannot be submitted.

The upload contains the current pseudonymous ID, client version, category,
counts, rating, duration and redacted human feedback messages when present.
It excludes old product events, prompts, media, MCAP, raw payloads and
unknown categories. Text filters cannot catch every sensitive detail.
Do not include secrets in a message. If you decide to send, use
`rosclaw feedback consent --rich-feedback` and then
`rosclaw feedback upload --redact --days 7`. The send command reads
current events again. Retries reuse identical bytes and check the consent,
identity and recipient again. A different endpoint needs new consent.
Use `rosclaw feedback consent --revoke-all` to turn off all three permissions.

---

## Profiles

### `offline` (default)

- Cloud sync disabled.
- Telemetry disabled.
- All inference and sandbox runs are local.
- Best for air-gapped robots, labs, and first-time evaluation.

### `cloud`

- Enables cloud options for model serving and sync. Product telemetry requires separate consent.
- Requires API keys to be configured separately via environment variables.

### `hybrid`

- Local sandbox and runtime by default.
- Optional cloud features can be enabled later per module.

---

## Verification

```bash
rosclaw --version
rosclaw doctor                  # Installed Core and local device inventory
rosclaw doctor --json           # The same checks as JSON
rosclaw doctor --bootstrap      # Minimal health check
rosclaw doctor --full           # Complete check
rosclaw doctor --full --json    # Structured report
rosclaw config show
rosclaw profile current
```

### Safe `doctor --fix`

`rosclaw doctor --fix` repairs only safe, local issues:

- Missing workspace directories
- Missing default configs
- Missing `mcp.json`
- Missing PATH shim

Review existing invalid files or linked workspace paths manually. The
repair command preserves user files and reports unresolved errors.

It **never**:

- Uses `sudo`
- Installs system packages
- Connects to a real robot
- Uploads data
- Enables cloud/telemetry without opt-in

---

## Simulation Demo

After first boot, add the optional simulator from the activated checkout.

```bash
bash install.sh --sim
rosclaw demo run ur5e-reach
rosclaw explain latest
```

List available robots:

```bash
rosclaw robot list
```

---

## Developer Install

To hack on ROSClaw itself:

```bash
git clone --branch refactor/1.5-convergence https://github.com/ros-claw/rosclaw.git
cd rosclaw
make setup
```

`make setup` creates a local venv, installs the package in editable mode, and runs `rosclaw firstboot` in dev mode.

Run tests:

```bash
make test
```

---

## Troubleshooting

| Symptom | Cause | Solution |
|---------|-------|----------|
| `rosclaw: command not found` | PATH not updated | Run `. .venv/bin/activate` in the checkout |
| `Python >= 3.11 is required` | Old Python | Install Python 3.11+ or `uv` |
| PEP 668 error | Externally-managed environment | Bootstrapper falls back to private venv automatically |
| Doctor reports missing modules | Dev install incomplete | Run `pip install -e .` from repo root |
| WSL `/mnt/c` warning | Cross-filesystem install | Use default `~/.rosclaw` inside WSL |
| Firstboot refuses to overwrite | Existing workspace | Keep the original and select a new `ROSCLAW_HOME` |

---

## Safety Notice

ROSClaw is research infrastructure for physical AI. First boot writes local configuration.

- No model output directly controls a robot during installation.
- Real-robot capabilities require explicit opt-in after first boot.
- Always test in simulation before running on hardware.
- Keep emergency stop systems engaged and use human supervision.

**ROSClaw does not replace certified industrial safety systems.**

---

## See Also

- [INSTALL.md](../INSTALL.md) — Detailed installation options.
- [QUICKSTART.md](../QUICKSTART.md) — 5-minute quick start.
- [ARCHITECTURE.md](../ARCHITECTURE.md) — 14 Engineering Iron Rules.
- [docs/ROS_INTEGRATION_TESTING.md](ROS_INTEGRATION_TESTING.md) — Cross-version ROS test notes.
- [CLAUDE.md](../CLAUDE.md) — Project onboarding for Claude Code.
