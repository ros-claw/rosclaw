# Hardware MCP Onboarding

Use `--offline` to discover built-in examples and cached metadata for the
selected Hub. Set `ROSCLAW_MCP_HUB` to include that Hub in `mcp list` online.
Each Hub has a separate cache under `~/.rosclaw/mcp/cache/`. A network error
allows fallback to metadata from the same Hub. Old shared files are ignored.
Remote `owner/repository` entries support planning only. A dry run does not
populate this cache. Bundled identities always resolve locally.

## Commands

### Install a hardware MCP server

```bash
# Preview the plan without mutating the system
rosclaw mcp install unitree-g1 --dry-run --offline

# Machine-readable plan
rosclaw mcp install unitree-g1 --dry-run --offline --json

```

The installation follows these steps.

1. Alias → canonical manifest ID resolution
2. Version solving (exact &gt; lockfile &gt; stable channel)
3. Effective permission check
4. Prerequisite checks
5. Verification of the preinstalled Python distribution, version and module
6. Runtime configuration (`~/.rosclaw/mcp/runtime/<server>.yaml`)
7. `body.yaml` binding (e-URDF profile + binding key)


### Choosing the adapter environment

The bundled Python examples require the exact reviewed wheel in the Core
environment. ROSClaw checks the installed distribution and uses the absolute
Python interpreter in isolated mode. It does not run commands from a manifest.

For a reviewed source, use a signed Robot Pack with `--install-adapter` or a
local checkout. Dependency setup runs only for an explicit source installation.
It creates a new virtual environment under `mcp/installed/<server>/venv-<id>`
for a requirements file or Python project. It runs pip and checks dependency
consistency there. The environment separates packages. Source and build code
still run with the operator's permissions. Review them before installation.

For a disconnected host, prepare the checkout and virtual environment first.
The local directory remains the active source.

```bash
rosclaw mcp install sensor --local-path /opt/reviewed/sensor \
  --venv /opt/adapters/sensor --no-install-deps --offline --json
rosclaw mcp inspect sensor --json
rosclaw mcp health sensor --json
```

`--python` selects a base interpreter. With `--no-install-deps` it selects
the exact existing interpreter. A missing interpreter fails installation.
For a Robot Pack, use `--adapter-python` and `--no-install-adapter-deps`.
Record the paths in `adapter_python` and `managed_environment` when making
backups. A successful upgrade keeps earlier environments so existing processes
can exit. Remove unused environments only after closing all sessions, checking
the active installation and preserving any rollback copy.

### Upgrading an Agent project

Hardware installation leaves the project configuration untouched. ROSClaw 1.5
retires the raw `mcp call` command, the generated `rosclaw-mcp-run` launcher and
hardware-specific Claude registrations. The old `--conflict` and `--skip-claude`
options are retired. Existing files are preserved.

1. Stop using the project for control and close existing adapter sessions. Back
   up the project and its host configuration.
2. Review `.mcp.json` and `.codex/config.toml` for old hardware registrations
   (including `x-rosclaw.managed` and `rosclaw-mcp-run`) and duplicate ROSClaw
   servers. Remove those entries, preserving unrelated servers. Check host-level
   settings separately. Retire unused runner files after removing all references.
3. Run `rosclaw agent install --project-root .` and review the generated configuration.
   Use `rosclaw agent doctor codex --project-root .` or the corresponding Claude
   check. The host uses one ROSClaw harness. Physical actions go through
   `request_guarded_action` and rosclawd.
4. Reinstall previously reviewed adapters if their launch records lack digests.
   Use `mcp inspect` for metadata, `mcp health` to check files and `mcp health
   --full` for a protocol probe. These commands do not authorize motion.

### List available and installed servers

```bash
rosclaw mcp list --offline
rosclaw mcp list --offline --json
```

### Health-check a server

```bash
rosclaw mcp health unitree-g1
rosclaw mcp health unitree-g1 --json
rosclaw mcp health unitree-g1 --full   # handshake and explicit device check results
rosclaw mcp health                     # check every installed server
```

Manifest checks include the following categories.

- `install` — installed manifest, runtime files and server directory
- `protocol` — transport command resolvable, optional `--full` MCP handshake
- `binding` — e-URDF profile installed and `body.yaml` binding key present
- `permissions` — required permissions granted, forbidden permissions not granted
- `agent` — single ROSClaw stdio registration in the project when required by the manifest
- `hardware` / `safety` — listed under `skipped` by default. With `--full` the
  generic runner reports unsupported device probes as unsuccessful.

A failed required check returns `failed` and exit code 1. Skipped checks,
missing declarations and unsuccessful optional checks return `degraded` and
exit code 0 when no required check failed. Git and local-path installations
default to `scope=installation` and check local registration and files without
starting the adapter. Use `--full` to launch a reviewed server for the handshake
and paginated tool discovery (`scope=protocol`). Health reports
cannot establish device readiness or physical stop.

## State files

| Path | Purpose |
|------|---------|
| `~/.rosclaw/mcp/installed.yaml` | Installed server registry |
| `~/.rosclaw/mcp/permissions.yaml` | Granted / denied / pending permission IDs |
| `~/.rosclaw/mcp/lock.yaml` | Locked manifest versions |
| `~/.rosclaw/mcp/runtime/<server>.yaml` | Per-server runtime config |

## Manifests

Manifests are dataclass-based schemas in `src/rosclaw/mcp/onboarding/schema.py`.
Key sections:

- `artifact` — what to install (Python package, Docker image, remote URL)
- `mcp` — transport and server parameters
- `permissions` — required and optional permission declarations
- `body_binding` — keys to write into `body.yaml`
- `eurdf` — required/optional e-URDF profiles
- `health` — checks to run

Golden examples live in `tests/mcp/fixtures/manifests/`.

## Testing

Run the MCP onboarding test suite:

```bash
python3 -m pytest tests/mcp -q
```


## Troubleshooting

| Symptom | Fix |
|---------|-----|
| Preflight fails | Check the required built-in prerequisite. Arbitrary commands are unsupported. |
| Protocol check fails | Verify the installed transport and the pinned adapter source |
| Binding check fails | Link `body.yaml` and confirm it contains the required binding key |
| Agent check fails | Check the harness registration and remove retired project entries |
| Permission check fails | Re-run `rosclaw mcp install <server>` to grant required permissions |

## See also

- `docs/MCP_USAGE.md` — Chinese-language MCP usage guide
- `src/rosclaw/mcp/onboarding/` — implementation
- `tests/mcp/test_cli.py` — CLI-level contract tests

## Checking an installation before launch

The installation record binds the exact runtime file. Source installations also bind
the generated wrapper, and managed Git installations recheck the selected commit and
checkout. The stdio client checks these bindings when opening a session and again
for each call. Reopen the session after any reinstall. A disabled or unregistered
adapter cannot receive new calls. Keep the workspace, local source directory and
Python environment under trusted operator control. These consistency checks do
not authenticate a publisher or approve physical execution.

For a record missing the interpreter binding or runtime hashes, review the source
and reinstall the adapter with the same name and pinned revision before using
stdio. Do not copy a digest from a modified file into the registry. Preserve local
changes and investigate discrepancies before reinstalling. Robot Pack workers
verify their signed manifest, instance and source bindings separately.
