# ROSClaw Quick Start

## Install Core

Use Bash, Git and Python 3.11–3.13 with `venv`. For this preview, work
from the development branch in a fresh checkout. Keep the virtual
environment at its original path. Record `wheel_commit` if you need to
repeat the test.

```bash
git clone --branch refactor/1.5-convergence https://github.com/ros-claw/rosclaw.git
cd rosclaw
bash install.sh
. .venv/bin/activate
rosclaw version --diagnostic --json
rosclaw firstboot --yes --profile offline --no-telemetry
rosclaw doctor --level package
```

The package check works with no daemon or robot. Continue to
[agent integration](#path-b-agent-integration) or add the optional simulation.

## Path A: Local Simulation Only

Run in the activated checkout. ROS and a display are optional.

```bash
bash install.sh --sim
rosclaw demo run ur5e-reach
rosclaw explain latest
```

Check for `SIMULATION`, `COMPLETED` and `TASK_VERIFIED` on the same
receipt. [INSTALL.md](INSTALL.md) covers offline bundles and fixed revisions.

## Path B: Agent Integration

Start from the installed Core environment. For Codex and Claude Code
[generate a host plugin](plugins/rosclaw-harness/README.md) in your project.
Choose a single integration per project. To use project configuration
instead, run these commands at the root of the Git repository you want to
work in.

```bash
rosclaw agent install --project-root . --skip-secrets
rosclaw agent test universal --project-root . --quick --mcp-probe
```

Expect 14 tools. `DAEMON_UNAVAILABLE` means the probe reached the server
but could not connect to `rosclawd`. [Run Core with no device](INSTALL.md#try-core-in-docker-compose)
to explore a disarmed daemon.

Open the same repository in Codex, accept workspace trust, and run
`rosclaw agent doctor codex --project-root .` to check the generated config.
In Claude Code, approve the project MCP server and check it with
`claude mcp get rosclaw`. Start a new agent session and ask it to call
`get_robot_state` and `list_body_capabilities`. Use the local demo in Path A
to verify the optional simulator and its receipt.

If the host lists no ROSClaw tools, check project trust, the executable path in
its config, and the MCP probe output. Run the probe from the environment used
to start the host. For robot operation, the [ROSClaw Harness plugin](plugins/rosclaw-harness/README.md)
provides the action, approval, and receipt tools in Codex and Claude Code.

---

## Path C: Robot Body Setup

Try a bundled Limo profile in a fresh, offline workspace. These commands
read the profile and show which skills meet its requirements. They issue
no motion requests.

```bash
export ROSCLAW_HOME="$(mktemp -d)"
rosclaw firstboot --yes --profile offline --no-telemetry
rosclaw body init --robot limo --name dev_limo
rosclaw body inspect --json
rosclaw skill check --all --json
```

Expect `dev_limo` and an effective Body hash. Blocked skills include their
reason. The bundled Limo Pack supports SHADOW navigation only.
[Review Limo prerequisites](docs/ROBOT_PACKS.md#limo-navigation-checks)
and [Body profiles](docs/body/EMBODIMENT_FORMAT.md) before connecting
a device. Use a subshell for this example if you already set `ROSCLAW_HOME`.

## Path D: Developer Setup

From the 1.5 checkout, install the editable packages and run the tests.

```bash
make setup
make test
```

`make setup` includes the simulation plugin and test dependencies.
See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow.

## Hub Quick Start

Discover, validate, and publish physical-AI assets through the ROSClaw Hub.

```bash
# Validate a local asset
rosclaw hub validate tests/fixtures/hub_assets/hardware_mcp_valid/manifest.yaml

# Start a local fake registry (in a separate terminal)
python -m tests.fixtures.fake_registry.server --port 8787

# Login, sync, and search
rosclaw hub login --registry http://localhost:8787 --token fake-valid-token --insecure-local
rosclaw hub sync
rosclaw hub search g1

# Install, list, and uninstall an asset.
# --yes accepts the license prompt. --allow-real-robot records the asset
# permission request; it does not start a robot or grant execution.
rosclaw hub install rosclaw://hardware_mcp/rosclaw/unitree-g1@1.0.0 --yes --allow-real-robot
rosclaw hub list --installed
rosclaw hub uninstall rosclaw://hardware_mcp/rosclaw/unitree-g1@1.0.0 --yes
```

See [docs/hub/README.md](docs/hub/README.md) for the full Hub documentation and [docs/ASSETS.md](docs/ASSETS.md) for asset definitions.

---

## Troubleshooting

| Symptom | Cause | Solution |
|---------|-------|----------|
| `rosclaw: command not found` | PATH not updated | Run `. .venv/bin/activate` in the checkout |
| `Python >= 3.11 is required` | Old Python | Install Python 3.11+ or `uv` |
| PEP 668 error | Externally-managed environment | Use `bash install.sh` in a fresh checkout |
| Doctor reports missing modules | Dev install incomplete | Run `pip install -e .` from repo root |
| MuJoCo rendering fails | Missing graphics libs | `sudo apt install libglfw3 libglew2.2` |
| Firstboot refuses to overwrite | Existing workspace | Select an empty directory with `ROSCLAW_HOME` and preserve the previous workspace |

---

## Next Steps

- Read [docs/FIRSTBOOT.md](docs/FIRSTBOOT.md) for the complete bootstrap and first boot reference.
- Read [ARCHITECTURE.md](ARCHITECTURE.md) for the runtime architecture.
- Explore `rosclaw sandbox --help` for simulation options.
- Check `rosclaw doctor --full` for optional capability gaps.
- Browse [docs/hub/](docs/hub/) for the asset distribution workflow.
- Dry-run a signed publish with the Hub fixture key:
  `rosclaw hub publish tests/fixtures/hub_assets/skill_valid --dry-run --sign --signing-key tests/fixtures/hub_keys/fixture-private.pem --signing-key-id rosclaw-hub-fixture-v1`.
  `rosclaw hub publish` requires an asset directory. A signed publish also needs a PKCS8 PEM key.
