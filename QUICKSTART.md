# ROSClaw Quick Start

## Path A: Local Simulation Only

In a clean environment with Python 3.11–3.13, `venv`, and Git, install the
website's pinned Alpha snapshot and run the UR5e demo.

```bash
curl -fsSL https://rosclaw.io/get -o rosclaw-install.sh
bash rosclaw-install.sh
export PATH="$HOME/.local/bin:$PATH"
rosclaw --version
rosclaw firstboot --yes --profile offline --no-telemetry
rosclaw demo run ur5e-reach
rosclaw explain latest
```

When installing from this checkout instead of using the pinned installer,
install the simulator explicitly with
`python -m pip install . ./packages/rosclaw-sandbox-mujoco` in your virtual
environment.

The receipt should show `Execution mode: SIMULATION`, `Final state: COMPLETED`,
and `TASK_VERIFIED`. ROS is optional for this demo. To use a specific Git
revision or diagnose an install, see [INSTALL.md](INSTALL.md).

---

## Path B: Agent Integration

Use the project-scoped integration with the installed CLI from Path A. Run the
following from the root of the Git repository you want to work in.

```bash
rosclaw agent install --project-root . --skip-secrets
rosclaw agent test universal --project-root . --quick --mcp-probe
```

Open the same repository in Codex, accept workspace trust, and run
`rosclaw agent doctor codex --project-root .` to check the generated config.
In Claude Code, approve the project MCP server and check it with
`claude mcp get rosclaw`. Start a new agent session and ask it to list the
available ROSClaw demos. The project catalog offers `list_product_demos`,
`run_product_demo`, and `explain_execution` for the simulation workflow.

If the host lists no ROSClaw tools, check project trust, the executable path in
its config, and the MCP probe output. Run the probe from the environment used
to start the host. For robot operation, the [ROSClaw Harness plugin](plugins/rosclaw-harness/README.md)
provides the action, approval, and receipt tools in Codex and Claude Code.

---

## Path C: Robot Body Setup

Link a real or custom robot body so the runtime knows its physical limits.

```bash
# 1. Initialize a body profile
rosclaw body init --robot unitree-g1

# 2. Link an e-URDF model
rosclaw body link-eurdf --body unitree-g1 --eurdf e-urdf-zoo/unitree-g1/main.yaml

# 3. Inspect the effective body model
rosclaw body inspect

# 4. Check skill compatibility
rosclaw skill check --task pick_cube
```

Expected: `rosclaw body inspect` shows the compiled body manual, joints, and limits.

Common failures:

- Body not found — run `rosclaw body init` first.
- e-URDF link fails — verify the e-URDF path and schema.

Next: read [docs/body/EMBODIMENT_FORMAT.md](docs/body/EMBODIMENT_FORMAT.md).

---

## Path D: Developer Setup

Clone the repo and run the test suite.

```bash
git clone https://github.com/ros-claw/rosclaw.git
cd rosclaw
make setup
PYTHONPATH=src pytest tests -q
```

`make setup` is equivalent to:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip wheel setuptools
python3 -m pip install -e ".[dev]" -e ./packages/rosclaw-sandbox-mujoco
rosclaw firstboot --dev --workspace .rosclaw --profile offline --no-telemetry --yes
rosclaw doctor --full
```

`rosclaw doctor --full` reports the status of optional dependencies and hardware integrations.

Common failures:

- Python version error — install Python 3.11+ or use `uv`.
- PEP 668 error — the bootstrapper falls back to a private venv automatically.
- Doctor reports missing modules — run `pip install -e .` from the repo root.

Next: read [CONTRIBUTING.md](CONTRIBUTING.md).

---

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

# Install, list, and uninstall an asset
rosclaw hub install rosclaw://hardware_mcp/rosclaw/unitree-g1@1.0.0 --yes
rosclaw hub list --installed
rosclaw hub uninstall rosclaw://hardware_mcp/rosclaw/unitree-g1@1.0.0 --yes
```

See [docs/hub/README.md](docs/hub/README.md) for the full Hub documentation and [docs/ASSETS.md](docs/ASSETS.md) for asset definitions.

---

## Troubleshooting

| Symptom | Cause | Solution |
|---------|-------|----------|
| `rosclaw: command not found` | PATH not updated | Add `export PATH="$HOME/.local/bin:$PATH"` to shell profile |
| `Python >= 3.11 is required` | Old Python | Install Python 3.11+ or `uv` |
| PEP 668 error | Externally-managed environment | Bootstrapper falls back to private venv automatically |
| Doctor reports missing modules | Dev install incomplete | Run `pip install -e .` from repo root |
| MuJoCo rendering fails | Missing graphics libs | `sudo apt install libglfw3 libglew2.2` |
| Firstboot refuses to overwrite | Existing workspace | Use `--force` or backup and remove workspace |

---

## Next Steps

- Read [docs/FIRSTBOOT.md](docs/FIRSTBOOT.md) for the complete bootstrap and first boot reference.
- Read [ARCHITECTURE.md](ARCHITECTURE.md) for the runtime architecture.
- Explore `rosclaw sandbox --help` for simulation options.
- Check `rosclaw doctor --full` for optional capability gaps.
- Browse [docs/hub/](docs/hub/) for the asset distribution workflow.
- Publish your first asset with `rosclaw hub publish --dry-run`.
