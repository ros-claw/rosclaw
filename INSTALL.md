# ROSClaw Installation Guide

For the fastest path, see [QUICKSTART.md](QUICKSTART.md).

## Install the pinned Alpha

The website installer needs Bash, Git, and Python 3.11–3.13 with `venv`. It
builds the pinned official source snapshot in a private virtual environment.
The first boot command creates the workspace and leaves hardware disabled in
the offline profile.

```bash
curl -fsSL https://rosclaw.io/get -o rosclaw-install.sh
bash rosclaw-install.sh
export PATH="$HOME/.local/bin:$PATH"
rosclaw --version
rosclaw firstboot --yes --profile offline --no-telemetry
rosclaw demo run ur5e-reach
rosclaw explain latest
```

Read the version and commit printed by the installer to identify the snapshot.
[GitHub Releases](https://github.com/ros-claw/rosclaw/releases) lists the tagged
Alpha source releases. The [public PyPI entry](https://pypi.org/project/rosclaw/)
is a placeholder. Use an official Git checkout or an explicitly downloaded
ROSClaw release artifact.

### Install a specific source revision

Use a fresh checkout and virtual environment. Replace `COMMIT` with the full
Git SHA for the release or candidate you intend to test.

```bash
git clone https://github.com/ros-claw/rosclaw.git
cd rosclaw
git checkout --detach COMMIT
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
rosclaw --version
```

## Developer Install from Source

If you want to modify ROSClaw itself, clone the repository and use the developer bootstrap.

```bash
git clone https://github.com/ros-claw/rosclaw.git
cd rosclaw
make setup
```

`make setup` is equivalent to:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip wheel setuptools
python3 -m pip install -e ".[dev]"
rosclaw firstboot --dev --workspace .rosclaw --profile offline --no-telemetry --yes
rosclaw doctor --full
```

Run the test suite:

```bash
PYTHONPATH=src pytest tests -q
```

---

## Installer options and troubleshooting

| Setting | Default or behavior |
|---|---|
| `ROSCLAW_INSTALL_ROOT` | `~/.local/share/rosclaw` for source and the virtual environment |
| `ROSCLAW_BIN_DIR` | `~/.local/bin` for the CLI wrapper |
| `ROSCLAW_HOME` | `~/.rosclaw` for first boot and runtime state |
| `ROSCLAW_CHANNEL` | `stable` for the recommended Alpha snapshot, `main` for a pinned experimental snapshot |

If `rosclaw` is missing from PATH, use the wrapper path printed by the installer.
If Python is unsupported, put a Python 3.11, 3.12, or 3.13 interpreter with `venv`
on PATH as `python3`. The installer preserves existing installs. Use a fresh
virtual environment for a side-by-side source trial.

See [First Boot](docs/FIRSTBOOT.md) to configure the workspace and
[Quick Start](QUICKSTART.md#path-b-agent-integration) to connect a coding agent.
