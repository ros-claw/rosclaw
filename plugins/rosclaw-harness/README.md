# ROSClaw Harness

The plugin connects a local coding agent to ROSClaw's daemon-owned robot
tools. Install ROSClaw from the same source revision used to generate the
plugin. The host starts a local stdio MCP process and needs access to the
`rosclawd` Unix socket. Use [Quick Start](https://github.com/ros-claw/rosclaw/blob/main/QUICKSTART.md) for the standalone
MuJoCo demo. The Harness exposes eleven action, state, approval, and receipt
tools. The project-scoped MCP setup also exposes the simulation demos.

## Codex CLI

Run from a checkout containing `scripts/build_harness_plugins.py`. The commands
below use a private environment and Python 3.11–3.13. Use a fresh output directory
when rebuilding.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python scripts/build_harness_plugins.py "$PWD/dist/host-plugins" \
  --executable "$PWD/.venv/bin/rosclaw"
codex plugin marketplace add "$PWD/dist/host-plugins/codex"
codex plugin add rosclaw-harness@rosclaw-local
```

Open a new local Codex session and use `/mcp` to confirm that `rosclaw` exposes
`get_robot_state`, `list_body_capabilities`, and `get_execution_receipt`. For a
running daemon with a configured Body, ask Codex to report the robot state and
its evidence source. `DAEMON_UNREACHABLE` indicates the local service or socket
is unavailable. `SENSE_NOT_CONFIGURED` indicates that the daemon is reachable
and needs a Body observation source. With a non-default socket, pass
`--daemon-socket /absolute/path/to/rosclawd.sock` to the generator.

You can run a simulation in the same environment and use Codex to read its
saved receipt. Install the simulation extra from the checkout and run the demo
before asking Codex to call `get_execution_receipt` for `latest`.

```sh
.venv/bin/python -m pip install '.[sim]'
.venv/bin/rosclaw firstboot --yes --profile offline --no-telemetry
.venv/bin/rosclaw demo run ur5e-reach
```

The receipt should report `SIMULATION` and `TASK_VERIFIED`. If the demo uses a
custom `ROSCLAW_HOME`, pass that directory as `--workspace` to the plugin generator.

This package layout was verified with Codex CLI 0.174.0. If replacing an older
ROSClaw candidate, reinstall it from the generated marketplace. A project or
user-level MCP entry can also be configured with an absolute executable path
and `mcp serve --tool-profile harness` as its arguments.

## Claude Code

Use the Claude Code package from the same build.

```sh
claude --plugin-dir "$PWD/dist/host-plugins/claude/rosclaw-harness"
```

Start with robot state and capabilities. Keep the returned action ID to follow
or cancel the task and read the terminal receipt. A REAL request requires the
operator confirmation flow and a verified integration. For cancellation, report
the request, goal acknowledgment, and physical stop observation separately.

## Pi

Pi 1.7.0 connected over stdio and listed the same 11 tools. From an environment with the installed `rosclaw` command, add the server and check discovery.

```sh
pi mcp add rosclaw --env ROSCLAW_AGENT_CLIENT=pi -- rosclaw mcp serve --tool-profile harness
pi mcp list
```

The ROSClaw Native Agent bundles Pi 0.85.1. Its installed CLI uses a separate integration. Pi 1.7.0 has passed discovery, with the model and real-robot journey pending. See the [Pi MCP documentation](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/mcp.md).

## Python SDK

Direct Python callers and MCP share the daemon path. Keep the async client context open while it owns an action. Use the action ID to query status after reconnecting and use `cancel` for explicit cancellation.

```python
from rosclaw.harness import HarnessClient


async def read_robot():
    async with HarnessClient() as robot:
        return await robot.get_robot_state()
```
