# ROSClaw Harness

Use a local coding agent to observe a robot and request, supervise, and verify its
actions through `rosclawd`. The plugin starts a stdio MCP server with the
`harness` tool profile. The server connects to the daemon's Unix socket.

Build the host packages from the same checkout as the installed ROSClaw wheel.
Use an absolute path to the installed executable.

```sh
python scripts/build_harness_plugins.py dist/host-plugins \
  --executable /absolute/path/to/venv/bin/rosclaw
```

Pass `--daemon-socket` for a non-default daemon socket and `--workspace` for a
non-default `ROSCLAW_HOME`.

## Codex CLI

```sh
codex plugin marketplace add "$PWD/dist/host-plugins/codex"
codex plugin add rosclaw-harness@rosclaw-local
```

Open a trusted project and check `/mcp`. Begin with `get_runtime_status`, `get_robot_state` and
`list_body_capabilities`. A REAL action requires an exact approval through the
Operator Broker. Use the returned action ID to read the terminal receipt.

## Claude Code

```sh
claude --plugin-dir "$PWD/dist/host-plugins/claude/rosclaw-harness"
```

Approve the project MCP server where the host prompts. The package uses the
same ROSClaw skill and tools.
