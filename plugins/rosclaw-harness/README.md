# ROSClaw Harness

Use a local coding agent to observe a robot and request, supervise, and verify its
actions through `rosclawd`. The plugin starts a stdio MCP server with the
`harness` tool profile. The server connects to the daemon's Unix socket.

Install ROSClaw Core 1.5 in a virtual environment. From your project directory,
generate both packages with the installed CLI. Use a fresh output directory.

```sh
rosclaw agent plugins dist/host-plugins --project-root .
```

Both packages pin the Python interpreter used by this command. Keep the
environment available. Regenerate the packages if you move the environment.
The optional `--project-root .` adds status, history and action guidance to
`AGENTS.md` and preserves the surrounding text. Omit it to leave the project's
instructions untouched. This command leaves host trust and MCP registration
to the host. Choose either the plugin or `rosclaw agent install` per project
to avoid registering the same server twice.

Pass `--daemon-socket` for a non-default daemon socket and `--workspace` for a
non-default `ROSCLAW_HOME`.

## Codex CLI

For a separate daemon service account, set `ROSCLAW_DAEMON_UID` to its numeric
UID in the environment that starts Codex. First run
`rosclaw daemon security-check --json` in that environment. The plugin and
project stdio configuration forward the variable by name. The plugin also
forwards `ROSCLAW_DAEMON_SOCKET` and `ROSCLAW_HOME` unless you pinned their
paths with the flags above. Regenerate and reinstall older configurations
that omit the UID, then restart Codex.

For a dedicated robot workspace, add `--require-codex-mcp` to the generation
command above. Codex then waits for ROSClaw tools before the first turn, even
on a cold Python installation. If the interpreter disappears or the MCP
server fails to initialize, Codex cannot start a session with that plugin
enabled. Keep the default optional startup on shared hosts. A disconnected
robot daemon still allows MCP startup and read-only diagnostics.

```sh
codex plugin marketplace add "$PWD/dist/host-plugins/codex"
codex plugin add rosclaw-harness@rosclaw-local
```

Open a trusted project and check `/mcp`. Ask the agent to read
`rosclaw://daemon/status` once. For a status-only request, finish with
`daemon_instance_id`, `supervision_state` and the entries in
`daemon_blocker_values`. A null value means the observation is missing or
invalid. If the read fails, quote `error.code` and report the state as
unknown. An operator can run `rosclaw status` locally for socket diagnostics.
Readiness information grants no execution permissions.
On hosts without shell access, read the installed robot skill at
`rosclaw://skills/rosclaw-robot/SKILL.md` on the local stdio server.
Continue with `get_robot_state` and
`list_body_capabilities`. A REAL action requires an exact approval through the
Operator Broker. Use the returned action ID to read the terminal receipt.

### Optional physical memory

Start Codex in an operator-configured environment with `ROSCLAW_MEMORY_SCOPE`
and a scoped, read-only `ROSCLAW_MEMORY_SEEKDB_URL`. Set
`ROSCLAW_PRACTICE_DATA_ROOT` when reading local recordings. Codex forwards
these variables by name to the stdio process. Keep their values out of
manifests and prompts. Restart the host after changing its environment.
An unconfigured scope returns `MEMORY_SCOPE_NOT_CONFIGURED`.

For the newest indexed match, a local stdio client can read the resource
`rosclaw://history/{body_id}/{domain}/{final_state}`. For example,
`rosclaw://history/example-body/SHADOW/FAILED` checks the 20 newest records
for that body and domain in the configured scope. The resource runs the
same audited query and receipt tools. It reports one match, including
`data.receipt` only after the owner and fact digest checks. Review
`data.status` and `data.omissions` for bounded or incomplete results.
If the query has no bound reference, the resource returns
`RECEIPT_FACT_UNAVAILABLE` with the query status and omissions in
`error.details`. The terminal state in the URI is only a filter.
Use `query_memory` directly for other filters or complex body identifiers.

Each episode hit supplies the arguments for `get_execution_receipt`. Use
both the action ID and the fact digest to reconcile a historical result with
the daemon ledger. The daemon must have the corresponding receipt feed scope,
ledger and ownership information. A different ledger or an older offline
import may have no matching projection. Report that gap and keep the
historical result separate. No historical query grants permission to act.

## Claude Code

```sh
claude --plugin-dir "$PWD/dist/host-plugins/claude/rosclaw-harness"
```

Approve the project MCP server where the host prompts. The package uses the
same ROSClaw skill and tools.
