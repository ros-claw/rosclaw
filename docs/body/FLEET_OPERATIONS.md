# Fleet Operations

ROSClaw can host multiple physical or simulated robots in the same workspace.
Fleet operations let you observe and safely coordinate all of them without
issuing any real-motion commands.

## Scope

All fleet commands are read-only or emergency-only:

- `rosclaw body fleet-compat` — aggregate skill compatibility across bodies
- `rosclaw fleet status` — list bodies and their readiness
- `rosclaw fleet stop` — stop local daemons and check registry coverage

There is no fleet-wide motion or execution tool.

## Aggregate skill compatibility

`rosclaw body fleet-compat` discovers every registered body and every skill
manifest under `workspace/skills/`, then runs the body compatibility checker
against each body. The output shows:

- per-body compatible / degraded / blocked / unknown counts
- fleet-level totals
- skills that are `compatible_with_all` bodies
- skills that are `blocked_on_any` body

```bash
rosclaw body create --robot unitree-g1 --name g1-sim
rosclaw body create --robot unitree-g1 --name g1-real
rosclaw body fleet-compat
rosclaw body fleet-compat --json
```

The JSON report uses schema `rosclaw.fleet_compatibility.v1`.

## Fleet status

`rosclaw fleet status` prints a tabular summary of every registered body,
which body is current, and the latest readiness value from each body's
effective body snapshot.

```bash
rosclaw fleet status
rosclaw fleet status --json
```

## Fleet emergency stop

Use the site's physical emergency procedure immediately if a robot may
be moving. The software command sends one stop to each distinct local
socket before reading the registry. It contacts up to 32 daemons at once.
Supply a socket for every robot. The body registry contains no routing
authority and cannot cause a connection to another host.

```bash
rosclaw fleet stop --workspace /srv/robots --json \
  --socket /run/left/rosclawd.sock --socket /run/right/rosclawd.sock
```

Without `--socket`, an explicit workspace selects only its
`run/rosclawd.sock`. Otherwise the usual daemon endpoint applies,
including `ROSCLAW_DAEMON_SOCKET`. There is no multi-host discovery.

Exit zero requires a nonempty registry and one unique daemon per
registered body with current, physically observed stop evidence for
all its targets. Unreachable peers, extra or duplicate identities,
simulation, lost acknowledgements and missing observations produce a
nonzero exit. Inspect `confirmed`, `unconfirmed`, `unexpected`,
`duplicates` and per-socket `results` in request order. These results
cannot authorize motion or clear the stop latch.

## MCP tools

The default `emergency_stop` tool addresses only the connected daemon.
The compatibility profile also provides body inventory and skill checks.

- `list_bodies`
- `get_body`
- `switch_body`
- `list_body_history`
- `check_skill_compatibility`
- `fleet_skill_compatibility`

See `src/rosclaw/mcp/tools/__init__.py` and `CLAUDE.md` for the safety
classification of each tool.

## Dashboard

The dashboard adds a `/body` page that polls `/api/body` and renders the
current body, registry list, and compatibility summary. The WebSocket snapshot
also includes a `body` section.
