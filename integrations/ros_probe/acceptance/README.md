## Isolated simulation

Follow the [navigation fixture and evidence requirements](../../../docs/reports/ros-expert-harness/NAVIGATION_ONLY_SIM_EXECUTION.md#acceptance-boundary)
with a fresh world, controller watchdog, independent observer and a private
loopback rosbridge. The runners use registered MCP handlers with an explicit
SIMULATION mode. The default profile denies these requests. Keep the client
alive for the duration of its actions. Polling status never renews a lease.

Navigation, observation and fault tests need no database. They use the Body
compiled from the fixture URDF and start no other simulator. A packaged Core
must carry its full build commit. The source manifest hashes the loaded Core
files and fixture scripts. A wheel has no Git worktree, so a wheel-only run
cannot satisfy a gate requiring a verified clean checkout.

The full cleaning journey records a verified mission. In the isolated SIM
network, provision a fresh loopback SeekDB database per arm and set
`ROSCLAW_SIM_SEEKDB_URL` in the operator environment for both `run.py` and
`cleaning_acceptance.py`. Use a dedicated role and a separate database name.
The journey never inherits the ordinary workspace database. It fails before
dispatch if the required store is unavailable. After the daemon exits, the
verifier reopens SeekDB, checks five retrieval queries and exports only this
mission to `verified-experience.json`. Use that file as the input to
`memory_reuse.py --source-memory` for historical replay. Older archives
remain readable through the migration adapter.

## External hosts

Use the [ROSClaw Harness plugin](../../../plugins/rosclaw-harness/README.md)
to connect a supported external host to the installed MCP server. Run the
diagnostic and simulation acceptance checks above before qualifying a host
against this environment.

## Passive coverage causal audit

The unchanged coverage/recovery algorithm now records bounded asynchronous
Nav2 feedback, exact consumer offsets at the main-pass boundary, and goal
intervals. `actions/coverage-audit-*.jsonl` is append-only and hash chained;
its separate summary records dropped events and writer errors. An incomplete
audit cannot satisfy the observability acceptance gate. It does not change
canonical coverage, motion policy, deadlines, or the independent observer.

The fixture observes the pinned server's existing coverage plan, field boundary,
planning field and swath debug topics. `plan-events-*.jsonl` preserves every
captured version, its frame, simulation/header time, wall capture time and
orientation. Plans carry no action ID on those ROS topics: the offline auditor
binds them only to an unambiguous serialized daemon goal interval; otherwise
the binding is UNKNOWN. Unexposed internal route/controller stages remain
UNKNOWN. The former overwritten `coverage_path.json` / `navigation_path.json`
are superseded by this event stream.

The daemon freezes public code/config hashes in `source-freeze.json`. This
contains no credentials, ledger secrets or private model reasoning. Dirty
working trees are identified explicitly; historical episodes without the new
events do not acquire invented provenance or phase timestamps.

After the task and fixture have stopped and flushed their audit summaries:

```bash
PYTHONPATH=src .venv/bin/python integrations/ros_probe/acceptance/coverage_audit.py \
  --directory /tmp/ros-expert-run/golden \
  --output /tmp/ros-expert-run/golden-audit
```

The output directory must be new. This read-only tool validates the canonical
artifact hash, reruns the original verifier and reports plan prediction
separately from measured coverage. The plan's ideal brush-on sweep never
enters canonical credit. Missing heading or causal observations remain UNKNOWN,
including old runs' precise phase times. Predicted-but-missed cells are not
automatically called tracking errors. Hash chains reject mutation/reordering
and incomplete trailing records rather than silently repairing them.
