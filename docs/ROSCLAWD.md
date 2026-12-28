# rosclawd Control Plane

`rosclawd` is the experimental local daemon boundary for ROSClaw physical
actions. CLI, MCP, SDK, and Agent processes are northbound clients. The daemon
owns Agent Sessions, the action queue, daemon-issued permits, renewable Action
Leases, Adapter worker supervision, driver/executor registration,
emergency-stop latch, execution receipts, and authenticated restart ledger.

```text
Codex / Claude Code / OpenClaw / operator CLI
                     |
              MCP / DaemonClient
                     |
      protected AF_UNIX socket + SO_PEERCRED
                     |
                  rosclawd
                     |
 Body -> Permit -> Policy -> Lease -> Executor -> ACK -> Verify -> Receipt
```

## Current Boundary

The current implementation provides:

- a versioned, length-bounded Unix-socket protocol;
- a fixed upper bound on concurrent client connections and per-request
  timeouts, preventing an Agent from creating unbounded daemon threads;
- kernel-authenticated peer PID/UID/GID using `SO_PEERCRED`;
- an exact RPC allowlist, with no arbitrary import, ROS publish, serial write,
  driver registration, or executor registration operation;
- a bounded action queue and idempotent action IDs;
- UID-bound Agent Sessions with explicit Body/Capability scope, monotonic
  heartbeat expiry, and permit revocation on loss;
- immutable action Deadlines, renewable Action Leases, required stop
  capabilities, and explicit orphan policies that default to
  `STOP_ON_CLIENT_LOSS`;
- rejection of already-expired actions and a second Deadline/Lease gate before
  queued work can reach an executor;
- a 50 ms supervision watchdog that expires Sessions and Action Leases without
  depending on the durable database;
- a bounded subprocess Worker manager with line/message limits, heartbeat
  timeout, restart budget, process-generation identity, and permit invalidation
  after a worker generation changes;
- every process generation starting `DISARMED`, with daemon-UID-only arm/disarm
  operations and no automatic physical-action resume;
- daemon-owned, peer/body/snapshot/capability/action-intent-bound, expiring
  permits with no wildcard capability;
- rejection of caller-forged `authorization.approved=true`;
- emergency stop outside the normal action queue;
- truthful queued-action cancellation and terminal receipts;
- an append-only SQLite event ledger with an HMAC forward chain, a separately
  signed head, and daemon-private file permissions;
- durable permit registration/consumption and action/receipt replay protection
  across process restarts;
- bounded runtime action retention backed by lazy durable-history lookup;
- restart recovery that cancels undispatched work and treats interrupted REAL
  outcomes as unknown, requests E-Stop, and requires operator review;
- refusal to replace files, symlinks, live sockets, or unresponsive sockets;
- MCP action and emergency tools that call the daemon instead of constructing a
  physical Runtime in the Agent process.

An unconfigured daemon loads no hardware Integration or REAL executor. A
configured, signed Robot Integration may be loaded only on the daemon side;
the current built-in RealSense path is perception-only and no production
actuator Integration is claimed.
REAL actions therefore fail closed unless a trusted daemon-side integration
validates its Body policy, calibration, mapping, and action limits before it
registers an executor. Pack loading and executor registration are not exposed
to client RPC. Exact Permit issuance is a separate daemon-UID-only operator
operation; an Agent UID can reach the method through the protected socket but
is rejected by kernel-authenticated peer credentials.

## Development Mode

Run the daemon in one terminal:

```bash
export ROSCLAW_HOME=/tmp/rosclaw-daemon-dev
rosclawd --robot-id sim_ur5e --log-level INFO
```

Inspect it from another process:

```bash
rosclaw daemon status --json
rosclaw daemon session-create \
  --session-id agent-session-1 \
  --actor-id codex-1 \
  --agent-framework codex \
  --body sim_ur5e \
  --capability sandbox.reach \
  --ttl-ms 10000 \
  --json
rosclaw daemon emergency-stop --reason "operator test" --json
rosclaw daemon stop --json
```

### Lifecycle commands in 1.5

`rosclaw run`, `rosclaw start` and `rosclaw runtime start` use the same
foreground server and arguments as `rosclaw daemon serve`. Use
`ROSCLAW_HOME` for the workspace and `--socket` for an explicit endpoint.
Select the robot with `--robot-id` and configure its installed Robot Pack.
The previous standalone Runtime flags and in-memory Swarm and Team schedulers
have been retired. Historical team payloads keep their versioned contracts.

`rosclaw runtime status --json` queries the daemon. `rosclaw status` keeps
its product summary. `rosclaw stop` and `rosclaw runtime stop` use
`daemon stop`. These commands ignore legacy `runtime.pid` files.
The service owner alone can request shutdown. A `shutdown_requested`
acknowledgment means the request was accepted. Check the service supervisor
for process exit and independent telemetry for physical rest. For an emergency
use the site's physical stop procedure and the dedicated emergency-stop path.
`rosclaw restart` exits with a migration message. Check stop and recovery
state before an explicit start using the original service configuration.

The local example above demonstrates process separation, protocol behavior, and fail-closed dispatch.
When both processes use the same Unix UID, it is **not** a privilege boundary
and must not be treated as a non-bypassable real-hardware deployment.

Each daemon generation reports `DISARMED`. Only the service UID may arm it,
after recovery review and site preflight:

```bash
sudo -u rosclaw-hw rosclaw daemon arm \
  --reason "operator preflight and controller deadman verified" --json
```

The default MCP server requires an already armed daemon and a pinned
service UID for REAL requests. An enrolled operator reviews the exact
action in an independent terminal. The daemon checks the challenge,
current Body, watchdog and capability readiness before issuing the permit.
The decision, arm and exact permit have separate audit records.

An action ID belongs to one immutable request. Retry the original envelope,
including its deadline, or query the original ticket when an acknowledgement
is lost. A retry with a different session, authorization, execution mode or
payload returns `ACTION_ID_CONFLICT`. This includes changes to JSON value
types. Cancellation is directed to the executor selected at admission even
if its capability is registered again. A cancellation request is acknowledged
separately from terminal evidence and physical stop observation.

An explicit SHADOW approval rehearsal records and consumes a single
SHADOW-bound permit. Approval and its rollback leave arming unchanged.
The rehearsal cannot clear an E-Stop or substitute for REAL authorization.
Ordinary SHADOW requests do not require operator review. Session and
watchdog stop policies still apply to both paths.

Arming is not a Permit and does not bypass per-action authorization. Disarm,
Session loss, Action Lease expiry, Adapter generation change, and daemon close
all request a coordinated safety stop. A controller-side deadman and physical
E-Stop remain mandatory because a hung or killed daemon cannot protect itself.

## Operator Permit Issuance

The Agent first creates a scoped Session and writes an unapproved canonical
`ActionEnvelope` proposal. After reviewing that exact file and the physical
workspace, an operator may issue one Permit as the rosclawd service UID:

```bash
sudo -u rosclaw-hw rosclaw daemon permit-issue proposed-action.json \
  --principal-id operator-shift-a \
  --target-uid "$(id -u AGENT_USER)" \
  --expires-in 60 \
  --reason "reviewed body, limits, workspace, and controller deadman" \
  --json
```

The daemon accepts issuance only when all of the following are true:

- the durable ledger is healthy and restart recovery is clear;
- this daemon generation is `ARMED` and its E-Stop latch is clear;
- the target UID owns an active Session matching actor, Body, and Capability;
- the action is explicitly `REAL`, has an unexpired Deadline and Body Snapshot;
- the exact Capability has a daemon-side `REAL` executor.

When using a Robot Pack, read the capability's `input_schema` and
`required_evidence` from `list_body_capabilities`. Use those exact argument
types and evidence level in SHADOW and REAL. The built-in camera requires
`PHYSICALLY_OBSERVED`. Limo requires `TASK_VERIFIED`. Both require
`fail_closed=true`. An integer field such as `volume_percent` accepts `18`
and rejects `18.0`. Approval never adjusts your request.

The harness checks the signed contract before asking for confirmation.
rosclawd checks new proposals, permits, submissions and worker dispatch.
An unsupported schema, an evidence mismatch or an invalid argument blocks
the action. Retry an uncertain submission with its exact original payload
and action ID. Changing a numeric type changes the physical intent.
An existing receipt remains queryable after a Pack change.

The Permit is bound to the target UID, Session, Body, snapshot, Capability,
action arguments and constraints, operator principal, current daemon trust
generation, and the earlier of its requested expiry or action Deadline. It is
single-use and its TTL is limited to 1..300 seconds. The response contains an
`authorized_action` copy with daemon-generated authorization fields; transfer
that object to the target Agent through an operator-controlled file or pipe.
Do not paste Permit IDs into prompts, manifests, source control, or chat logs.
The Agent submits `authorized_action` with `request-action` or the guarded MCP
tool and cannot issue or widen its own Permit.

### Reading a previously captured RGB-D image

The camera skill and MCP expose a verification report. Exporting the actual
color and depth PNGs is disabled by default. Images may contain sensitive
information. To allow a local application to retrieve its own captures, add
`--rgbd-export-uid NUMERIC_UID` to the daemon startup options. Every process
under that account can then read its captures, including historical frames
while the original binding and files are still valid. Use a dedicated account.
Remove the option and restart to disable further exports.

`DaemonClient.read_rgbd(action_id, body_id)` returns the verification report
and two PNG byte strings keyed by `color` and `depth`. It does not start a
camera or accept file paths. Both the configured UID and action owner must
match the kernel peer credentials. Daemon administrators have no override.
Each request for up to 512 KiB checks the current Pack and the original files
against the receipt. Each PNG is limited to 32 MiB. The client verifies the
hashes again after reassembly. For `EVIDENCE_BUSY`, retry the read using the
same IDs. Large exports can require repeated decoding. Run them outside the
control loop and protect any copies you keep.

### Operator Broker pending confirmation

Use the [operator enrollment and review instructions](OPERATOR_BROKER.md).
Pin the daemon UID on the Agent and operator accounts. A pinned cross-UID
client uses a daemon-owned proposal even on a host supporting elicitation.
The operator runs `rosclaw operatord review PROPOSAL_ID` in an independent
foreground terminal. Keep the Agent's MCP process alive to supervise the
originating action. Operator authority comes from the enrolled UID and
the signed challenge. A verified decision receipt establishes the decision
only. Check the action and execution receipt separately.

For `APPROVAL_PENDING`, save `proposal.request_id` and `proposal.daemon_instance_id`.
Pass them as `request_id` and `expected_daemon_instance_id` to `get_approval_status`
or `cancel_approval`. Withdrawal requires both. If the reply is lost, query the
original pair. Never substitute the current daemon ID or retry the withdrawal.

The Agent can use `get_approval_status` and `cancel_approval` on its own
proposal. `operatord start` supports trusted same-account development with
a form-capable host. Never grant that socket or signing identity to an Agent
in a hardware deployment.

## Adapter Worker Isolation

Registered long-running Adapter workers use newline-delimited JSON over private
pipes. Each launch has its own first-ready reply, connection ID and heartbeat
deadline. The start reply describes the launch at first readiness. Query
worker status for current health and compare the connection ID. An exit before
readiness interrupts that launch even if the next process becomes ready.

An explicit degraded report, protocol failure, lost heartbeat, exit or operator
stop invalidates the connection. The daemon requests a safety stop and revokes
outstanding permits even if the restart budget is exhausted. Each process is
monitored independently. A replacement needs confirmed termination and a
remaining restart allowance. It cannot clear the stop latch. A process exit
alone provides no physical standstill evidence. One-shot action workers such as
the Limo fixed worker stay outside this restart policy.

`rosclaw daemon worker-status [WORKER_ID] --json` inspects registered workers.
The daemon fences REAL dispatch and reports `ESTOPPED` as soon as it requests
an emergency stop. A failed stop channel still leaves that fence in place.
`emergency_stop_requests` counts daemon requests, including recovery and
shutdown. `emergency_stop_in_flight` counts calls awaiting a return or error
from Runtime. A zero count gives no information about driver activity or
physical motion. `emergency_stop_latched` and `emergency_stop_generation`
reflect Runtime itself, including stop events sent directly to Runtime. Use
the individual stop receipt to inspect acknowledgements and observations.

Each stop driver has at most one outstanding call. Another request still
reaches the other drivers. A busy target reports `STOP_IN_FLIGHT`, without
borrowing any observations. A timeout ends the wait. It cannot kill a
driver thread. During shutdown the process retains the local device claim
until the last outstanding call returns or the process exits. The dispatcher
keeps private snapshots for the last 256 explicit request IDs and a separate
256 automatically generated IDs in this Runtime. These observations are
volatile and cannot authorize motion. Event listeners receive ordered,
best-effort request and receipt pairs after dispatch. The mirror queue holds
64 pairs. Check `emergency_stop_notifications_dropped` for gaps.

`PHYSICALLY_VERIFIED` requires a REAL acknowledgement and a named witness
for every target. The generic contract requires finite zero velocity readings
with an offset-aware `observed_at` after the driver call began and no later
than its return. Per-device tolerances and sustained standstill assessment
belong to the qualified adapter. A generic serial state packet has no command
identity and supplies no such evidence. A SIMULATION witness reports
`SIMULATION_VERIFIED` and `simulation_stop_observed`, with `stopped` and
`physical_stop_observed` both false.

The SDK correlates each stop reply with a fresh `stop_call_id`, its reason
and its source. This identifier is only echoed and never deduplicates a new
stop. The connected daemon stops its own targets immediately. A requested
robot name cannot route a request to another device. Check `robot_id` and
`daemon_instance_id` in the reply. A mismatch reports `STOP_TARGET_MISMATCH`.
Older replies without correlation or per-target observations cannot confirm
a physical stop. A lost reply reports `OUTCOME_UNKNOWN`, with
`request_dispatched` set to null. The MCP tool sets `isError` when physical
stop is unconfirmed and keeps available observations in `data`.

If ordinary client slots are full, rosclawd accepts up to four extra
connections on the same protected socket. Only `safety.emergency_stop`
can dispatch on those connections. Each reserved request must fit in
16 KiB and arrive within 250 ms or the configured shorter frame timeout.
MCP gives stops four dedicated RPC slots independent of its default
worker pool. Cancelling a caller cannot cancel a stop already admitted.
The separate diagnostic audit sink has a 100 ms wait limit and can skip
records under pressure. The daemon action ledger remains synchronous.
All software paths have finite capacity. If a stop is unconfirmed, use
the site's physical emergency procedure immediately.

Worker start/stop/restart commands are daemon-UID-only. Worker registration and
raw protocol access are not Agent RPC operations. RealSense MCP stdio uses the
same fail-closed process principles with bounded stdout/stderr and strict
JSON-RPC response IDs.

## Device ownership

Before driver registration or interrupted-goal recovery, a control daemon
claims the device type and serial. A Limo daemon also claims its ROS master
host and port because the worker uses shared topics. Changing the instance ID,
socket, user or workspace does not create another control slot. A dedicated
observation-only daemon has no executors and takes no control claim.

`DEVICE_ALREADY_OWNED` means a matching claim is busy. Check the existing
daemon, keep its stop path available and resolve outstanding actions before
switching. A pathname socket file is unrelated to this claim.

This local exclusion uses [Linux abstract Unix sockets](https://man7.org/linux/man-pages/man7/unix.7.html)
within one [network namespace](https://man7.org/linux/man-pages/man7/network_namespaces.7.html).
It handles loopback aliases and the default ROS port. It cannot arbitrate
across machines, separate network namespaces, arbitrary DNS aliases or
unmanaged drivers. Keep one controller owner and enforce access at the
device and network boundaries. Ownership release conveys no stop evidence.

## Durable Ledger and Restart Recovery

By default, rosclawd creates these daemon-private files:

```text
$ROSCLAW_HOME/state/daemon/ledger.sqlite3
$ROSCLAW_HOME/state/daemon/ledger.sqlite3.writer
$ROSCLAW_HOME/state/daemon/ledger.sqlite3.anchor
$ROSCLAW_HOME/state/daemon/ledger.key
```

The directories must be owned by the daemon UID and deny group/world access;
the files must be regular, non-symlink files with mode `0600`. Paths can be
overridden with `--ledger` / `ROSCLAW_DAEMON_LEDGER` and `--ledger-key` /
`ROSCLAW_DAEMON_LEDGER_KEY`.

Each ledger admits one writer. The empty `.writer` file holds a
[process lock](https://man7.org/linux/man-pages/man2/flock.2.html) while the
database is writable. Leave that file in place even after a crash. If startup
reports `LEDGER_ALREADY_OWNED`, check the existing daemon. Running a read-only
export does not acquire this lock. Use a private local filesystem and keep the
database, anchor and key together when backing up a stopped daemon.

The ledger records permit registration and consumption before REAL dispatch,
action submission before scheduling, action start before authorization and
dispatch, and the terminal receipt. Startup verifies SQLite integrity, every
event HMAC, the forward chain, and the signed head before the daemon loads a
Robot Pack or opens its socket. A failed or uncertain ledger write locks out
new actions for that process.

On restart:

- a previously terminal action and receipt remain queryable and action IDs stay
  immutable;
- a queued action is sealed `CANCELLED` without claiming dispatch;
- an interrupted non-REAL action is sealed `FAILED`;
- an interrupted REAL action is sealed `FAILED` with physical outcome unknown,
  E-Stop is requested, and new REAL work is blocked;
- pending REAL recovery requests E-Stop again on every restart;
- pending review action IDs are cumulative across repeated recovery attempts
  and are removed only by one acknowledgement covering the complete set.

As the rosclawd service UID, read `rosclaw daemon status --json` and inspect
every pending action ID, its receipt, the robot state and external evidence.
Keep the physical E-Stop engaged. Use the **same report's** `recovery_review_id`
as REVIEW_ID. A restart or a change to the pending set invalidates the review.
In that case review the full list again. Never automatically refresh the ID.
Upgrade the client and daemon together. The legacy unbound RPC is disabled.

```bash
sudo -u rosclaw-hw rosclaw daemon acknowledge-recovery \
  --review-id REVIEW_ID --reason "reviewed interrupted action and physical state" --json
```

During pending restart recovery the daemon reports `real_armed=false` and
`supervision_state=ESTOPPED`. The stop latch remains visible even after
acknowledgement. The arming flag alone never authorizes execution.

Acknowledgement removes the recovery gate only. It does not rewrite the unknown
receipt, clear the Runtime E-Stop latch, or prove a physical stop.

This is a machine-local integrity boundary, not an external audit witness. A
root or daemon-state owner that can read the HMAC key can forge history, and an
attacker that replaces the database and signed anchor together can roll both
back. TPM-backed keys, monotonic counters, remote transparency logs, ledger
compaction/materialized snapshots, and long-history startup bounds remain
future work. Keep independent hardware/controller logs for production evidence.

## Production User Boundary

The reference unit is
[`deploy/systemd/rosclawd.service`](../deploy/systemd/rosclawd.service). It
assumes:

- service user: `rosclaw-hw`;
- client group: `rosclaw-agent`;
- agent users are members of `rosclaw-agent`, but not `dialout`;
- only `rosclaw-hw` receives device groups and vendor credentials;
- socket: `/run/rosclaw/rosclawd.sock`, owner `rosclaw-hw`, group
  `rosclaw-agent`, mode `0660`;
- runtime directory mode `0750`, never writable by the client group.
- state directory mode `0700` and service umask `0077`, so daemon evidence and
  credentials are not readable by the client group.

Example host setup, to be reviewed by the robot operator:

```bash
sudo groupadd --system rosclaw-agent
sudo useradd --system --home-dir /var/lib/rosclaw \
  --gid rosclaw-agent --shell /usr/sbin/nologin rosclaw-hw
sudo usermod --append --groups rosclaw-agent AGENT_USER
sudo install -D -m 0644 deploy/systemd/rosclawd.service \
  /etc/systemd/system/rosclawd.service
sudo systemctl daemon-reload
sudo systemctl enable --now rosclawd

# Configure these in the Agent/MCP service environment, not in a prompt.
export ROSCLAW_DAEMON_SOCKET=/run/rosclaw/rosclawd.sock
export ROSCLAW_DAEMON_UID="$(id -u rosclaw-hw)"
rosclaw daemon security-check --json
```

The service starts with `DevicePolicy=closed`; it cannot touch a robot until an
operator allowlists the exact device. For example:

```ini
# /etc/systemd/system/rosclawd.service.d/rh56-device.conf
[Service]
DeviceAllow=/dev/ttyUSB0 rw
```

Apply a stable `/dev/serial/by-id/...` binding in the robot configuration even
when the cgroup rule must name the resolved kernel device. Do not use a broad
`DevicePolicy=auto` override merely to make startup pass.

### LIMO PulseAudio bridge

The LIMO audio workers use a second PulseAudio Unix socket at
`/run/rosclaw/pulse/native`. Because `/run` is cleared on every boot, creating
that socket manually is not persistent. Install both reference files so the
directory exists before the desktop PulseAudio session starts:

1. Create a dedicated `rosclaw-audio` group containing only `rosclaw-hw` and
   the desktop account that owns PulseAudio. Do not add Agent-only users.
2. Replace `LIMO_OPERATOR` in
   [`deploy/tmpfiles.d/rosclaw-limo-pulse.conf.example`](../deploy/tmpfiles.d/rosclaw-limo-pulse.conf.example),
   install it under `/etc/tmpfiles.d/`, and run `systemd-tmpfiles --create`.
3. Merge
   [`deploy/pulse/rosclaw-limo-default.pa.example`](../deploy/pulse/rosclaw-limo-default.pa.example)
   into that operator's `~/.config/pulse/default.pa`, then restart the user
   PulseAudio service or log in again.
4. Add `rosclaw-audio` to the daemon's `SupplementaryGroups` and configure
   `ROSCLAW_LIMO_PULSE_SERVER=unix:/run/rosclaw/pulse/native` in the protected
   daemon environment.

The bridge uses anonymous Pulse authentication because the isolated daemon
cannot read the desktop user's cookie. Access is instead restricted by the
inner directory's `0750` mode and dedicated group. A missing bridge must fail
before playback; workers must not silently switch to the desktop user's
private socket.

Store vendor credentials in `/etc/rosclaw/rosclawd.env`, readable only by root
and `rosclaw-hw`. Do not put them in project files, `.mcp.json`, Agent
environment, prompts, or receipts.

## ROS 2 and DDS

A Unix socket does not stop an Agent user from publishing directly to a
network-visible ROS 2 graph. A non-bypassable ROS deployment also requires:

1. a dedicated SROS2 enclave for `rosclawd`;
2. `ROS_SECURITY_ENABLE=true`;
3. `ROS_SECURITY_STRATEGY=Enforce`;
4. a signed, default-deny permissions policy that grants command-topic and
   command-service writes only to the daemon enclave;
5. an Agent enclave that permits only the required read/discovery surface;
6. CA private keys and daemon enclave private keys outside the Agent account.

ROS 2 documents signed topic access controls in its
[official access-control tutorial](https://docs.ros.org/en/ros2_documentation/kilted/Tutorials/Advanced/Security/Access-Controls.html).
Without enforced DDS permissions or equivalent host/network isolation,
`rosclawd` is a preferred path, not a complete anti-bypass boundary.

## Verification

Run:

```bash
scripts/acceptance/daemon_blackbox.sh
rosclaw daemon security-check --json

# These require ROSClaw installed from a wheel outside a protected user home.
ROSCLAW_ACCEPTANCE_PYTHON=/opt/rosclaw/bin/python \
  scripts/acceptance/daemon_cross_uid.sh
ROSCLAW_ACCEPTANCE_PYTHON=/opt/rosclaw/bin/python \
  scripts/acceptance/daemon_systemd.sh
```

`security-check` returns success only when:

- daemon and client PIDs differ;
- daemon and client UIDs differ;
- `ROSCLAW_DAEMON_UID` pins the kernel-authenticated daemon peer;
- the daemon owns the socket and its protected runtime directory;
- the Agent reaches the socket through the configured client group, while the
  socket and directory remain non-world-accessible and non-client-writable;
- the durable ledger is healthy and its database, anchor, and key are not
  readable or writable by the Agent UID;
- the Agent is not in `dialout`;
- the Agent cannot read/write detected serial devices.

`daemon_cross_uid.sh` uses two existing low-privilege Linux accounts, rejects a
source-tree import, verifies daemon-only RPC denial and forged REAL denial, and
restarts the daemon to prove durable ownership and Receipt recovery.
It requires passwordless `sudo` plus util-linux `setpriv` to enter the test UIDs
without changing the host's account database.
`daemon_systemd.sh` additionally launches a transient service with the reference
`DevicePolicy`, directory modes, empty capability set, and filesystem hardening.
Neither script creates users or accesses hardware. They do not prove a site's
SROS2 policy, vendor-credential isolation, exact device/CAN ACLs, network
firewalls, or physical E-stop; those remain deployment acceptance items.

The daemon protocol relies on Linux pathname socket permissions and peer
credentials described by
[`unix(7)`](https://man7.org/linux/man-pages/man7/unix.7.html).

## Operational Semantics

- `request_action` returning `ok=true` means rosclawd processed the request.
  Read the embedded receipt; it may correctly be `BLOCKED` or `FAILED`.
- Agent-facing MCP requests default to `SHADOW` when `execution_mode` is
  omitted. REAL must always be explicit and independently permitted.
- MCP audit logs recursively redact permit IDs and credential-like fields and
  are written under a `0700` directory to a `0600` file.
- Action IDs are immutable. Reusing an ID with changed content is rejected, and
  status, receipt, and cancellation are restricted to the submitting peer UID
  or the daemon service UID.
- Every action belongs to one Agent Session and has a finite Deadline plus a
  renewable Lease. `renew-action` also heartbeats the Session. If renewal stops,
  the watchdog terminalizes the action and requests safety stop according to
  its orphan policy; `CONTINUE_UNTIL_DEADLINE` is allowed only for bounded work.
- Closing or losing a Session revokes its unused permits, prevents queued work
  from dispatching, and records a Session terminal event. A Session or Lease
  from an earlier daemon process is never restored as active.
- A REAL permit is rejected if the Agent changes its arguments, body snapshot,
  explicit capability, execution mode, deadline, expected effect, or
  verification policy.
- Supply the original ticket's `action_ref` as `expected_action_ref` to
  `cancel_action`, `track_action_lease` and manual `renew_action_lease`.
  For deferred review, match the original proposal ID, daemon instance and
  creation time, then take `proposal.action_ref` from `get_approval_status`
  once submitted. This links the approval to the admission and leaves the
  signed pre-dispatch decision unchanged. Both CLI commands require
  `--expected-action-ref`. Upgrade the daemon and clients together. The daemon
  rejects ID-only cancellation and renewal. Clients never fall back to these
  older methods. The reference cannot replace the Unix ownership check.
  After `OUTCOME_UNKNOWN`, read the original ID and reference before acting.
- `cancel_action` seals queued work before dispatch. Running work may
  support cancellation through its executor or a pending publication barrier.
  A `cancel_requested` response leaves the action running until its terminal
  receipt arrives. The daemon fences first publication before calling an
  executor outside the scheduler lock. A definite refusal after dispatch
  leaves the original execution limits in force. An exception, invalid reply
  or failure to acknowledge within 250 ms requests a safety stop. The deadline
  bounds only the local callback. It does not measure physical stopping time.
  If motion may still be active, use `emergency_stop`.
- `emergency_stop` bypasses the action queue, but software ACK is not physical
  stop evidence and does not replace a certified E-stop. The daemon and ROS
  compatibility CLIs return a nonzero status unless physical stop observation
  is present.
- Stopping rosclawd latches E-stop, rejects new work, waits for active daemon
  work, stops Runtime, and removes only the socket inode it created.
- Permit use counts, immutable action IDs, transitions, and terminal receipts
  survive restart in the authenticated ledger. Runtime memory is bounded and
  may evict terminal records. Older records remain queryable from the ledger.
- Terminal receipts are committed before their JSON copies and event
  notifications. These copies run outside action workers on a bounded queue.
  `get_runtime_status.receipt_mirror` reports queued work, whether the worker
  is running, and cumulative dropped and failed copies for this process.
  If a listener stalls, the queue fills, a file is missing or the daemon
  exits during publication, read `get_execution_receipt` by the original
  action ID. Never submit another motion to recover a missing notification.
- Startup currently verifies and replays the complete ledger. Operators must
  monitor ledger growth; automatic compaction and archival are not implemented.
- Running without a durable ledger remains supported only for direct component
  tests and embedded development. In that mode REAL history is retained in
  memory and fails closed with `ACTION_HISTORY_FULL`; it is not restart-safe.

## MCP Tools

The default [Agent tool contract](../AGENTS.md) provides these operations.

| Tool | Meaning |
|---|---|
| `get_runtime_status` | Daemon identity, queue, drivers, executors, permits, and latch |
| `get_robot_state`, `list_body_capabilities`, `describe_capability` | Discover a body and check readiness |
| `query_memory` | Read scoped physical history and evidence references |
| `request_action` | Submit SHADOW intent |
| `request_guarded_action` | Request operator approval and submit one exact REAL action |
| `get_approval_status`, `cancel_approval` | Check or withdraw a pending proposal |
| `get_action_status` | Read queue state and terminal receipt |
| `cancel_action` | Cancel queued work or request cancellation where supported |
| `emergency_stop` | Request a stop and check physical evidence |
| `get_execution_receipt`, `explain_execution` | Check the outcome and interpret the evidence |

No default MCP tool can register a driver,
register an executor, issue a permit, publish an arbitrary topic, or write raw
device bytes.
