# ROSClaw Operator Broker

Use three separate local Unix accounts for the Agent, the hardware service
and the operator. The operator needs control socket access, a private
workspace and an independent foreground terminal. Keep the Agent out of the
operator account, its terminal emulator, its session manager and its home.
The signature identifies an enrolled account. A process that can read that
account's private key or drive its terminal can act as that operator.

## Set up the accounts

Install the same ROSClaw release for all three users. Follow the
[daemon deployment guide](ROSCLAWD.md) to isolate devices and the control
socket. On the Agent and operator accounts, set the socket and pin the actual
service UID. The following example assumes the service user is named
`rosclaw-hw`.

```bash
export ROSCLAW_DAEMON_SOCKET=/run/rosclaw/rosclawd.sock
export ROSCLAW_DAEMON_UID="$(id -u rosclaw-hw)"
rosclaw daemon security-check --json
```

Check the reported service identity and privilege boundary before proceeding.
On the **operator** account, run this once in a private directory.

```bash
umask 077
rosclaw operatord enroll > operator-public.json
cat operator-public.json
```

The command creates an Ed25519 identity under the operator's
`$ROSCLAW_HOME/operatord` (default `~/.rosclaw/operatord`). The directory
requires mode 0700. Keep the private identity file mode 0600. For an existing
identity, run `rosclaw operatord export-public` to export the public record.
`operatord status` checks this local identity only.

Give the administrator **only** the exported JSON. Separately communicate
the operator UID and the full `record_sha256` printed at enrollment over
an authenticated channel. This digest covers the canonical public record
without the digest field. Verify it independently of the received file.

On the **service administrator** account, use the same control socket and the
two values verified with the operator. The administrator never needs access
to the operator home.

```bash
rosclaw operatord register-daemon --public-record operator-public.json \
  --operator-uid "$VERIFIED_OPERATOR_UID" --record-sha256 "$VERIFIED_RECORD_SHA256"
rosclaw operatord list-daemon
```

The daemon checks the administrative peer UID, records the enrollment in its
private registry and writes the corresponding ledger event before publishing
a grant. On startup a usable grant requires matching active enrollment
metadata in both stores. An interrupted update or a restored stale file
can disable an enrollment. Inspect the daemon ledger and service logs.
For a compromised account, revoke every affected enrollment as the service
administrator and follow the site's incident response procedure.

```bash
rosclaw operatord revoke-daemon ENROLLMENT_ID
```

A revoked ID cannot be reused. Use a fresh identity in a clean operator
workspace for replacement. Revocation blocks later decisions. For an action
already admitted, use the [stop procedure](ROSCLAWD.md) and verify the
physical state independently.

## Review one request

1. After the operator has completed the [arming checks](ROSCLAWD.md), the
   Agent calls `request_guarded_action` with a bounded goal and the exact Body.
   The default MCP server requires a pinned, separate service UID and uses
   independent review even if the host can display a form. The result
   includes `APPROVAL_PENDING`, `request_id`
   and `action_id`. Keep the host and MCP process alive for supervision.
2. The operator checks the workspace, available stop path and controller
   readiness. Review the proposed command in a separate foreground terminal
   using the request ID from the pending queue.

```bash
rosclaw operator pending --json
rosclaw operatord review PROPOSAL_ID
rosclaw operator status PROPOSAL_ID --json
```

The terminal reconstructs the card from the daemon's frozen action,
including the actual arguments, Body snapshot, deadline, lease, stop policy,
risk and verification requirements. Agent display text cannot replace the
command. Check the requesting UID, action ID, mode and physical parameters.
A SHADOW review exercises the protocol with actuation blocked. Accepting a
REAL action can start it immediately. Review cannot arm a loaded Pack.

Enter a single `Y` or `N` followed by Enter. Upper and lower case are
accepted. Piped stdin cannot approve a request. Invalid input, missing
foreground control, EOF or timeout produces no signature. An undecided
proposal remains pending until withdrawal or expiry. The terminal waits
at most 60 seconds and rechecks the original challenge and daemon identity.
A verified decline is a successful *decision* and returns
`action_submitted=false`. A verified acceptance records submission.
Both cases return `execution_verified=false`.

3. The Agent can read `get_approval_status`, withdraw via `cancel_approval`
   before a decision, then use `get_action_status` and
   `get_execution_receipt` for the original action. Inspect the outcome
   and physical evidence. For cancellation or stop, verify goal and
   controller state separately. The operator can close the review process
   after it returns. The originating MCP process supervises the lease.

Save `proposal.request_id` and `proposal.daemon_instance_id` from creation.
Supply both as `request_id` and `expected_daemon_instance_id` on status and
withdrawal. A request ID alone can locate history but can recur on another
ledger. Never refresh a missing or mismatched generation to withdraw a proposal.
After a lost withdrawal reply, query the original pair once and report any
remaining uncertainty. Withdrawal cannot stop an admitted action.

Upgrade the SDK, MCP host, rosclawd and same-account operatord together.
The new RPCs are `operator.proposal.cancel_bound` and
`approvals.confirm_mcp_form_bound`. Legacy withdrawal and form confirmation
are rejected. Clients must never fall back to an ID-only mutation.

The same-account form now shows the action ID and pins the original display
and envelope before handing control to the host. The internal confirmation
RPC requires a `review_digest` over the display and the envelope with caller
approval claims removed. The MCP adapter supplies this field. The operator
service rechecks it against the daemon challenge before signing. An older
host that omits the digest cannot confirm a form with the updated service.
The digest grants no authority. Independent terminal review still obtains
the command directly from the daemon.

If a response is lost, the review command queries the same proposal once
and checks the signed decision. A late receipt describes an earlier decision.
It grants no new authority. For `OPERATOR_DECISION_UNKNOWN` check the
original proposal and action IDs. Use the saved `daemon_instance_id` as
`expected_daemon_instance_id` and the original `action_ref`, when available,
as `expected_action_ref`. A contradictory scheduler ticket can leave the
outcome unknown even after approval. Never resubmit movement to find out.
A daemon restart invalidates pending decisions. Use `get_approval_status`
with the original request ID, including after a restart or eviction from
the pending queue. The daemon reads its authenticated control ledger.
Historical records retain their original daemon generation and cannot be
challenged again. A request ID is a lookup key. The one-time challenge
uses a separate random nonce.

Even without a saved generation, the client checks the requested ID,
the indexed action ID and the public decision fields. A legacy UUID can
identify a closed record only. This consistency check grants no authority.
A replayed admission with a scheduler ticket must match the original
action, budget and submission reference. If the record claims submission
but carries neither a matching ticket nor a reference, MCP reports
`OUTCOME_UNKNOWN`. Query the original IDs. Only the execution receipt
describes the outcome.

An interruption can leave a durable action without a signed decision
receipt. Check `get_action_status` and the execution receipt by the
original action ID. A terminal action can have failed, been cancelled or
require recovery review. Follow the recovery procedure for interrupted
work. A closed, declined or expired proposal reserves its action ID.
For a genuinely new task, create a new request after resolving the old one.

## Trust and compatibility

The daemon binds the authenticated origin, an immutable
action, snapshot, generation, nonce, intent, expiry and Session creation
attempt. Publication waits for both durable records. A replay cannot
transfer Session ownership. The daemon checks the Pack binding before
issuing a single-use permit and consumes the decision nonce once.
Only the exact same proof and principal on the original channel can
reconcile a completed decision. The Agent's public tools do not return
private keys, usable challenges or permit material.

The default MCP server, foreground SDK and REAL Apps use
`operator.proposal.create_bound` by providing `expected_daemon_instance_id` and a fresh
`session_creation_id`. This requires the generation that supplied the
inventory, an exclusive Session and, for REAL work, prior arming. The
client refuses older daemons that lack this operation. A legacy proposal
cannot acquire this contract through reconciliation. A loaded Pack refuses
REAL proposals through `operator.proposal.create` and `operator.proposal.create_owned`.

For this contract the signed verification timeout also limits the entire
execution, including queue time, from admission. The daemon enforces it
using a monotonic clock alongside the signed absolute deadline. Review
time counts toward the absolute deadline. Neither early approval nor
renewal increases the execution budget. The original envelope remains
available for receipt verification.

When `deadline_at` is omitted, MCP allows up to 60 seconds for review plus
`timeout_sec` for execution. An explicit earlier deadline applies to both.
The MCP supervisor verifies the signed decision, original generation and
action ticket before renewing the lease. The model can read status at any time.

The synchronous SDK entry is `DaemonClient.request_guarded_action`. Pass
the generation from `get_capability_inventory()` and an unapproved envelope.
The optional `on_pending(action_id, request_id)` notification must return
promptly. Its return value cannot approve anything. An independent
operator uses the same terminal review command as for MCP. The foreground
caller verifies the signed decision, waits while renewing the owned lease
and checks the terminal ticket against the original action. Use a
dedicated client and a fresh Session ID per invocation.

Foreground REAL work requires a pinned daemon UID, privilege separation,
a healthy watchdog, reviewed arming and the configured Pack. Actuation
requires live capability readiness. The daemon checks readiness at
proposal creation, at approval and just before dispatch. For drivers with
a separate publication barrier it checks again after recording the attempt.
An executor that claims dispatch without a grant triggers a failed action
and emergency stop. A dedicated read-only camera may acquire the
first observation without a running Sense collector. A stale or synthetic
sample cannot stand in for live readiness. If the call returns
`OPERATOR_DECISION_UNKNOWN`, look up the IDs from the error details before
continuing. No local callback, retry or cached decision can create a permit.

If the creation response is lost or inconsistent, the client sends one
`operator.proposal.reconcile` query. The daemon compares the authenticated
requester, envelope, display, client reference and approval window. Only
the original in-memory creation attempt can receive ownership. Reconciliation
cannot create a session, submit an action, sign a decision or renew a lease.
The public status query never returns a creation handle. After restart,
a terminal historical proposal can still be read by its original ID.

`OPERATOR_DECISION_UNKNOWN` preserves the original action and proposal IDs.
Use `get_approval_status` and `get_action_status` before doing anything else.
A missing response says nothing about whether a decision has already
reached the daemon. Never repeat the motion to get a clearer response.

`operator decide` is retired. The interactive review command has no
noninteractive accept option. It requires a separate operator user.
`operatord start` is a same-account compatibility service for a trusted
development host with MCP form elicitation. Any process in that account
can request this service. Keep it outside hardware deployments. Production
Agent, operator and daemon accounts must remain separate. An independent
terminal review does not require this service.
