# ROSClaw Safety Model

ROSClaw is research infrastructure for Physical AI. It adds validation, memory, and governance between AI agents and physical robots, but it does **not** replace certified industrial safety systems.

---

## Core Rule

> **No model output should directly control a robot.**

Every physical action must be:

1. Proposed in a structured, inspectable form.
2. Validated against the effective body model and safety policy.
3. Either allowed, modified, blocked, or escalated to a human.
4. Recorded for audit and learning.

---

## Safety Pipeline

```
Agent Intent
    ↓
Provider produces structured action proposal
    ↓
Sandbox / Firewall validation
    ↓
Decision: ALLOW / MODIFY / BLOCK / REQUIRE_HUMAN_CONFIRMATION
    ↓
rosclawd validates peer/body/snapshot/capability/action-intent permit
    ↓
rosclawd durably records the action and consumes the exact REAL permit
    ↓
ActionGateway acquires resource lease
    ↓
Runtime ActionGateway dispatches a registered executor (if allowed)
    ↓
Driver ACK + physical observation + verification + ExecutionReceipt
    ↓
Practice / Memory / Know consume the receipt asynchronously
    ↓
How / Auto may propose improvements
    ↓
Promotion gate decides whether to update active skills
```

---

## Sandbox Decisions

The Sandbox evaluates every action against:

- The effective body model (joint limits, torque limits, collision geometry).
- The active safety level (`strict`, `moderate`, or `relaxed`).
- The declared skill manifest and capability requirements.
- Historical failure patterns from Memory.

Possible decisions:

| Decision | Meaning |
|----------|---------|
| `ALLOW` | Proceed as proposed. |
| `MODIFY` | Proceed with a bounded correction (e.g., clamped velocity). |
| `BLOCK` | Refuse execution and log the reason. |
| `REQUIRE_HUMAN_CONFIRMATION` | Pause and wait for operator approval. |

---

## Human Approval Gates

The following actions require explicit human confirmation by default:

- Switching from simulation to a real-robot body for the first time.
- Running an unverified skill on hardware.
- Applying a skill patch promoted by Auto before Darwin evaluation.
- Disabling the sandbox or lowering the safety level.
- Executing an emergency-stop override.

---

## Action lease history

The daemon commits the lease grant in `ACTION_SUBMITTED.payload.action_lease`
before scheduling. For ordinary SHADOW only, `activation=after_commit` marks
the grant inactive during admission. The live ticket and subsequent checkpoints
carry `activated_at`. The first interval starts there. Grant timestamps remain
readable by older daemons, which may report an earlier historical expiry.
Activation adds no renewal. REAL and operator-reviewed actions keep their
original lease clocks. Session expiry and execution deadlines never move.
The session ID is in `payload.action.session_id`. While
the daemon is alive it renews the action and session together in memory.
Renewal checks the owner, action reference when supplied, session scope,
execution deadline, monotonic lease expiry, and current authority. Only the
supervising host renews. Reading status has no effect on expiry.

A successful renewal acknowledges the current daemon generation only. It
does not wait for a ledger append. The daemon still synchronously persists
admission, authorization consumption, dispatch, cancellation and terminal
receipts. A detected ledger failure blocks new work and renewals. The
watchdog interrupts affected work, and dispatch and completion recheck the
failure. Disk faults can remain undetected until the next ledger operation.

Action history lookup and the submission, start and terminal writes run
outside the scheduler lock. New admissions are serialized. A pending
submission can return `OUTCOME_UNKNOWN`. Reconcile the original ID before
taking further action. Cancellation during a start write fences dispatch
and waits for the same terminal commit. A provisional receipt stays private.

The watchdog checks live deadlines before handing expiry records to a
single writer. Only one batch can be outstanding. A slow batch may delay
session audit and queued receipts. A session past its monotonic deadline
cannot authorize dispatch or renewal while waiting for cleanup.

A REAL executor retains ownership of its body through terminal persistence.
A competing REAL dispatch can return `BODY_OUTCOME_PENDING`. Inspect the
prior receipt and recovery state. Never automatically replay a command.
Permit registration checks authority again after writing and revokes a stale
grant before releasing it to consumers. Recovery review can still contend
for the scheduler lock.
A lease timeout triggers supervision and cannot bound physical braking time.

`ACTION_STARTED`, `ACTION_CANCEL_REQUESTED` and normal `ACTION_TERMINAL`
events carry a `lease_checkpoint` containing the renewal count and last
heartbeat time. Checks use the monotonic clock in the current process only.
After a crash, the latest checkpoint is a lower bound. A recovery receipt
never fills in missing renewals. Interrupted actions cannot resume on
restart. Previously running REAL actions require stop and operator review.

Use `action_lease.renewal_count` and `action_lease.history_complete` for an
individual action. A false flag denotes incomplete or legacy history.
`lease_renewals` counts accepted renewals in the current daemon process.
Old ledgers may include `ACTION_LEASE_CREATED` or `ACTION_LEASE_RENEWED`.
Conditional writes may have arrived too late. These records confer no
authority. Older daemons may report `lease_writes` diagnostics.

## Pending cancellation

After the executor accepts a cancellation request, the action can remain
`RUNNING` with `cancel_requested=true`. Its lease cannot be extended.
`ACTION_CANCEL_PENDING` tells the owner to observe the original action
reference until the terminal receipt arrives. Closing the host still applies
the session loss policy. A stalled executor remains subject to the last
accepted lease and deadline. A cancellation ACK carries no physical stop
evidence. If a cancellation write fails, query the original reference and
check the stop evidence.

## What ROSClaw Does Not Guarantee

- ROSClaw cannot prove that a physical action is safe in all possible worlds.
- ROSClaw does not replace functional safety hardware (e.g., physical e-stops, light curtains, force limits).
- ROSClaw does not certify robots or skills for regulatory compliance.
- ROSClaw cannot prevent misuse if the operator disables gates or feeds malicious configuration.
- The local rosclawd HMAC ledger cannot prevent a root/daemon-state owner from
  forging or jointly rolling back the database and signed head. It is not a TPM,
  monotonic counter, or remote transparency log.

---

## Recommended Deployment Practice

1. **Always start in simulation.** Use `rosclaw sandbox run` before any hardware command.
2. **Keep emergency stops engaged.** Human supervision is required for real-robot operation.
3. **Use `strict` safety level for new bodies.** Relax only after extensive validation.
4. **Run `rosclaw doctor --full` before each session.** Verify workspace, config, and body model.
5. **Review the effective body model.** Run `rosclaw body inspect` and confirm limits.
6. **Test skills in sandbox first.** Use `rosclaw skill check` before hardware dispatch.
7. **Inspect practice records.** Review episodes with `rosclaw practice show` and `rosclaw practice replay`.
8. **Audit promoted skills.** Never promote an Auto patch before Darwin evaluation.
9. **Disable cloud features by default.** Use `--profile offline` unless cloud sync is required.
10. **Report security issues privately.** Email [ai@rosclaw.io](mailto:ai@rosclaw.io).

For REAL actions, run the Agent and `rosclawd` as different Unix users. The
Agent user must not have serial/CAN device groups, vendor credentials, or ROS 2
command-topic permissions. See [rosclawd Control Plane](ROSCLAWD.md) for the
reference systemd and SROS2 deployment boundary.

Before allowing new REAL work after an unclean daemon restart, inspect
`rosclaw daemon status --json`. If `recovery.required` is true, retain external
controller logs, inspect the robot and interrupted receipt, and keep the
physical E-Stop engaged. Use the recovery_review_id from that same status
report as REVIEW_ID. Only the daemon service UID may then run
`rosclaw daemon acknowledge-recovery --review-id REVIEW_ID --reason <review-record>`. This records
review but does not clear the E-Stop latch or prove the physical outcome.

---

## Fail-Closed Defaults

- If the effective body model is missing or invalid, skill execution is blocked.
- If the Sandbox cannot reach a decision, it defaults to `BLOCK`.
- If the Skill Registry cannot verify a skill manifest, execution is blocked.
- If the active body changes without confirmation, real-robot execution is paused.
- If rosclawd is unavailable, all Agent-side physical action requests fail.
- Agent-facing physical action requests default to `SHADOW`; `REAL` must be
  explicit and independently authorized by rosclawd.
- Caller-provided `authorization.approved` values never create a REAL permit.
- Official Permit issuance requires the daemon service UID, a healthy durable
  ledger, an armed generation, an active target-UID Session, and a registered
  exact-capability REAL executor.
- A permit never accepts a wildcard Capability and cannot be reused with
  substituted arguments or execution constraints.
- Permit consumption, immutable action IDs, and terminal receipts are persisted
  before or at their safety-relevant transitions. Ledger integrity or write
  failure blocks new actions.
- An interrupted REAL action is never automatically retried. rosclawd requests
  E-Stop, records an unknown outcome, and blocks new REAL work pending review.
- A software E-stop dispatch or driver ACK is not reported as a successful
  physical stop without physical stop observation.

---

## See Also

- [QUICKSTART.md](../QUICKSTART.md) — Quick start.
- [ARCHITECTURE.md](../ARCHITECTURE.md) — Architecture and module boundaries.
- [docs/CLI.md](CLI.md) — CLI command reference.
- [docs/FIRSTBOOT.md](FIRSTBOOT.md) — First boot safety defaults.
