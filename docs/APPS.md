# Capability Apps

A ROSClaw App is a small, versioned task recipe. It declares Capability calls,
data flow, timeouts, and verification conditions. It is not an Agent framework,
driver, Skill replacement, permission grant, or alternate Runtime.

## Lifecycle

Install and inspect a bundled App:

```bash
rosclaw app install ros-claw/limo-tone-preview
rosclaw app list
rosclaw app validate limo-tone-preview --json
```

Use `ros-claw/<name>` to select a bundled App. A bare bundled name also
selects the packaged recipe even in a workspace with a matching directory.
Use an explicit path such as `./inspection` for a local recipe. Validation
of `name` or `name@version` checks the installed entry used by `app run`.
Compare `manifest_digest` with the result from `app install`.

The input is a regular UTF-8 `app.yaml` file up to 1 MiB with unique keys,
JSON-compatible values and no YAML aliases or merges. The installer reads
only the manifest. It stores the reviewed bytes under their SHA-256 digest
before switching the active index. A forced update preserves earlier
directories. Existing single-manifest v1 records remain readable. The
index and the workspace must be controlled by the installing user.

Use a running daemon configured for the Limo Pack and replace `limo`
with its exact instance ID. This preview works with the daemon disarmed.

```bash
rosclaw app run limo-tone-preview --body limo --mode SHADOW --json
```

Check `status`, `action_ids` and all three entries in `verification`. The
receipt should show `evidence_domain=SHADOW` and
`dispatch_result.hardware_dispatched=false`. No audio is played.

A configured daemon supplies the current Body snapshot and executor modes.
Use `--snapshot` to require a specific reviewed hash. A mismatch ends the
run before session creation. Each step inherits the evidence requirement
from the installed Pack. The runner checks all fixed inputs and registered
modes up front and validates the complete arguments again as prior results
arrive. A manifest can narrow its execution modes with `requires.modes`,
for example `[SHADOW]`. These restrictions can only remove options from
those allowed by the Pack and daemon.

## Review each REAL step

The requester needs a daemon socket pinned to the service account with
`ROSCLAW_DAEMON_UID`, a configured Body and an already armed daemon with
a healthy watchdog. Follow the [operator setup](OPERATOR_BROKER.md) first.
Only use the following example at an authorized camera station. Replace
`camera` with the installed Body ID.

```bash
rosclaw app install ros-claw/realsense-capture
rosclaw app run realsense-capture --mode REAL --body camera --json
```

Keep the requester running. Each step writes one `APPROVAL_PENDING` event
with an `action_id` and a `request_id` to stderr. The independently enrolled
operator runs `rosclaw operatord review REQUEST_ID` on their own terminal
and checks the Body, action and exact inputs. The review window is at most
60 seconds. The execution budget starts at admission. A decline, timeout or
failed verification ends the workflow. The App cannot arm the daemon,
provide permits or reuse a previous decision. Credentials are forbidden in
workflow inputs. Capabilities requiring separate validation evidence are
unavailable through this path.

Read the final JSON from stdout. For a successful capture, expect one
action, one entry in `proposal_ids`, a completed hardware receipt and six
passing checks. The runner also asks the daemon to recheck the stored
color and depth files against this exact receipt before it reports success
or uses the result in another step. A missing or changed file produces
`APP_CAPTURE_UNVERIFIED`. The original action remains in the ledger.

## Low-code Authoring

```bash
rosclaw app init my-inspection --path .
rosclaw app add camera.capture_rgbd \
  --app my-inspection/app.yaml \
  --save-as frame
rosclaw app validate my-inspection/app.yaml --json
```

An App may depend only on named Capabilities. Validation rejects driver
details such as `/dev/ttyUSB0`, register numbers, `/cmd_vel`, and system
paths in both declared and resolved arguments. Execution submits each step
as an `ActionEnvelope`, renews its bounded lease while waiting and closes
the dedicated session on exit.

Use `${input.name}` for an external parameter or
`${frame.observations.0.artifacts.color}` for data saved by an earlier
step. A standalone reference preserves the JSON type. A reference inside
a longer string renders as text. Reference names and all external
parameters are checked before session creation. Only public receipt data
flows to subsequent steps.

Each `verification.require` expression starts with a `save_as` name and a
field path. The runner checks the rules for that name as soon as the
step finishes. For example, a failed `frame.observations.0.artifacts.depth.exists`
prevents the assessment step. An absent, null or empty field fails
`.exists`. Equality uses typed JSON scalars, so `== true` rejects both
`1` and `"true"`. Bare enum names such as `COMPLETED` and the earlier
boolean spellings `True` and `False` also work.

## Bundled Apps

| App | Capabilities | Current boundary |
|---|---|---|
| `ros-claw/limo-tone-preview` | `limo.play_tone` | SHADOW only. The daemon validates a bounded tone without launching the hardware worker. |
| `ros-claw/public-coverage-slice` | `coverage.execute_slice` | A FIXTURE result can verify a finite observed slice. It remains synthetic and cannot establish real coverage. |
| `ros-claw/realsense-capture` | `camera.capture_rgbd` | REAL only. Single-step camera workflow. Hardware acceptance pending. |
| `ros-claw/realsense-inspect` | `camera.capture_rgbd`, `vlm.risk_assessment` | Requires both executors on one Body. A camera-only Pack cannot run the full workflow. Independent camera verification is pending. |
| `ros-claw/rh56-rps` | `rh56.single_step` | SHADOW template only. Requires a matching executor. This release has no bundled RH56 executor for this App. |

The App store currently resolves bundled IDs and local paths. A remote App Hub
resolver is not implemented. `ros-claw/...` is accepted only for a known
bundled App; arbitrary path-like registry identifiers fail closed.

## Evidence Semantics

The runner matches each ticket to the original action, body, mode, intent
and execution budget. It checks terminal receipts against the same rules
used for ledger recovery. A degraded FIXTURE needs a positive verification
result. Other modes require completion with the requested evidence and no
errors. A successful App also passed its local checks. The App report
cannot authorize another action or upgrade canonical support status.

For `OUTCOME_UNKNOWN` or `OPERATOR_DECISION_UNKNOWN`, use the last ID in `action_ids` with
`rosclaw daemon action-status <ACTION_ID> --json` and
`rosclaw daemon receipt <ACTION_ID> --json`. Resolve the physical outcome
before attempting any further work. The runner never replays the step.

Hardware and Agent claims still require the independent evidence defined in
`src/rosclaw/product/status.yaml`.
