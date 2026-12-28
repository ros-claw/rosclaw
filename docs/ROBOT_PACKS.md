# Robot Integrations

Robot Integration is the public name for the signed hardware onboarding unit
above individual e-URDF, Hardware MCP, skill, policy, and verification assets.
The internal schema remains `rosclaw.robot_pack.v1`. An Integration does not
replace those assets or create another execution framework; it locks their
relationship so an operator and `rosclawd` agree on the same body, device,
capability, adapter revision, policy, and evidence rules.

## Command Lifecycle

```bash
# Read-only enumeration; no stream is opened.
rosclaw robot discover --type camera --json

# Install the signed Integration metadata and verify every payload hash.
rosclaw robot install ros-claw/realsense-d400

# Optionally install the native adapter at the Pack's exact git commit.
rosclaw robot install ros-claw/realsense-d400 --install-adapter

# Bind one discovered physical identity to a persistent Body.
rosclaw robot configure realsense-d400 --instance lab-d405 --serial SERIAL

# H1 software/contract verification; no camera claim.
rosclaw robot verify realsense-d400 --stage contract

# Hardware-read acceptance requires a canonical rosclawd receipt.
rosclaw robot verify lab-d405 --stage read-only --receipt receipt.json
```

`robot install` is the primary Integration lifecycle. `robot add` is retained
as a compatibility alias and performs the same signed, transactional install.
Legacy e-URDF profile operations remain under the other `robot`/`eurdf`
commands; neither command silently installs native Adapter dependencies.

## RealSense D400 Integration

The first built-in Integration supports D405 and D435i on Linux x86_64 and aarch64.
It is perception-only and exposes one capability:

```text
camera.capture_rgbd
```

The Pack recognizes the upstream librealsense USB product IDs `0b5b` (D405)
and `0b3a` (D435i). The source of truth is librealsense
[`d400-private.h`](https://github.com/IntelRealSense/librealsense/blob/master/src/ds/d400/d400-private.h).

The Hardware MCP dependency is locked to:

```text
https://github.com/ros-claw/librealsense-mcp
fdea4c3cfd03e7acf1adb664a9ffca5733d44b59
```

`--install-adapter` prepares native dependencies such as `pyrealsense2` and
OpenCV in a dedicated Python environment. Review the pinned adapter and platform
requirements first. To use an existing environment, pass
`--adapter-python /path/to/venv/bin/python --no-install-adapter-deps`.
The equivalent explicit source install uses the same dependency installer.

```bash
rosclaw mcp install librealsense-mcp \
  --from-git https://github.com/ros-claw/librealsense-mcp \
  --revision fdea4c3cfd03e7acf1adb664a9ffca5733d44b59
```

Git adapter upgrades are staged beside the active checkout. The installer
checks the old source before replacing it, then checks the new tree again
after dependency installation. Failed activation restores the previous source,
runtime config and registry entry. Follow the interrupted installation
instructions in [INSTALL.md](../INSTALL.md) if the process dies during activation.

An installed adapter with missing commit provenance or a different commit
reports `version_mismatch` and blocks verification.

Configuration and daemon startup recheck the source URL, requested revision,
actual `HEAD`, file bytes and executable bits against the pinned Git tree.
The checkout must contain regular files. Symlinks, submodules, changed files
and unexpected extras (even ignored files) block the binding. The checker
recognizes Python bytecode caches and specific pytest and package metadata.
An extra source file inside a metadata directory still fails the check.

### Analyze a recorded RGB-D summary

`rosclaw bench realsense` now operates offline. It never opens, resets or
selects a device. Give it a regular UTF-8 file up to 8 MiB containing one
JSON object. This example describes a short synthetic recording.

```bash
printf '%s\n' '{"color_frames":3,"depth_frames":3,"elapsed_s":0.1,"target_fps":30,"color_arrivals_s":[0.01,0.04,0.08],"depth_arrivals_s":[0.01,0.04,0.08]}' > sample.json
rosclaw bench realsense --input sample.json --output ./offline-report --json
```

Both streams need positive counts. Optional fields include `fps` (reported),
`usb_mode`, `drops`, `degraded` and the timing fields above. Supply arrival
times in strictly increasing seconds since recording start, one per frame.
For labeled text such as `color frames: 15` and `depth frames: 14` on
separate lines, pass the measured window with `--duration` if `elapsed_s`
is absent. A recorded duration takes precedence.

The v2 `report.json` records the input hash. It computes stream rates from
counts and elapsed time. The largest gap includes the start and end of
the window. P99 and jitter describe intervals between frames. The estimated
loss against `target_fps` stays separate from the recorded drop count.
Unknown values remain null. Exit zero means the summary could be analyzed.
Only the daemon can produce a physical execution receipt.

## Discovery Semantics

The `pyrealsense2` backend reports model, serial, firmware, USB speed, physical
port, stable URI, and available stream profiles without starting a pipeline.
When the SDK is unavailable, Linux sysfs can still report VID/PID, model,
serial, USB bus location, and speed. That fallback is marked partial because
it cannot prove firmware or stream-profile readiness.

Zero discovered devices is a valid discovery result. It is not H3 evidence.
Offline configuration is available only with explicit operator input:

```bash
rosclaw robot configure realsense-d400 \
  --instance reserved-d405 \
  --model D405 \
  --serial EXPECTED_SERIAL \
  --allow-offline
```

The generated config records `offline_configured: true`; it cannot pass the
live identity, stream, adapter, or receipt checks.

## After maintenance

Keep the existing daemon available to cancel work or stop a device. Verify
the physical outcome, resolve any interrupted actions, disarm, shut down the
daemon and back up the complete workspace. Keep the original backup unchanged.
Review the instance ID, serial, stable URI, model, calibration and full fault
history with the operator. Use the same `ROSCLAW_HOME` for every step.

1. Record the repair and resolve its fault ID. Review any remaining open faults.
2. Run `rosclaw body inspect --body "$BODY_ID" --json` and review the capabilities,
   source trace and `effective_body_hash`. If upgrading a preview, regenerate the
   derived files with `rosclaw body render --body "$BODY_ID"` and inspect again.
3. Set `REVIEWED_HASH` to the exact reviewed digest. Run
   `rosclaw robot rebind "$BODY_ID" --body-snapshot "$REVIEWED_HASH" --json`.
   Save the response with the maintenance record. A repeat of the same
   operation returns `changed: false`.
4. Check `rosclaw robot status "$BODY_ID" --json`. Restart disarmed, verify the
   current device and collect new observations before requesting a new action.

Rebinding accepts only the same signed Pack, installed adapter and device.
It rejects a stale digest, an alias in place of an instance ID, open faults
or restricted Pack capabilities. It grants no authority and starts no hardware.
An older daemon keeps its original binding and blocks new dispatch after a
change. Repeating `robot configure` preserves the Body. The legacy `--force`
flag cannot replace it. For a different device use a fresh instance ID.

## Trust and Installation

The Pack verifier performs all of the following before installation:

1. Strict Pydantic schema validation with unknown fields rejected.
2. Path containment and symlink rejection.
3. SHA-256 validation for every declared payload.
4. Rejection of untracked files and component/checksum disagreement.
5. A domain-separated detached Ed25519 signature against a scoped trusted key.
6. A second verification after the transactional copy.
7. An atomic lock update under a cross-process file lock.

The current key is version-scoped and pinned in the ROSClaw distribution. This
protects Pack content against local replacement after distribution; it does not
replace package/release provenance such as a signed Git tag, PyPI provenance,
or Sigstore attestation.

Persistent paths are:

```text
$ROSCLAW_HOME/robots/packs/<namespace>/<name>/<version>/
$ROSCLAW_HOME/robots/robot-packs.lock.json
$ROSCLAW_HOME/robots/instances/<instance>.yaml
$ROSCLAW_HOME/robots/evidence/<evidence-id>.json
```

## Daemon Boundary

At startup, `rosclawd --robot-id <instance>` loads the instance only if the
Integration signature, installed digest, Body snapshot, safety policy, and configured
identity all match. It registers only declared daemon-side executors. The
RealSense Pack exposes the read-only `camera.capture_rgbd:REAL` capability.
Execution requires the configured Body, serial, MCP server and daemon-issued
authorization for the immutable Body snapshot.

To request one frame, choose `camera.capture_rgbd` in `request_guarded_action`,
pass the configured `body_id`, empty `arguments`, and the contract's
`required_evidence="PHYSICALLY_OBSERVED"`. Review the effect with the operator.
The D400 Integration supports REAL only. It keeps enumeration, start, capture
and stop in one pinned stdio process. A missing or duplicate serial, mismatched
model, reset, invalid depth scale or unconfirmed stop fails the action. It
never searches another adapter or falls back to RGB alone.

The executor creates a new directory under `$ROSCLAW_HOME/artifacts/robot-packs`.
It checks the capture time window and reported alignment, decodes `color.png`
as RGB8 and `depth.png` as single-channel 16-bit PNG, and requires matching
dimensions and at least one nonzero depth sample. Each file can contain up
to 32 MiB and 4096 × 2160 pixels in total. The executor records SHA-256 over
the exact bytes it decoded before reporting `PHYSICALLY_OBSERVED`.

After completion, the action owner can ask the daemon to re-read the private
files by ID. Use the original IDs even after losing the submission reply.

```bash
rosclaw test realsense --body "$BODY_ID" --action-id "$ACTION_ID" --json
```

In the harness, pass the original action ID as `run_reference` to
`get_execution_receipt` with `verify_rgbd=true`. Keep `expected_fact_sha256`
when supplied by a memory hit. The tool checks that the same private receipt
was used for both reads, including across a daemon restart. It returns a
separate `rgbd_verification` object. A plain receipt lookup continues to
work without reading the files.

The tool, command and `realsense_capture_rgbd` skill use the same read-only
`action.verify_rgbd` RPC. They consume the terminal daemon record and return
the two verified references, hashes and metrics. This works even when the
optional JSON mirror is missing. The RPC accepts no input paths or camera
controls. A recheck failure leaves the original receipt intact. The earlier
capture options `--init`, `--camera`, `--profile` and `--output-dir` have been
retired. Use `robot configure` for setup. A separate ROS camera namespace
is outside the signed D400 capability.

The pinned adapter can reconnect internally once on a frame wait error.
It can supply a default depth scale, and its stop reply acknowledges the
adapter request even if the SDK logs a stop exception. Verify the scale and
physical device state independently for field qualification.

For local qualification, `robot verify --stage read-only` repeats these checks against the files beside the
receipt and checks its hashes. Choose a new filename for each `--output`
report. Existing files and symbolic links are rejected. A file check alone
cannot establish calibration accuracy, sensor timing or hardware qualification.

REAL requests still need a Body snapshot, capability scope, and the normal
daemon Permit issued by a human operator with `rosclaw daemon permit-issue`.
The Agent-facing MCP surface cannot issue that Permit and does not expose raw
`pyrealsense2`, arbitrary MCP invocation, or device paths.

### Required preflight verification

A Pack release can require independent validation before an actuating REAL
capability dispatches. Add `preflight_verification` to that capability in the
signed manifest. Each entry pins a unique property, evidence kind, backend and
version, toolchain and assumption digests, a world digest, an Ed25519 verifier
public key in lowercase hex, and a maximum age in seconds. Every entry must
pass. Existing Packs opt in by including this policy in a newly signed release.

An independent verifier checks the action-specific artifact and validation
result before issuing a signed claim. Use `verification_subject_digest` from
`rosclaw.kernel.preflight_evidence` to bind the exact action and
`VerificationClaim.signing_bytes()` from `rosclaw.contracts.verification`
to create the Ed25519 payload. The harness profile's `list_body_capabilities`
response supplies the signed requirements, Pack manifest digest, Body snapshot
and preflight calibration digest. For MCP, choose an explicit
`action_id` and `deadline_at` before
validation and reuse the prepared action exactly. Attach the signed
`{"claim": ..., "signature": "..."}` objects using
`request_guarded_action`'s `verification_evidence` argument or the SDK's
`ActionEnvelope` field.

The daemon checks each signature, action binding, scope and expiry just before
executor dispatch. It records checked result digests in the execution receipt.
The earliest claim expiry limits dispatch and, for workers with a separate
publication gate, the first command send. Both gates check wall time and the
remaining lifetime captured at admission on a monotonic clock. A delay during
tracing or ledger persistence consumes that lifetime. An expired claim blocks
the pending handoff with `PREFLIGHT_EVIDENCE_STALE`. After a command has been
sent, claim expiry does not cancel the goal or extend its execution lease.

The operator permit, executor preflight and emergency stop keep their own
contracts. The world digest describes the scenario the verifier checked, and
the Body and calibration describe the daemon's configured startup revisions.
Apply calibration changes through the normal Body configuration and daemon
restart. Live observations and stop evidence continue to come from the robot
execution path.

### Limo navigation checks

Start with `get_runtime_status`, `list_body_capabilities` and `get_robot_state`
through the harness. A responding socket alone only establishes connectivity.
Use the daemon's active Body, Pack digest and Adapter revision when comparing
installations. A developer's local checkout can differ from the service binding.

Run `rosclaw daemon security-check --json` from the intended agent account with
the trusted service UID pinned. A nonempty `boundary_blockers` list explains
exit code 3. For example, `accessible_serial_devices` means that the client has
direct access to at least one serial path. Aliases can name the same device.
Keep REAL work disabled until the deployment passes the boundary check.

| Result | What to check |
|---|---|
| `DAEMON_UPGRADE_REQUIRED` | Match the running rosclawd release to the client. Upgrading the host plugin alone leaves the service unchanged. |
| `SENSE_NOT_CONFIGURED` | Check for a trusted Pack with the pose observation declaration below. The bundled 0.1.32 Pack has no pose collector. |
| `ROS_DISCOVERY_UNAVAILABLE` | The optional `rosclaw ros inspect-system --robot-id limo --json` probe could not resolve the graph. Check the configured rosbridge endpoint and rosapi. The pose worker uses its own ROS1 connection. |
| `LIMO_NAVIGATION_CANCEL_PROTOCOL_REQUIRED` | Check `limo.navigate_to_pose.registered_modes`. REAL requires a qualified atomic goal publication and cancellation protocol. The bundled Pack exposes SHADOW only. |

For SHADOW validation, submit `request_action` once with the active snapshot,
then use the returned action ID for status and receipt reads. A completed
`VALIDATE_NAVIGATION` receipt with `shadow=true` and `hardware_dispatched=false`
checks the contract. Physical goal completion and stopping require separate
controller and observation evidence.

### Limo navigation publication and recovery

The bundled Pack remains SHADOW-only for navigation. A v1 cancellation
driver can recover an existing goal. It cannot accept new REAL navigation.
A signed declaration of `active_cancel_protocol: limo.move_base.cancel.v2`
also requires an independently qualified Adapter revision. The qualification
list is empty in this build. The loader checks the navigation worker and
controller lease module against the pinned Git revision. The daemon supplies
the publication authority only when it has a durable ledger.

For a qualified worker, an inherited one-shot socket carries the action ID,
daemon generation and exact ROS goal ID. The worker journals the goal before
requesting a grant. The daemon records `ACTION_PUBLISH_ADMISSION`, then
rechecks the live session, consumed permit, resource ownership, cancellation,
lease, deadline and supervision before sending a short-lived grant.
The grant is the cancellation boundary. Cancellation before it prevents
publication. After it, use the original action ID to request cancellation and
inspect the terminal receipt. Never resubmit an uncertain goal under a new ID.

`get_action_status.publication_attempt` records the attempted grant. It cannot
establish that the worker published, the controller accepted a goal or the
base stopped. A missing or contradictory terminal goal triggers recovery
against the granted ID. If publication was granted and the outcome remains
uncertain, the daemon requests a stop and records operator review before
writing the failure receipt. This review survives a missing goal file and
a daemon restart. A matching interrupted action is recovered
from the authenticated ledger and held for review. An unmatched local journal
keeps navigation locked. Inspect `robot_pack.publication_recovery` in daemon
status and the original receipt before any operator recovery decision.

For a successful navigation, the daemon checks the initial and final map
transforms against the authorized goal. It checks the planner tolerance,
the source times, the reported distance and wrapped yaw errors, and the
odometry displacement and stop measurements. A conflicting result fails
verification and retains the acknowledged goal ID. A terminal ROS goal or
two stationary odometry samples alone cannot establish an independent
physical stop. Keep controller and independent observer records separately.

### Limo laser diagnostics

Use a separate observer to check the ROS1 laser stream before commissioning
navigation. This opt-in path requires the signed bundled Limo 0.1.32 Pack, its
installed, clean, revision-locked Adapter, and a configured instance. The
observer verifies the Pack digest and worker source. It rejects a replacement
Pack even if it has the same version. It does not change the active instance.

For example, on a ROS Melodic host with the standard Python 2 installation
under `/opt/ros/melodic`, assume the instance is `limo` and its configured
endpoint is `ros1://localhost/limo`. Use your configured workspace in both
terminals. Leave control service variables such as `ROSCLAW_DAEMON_SOCKET`,
ledger paths and receipt feeds unset in the observer's environment.

```bash
# Terminal 1, operator account with a configured ROSCLAW_HOME
ROS_DISTRO=melodic ROS_MASTER_URI=http://localhost:11311 ROS_HOSTNAME=localhost \
  ROS_PACKAGE_PATH=/opt/ros/melodic/share \
  rosclaw daemon serve --robot-id limo --observe-only limo-scan \
  --socket "$ROSCLAW_HOME/run/observe.sock"

# Terminal 2, same account for these local diagnostics
rosclaw daemon inventory --socket "$ROSCLAW_HOME/run/observe.sock" --json
rosclaw daemon robot-state --socket "$ROSCLAW_HOME/run/observe.sock" --json
```

For a dedicated local MCP client use `rosclaw mcp serve --transport stdio
--tool-profile observe` with `ROSCLAW_DAEMON_SOCKET` set to that absolute
observer path and `ROSCLAW_DAEMON_UID` set to its owner UID **for this client
only**. It exposes `get_runtime_status`, `get_robot_state`,
`list_body_capabilities` and `describe_capability`. The observer has no ledger,
action executors or stop targets. The control daemon and its independent stop
path must remain accessible separately. Stop the observer with Ctrl+C.

The observer reuses one isolated Python 2 process for the verified scan worker.
Each tick runs its original entry point with a fixed laser request and a
0.5-second topic wait. Startup has a 15-second process deadline. Subsequent
requests have a 1.5-second deadline. A broken channel is discarded. The next
tick can start a fresh sensor process. No action worker uses this lifecycle.

CLI and MCP clients wait up to 16 seconds for the first sample only while
the observer reports `OBSERVATION_STARTING`. The observer continues sampling
independently. For one immediate cached read, use
`rosclaw daemon robot-state --wait-for-first-sec 0 --socket "$ROSCLAW_HOME/run/observe.sock" --json`.
The CLI accepts 0–30 seconds. The per-RPC socket timeout is separate.
Missing topics, invalid observations and expired data return errors immediately.

Successful responses carry `mode=diagnostic`, `usable_for_real_execution=false`
and empty readiness. Compare `body_state.raw.source_time` across calls to
count independent samples. `body_state.raw.scan` reports the frame, angular
coverage, sample count, valid return count and nearest in-range return in
metres. Repeated reads may share a sample. The v1 worker cannot attest the ROS
clock domain. The nearest return establishes neither free space nor pose,
motion readiness or stopping.

| Result | What to check |
|---|---|
| `OBSERVATION_ENDPOINT_UNCONFIGURED_OR_MISMATCHED` in inventory | Match the service master host and explicit port to the instance. |
| `OBSERVATION_STARTING` | The first sample is pending. Check startup load and the observer logs. |
| `STATE_PROVENANCE_UNAVAILABLE` | Check the frame, source timestamp and range data. |
| `OBSERVATION_TIMEOUT` or `OBSERVATION_WORKER_UNAVAILABLE` | Check Python 2 availability, worker health and system load. |
| `OBSERVATION_DEPENDENCY_UNAVAILABLE` or `OBSERVATION_TOPIC_UNAVAILABLE` | Check the Melodic message packages and availability of the configured laser stream. |
| `STALE_OBSERVATION` | The sample exceeded 2.5 seconds or its cached clock became unreliable. Check clock alignment and sample cadence. |
| `OBSERVATION_ONLY` | The diagnostic socket rejects control operations, including emergency stop. Use the designated control channel. |

#### Record Limo scan summaries

Install the `recording` extra with the same Core build. With the observer above
running, choose a **new** directory under an existing parent. The command reads
cached summaries only. It never opens a ROS connection or starts a controller.

```bash
rosclaw practice record-scan --socket "$ROSCLAW_HOME/run/observe.sock" \
  --samples 6 --out ./laser-check --json
```

The default is five distinct source stamps (allowed range 1–300). The first
read uses the startup wait above. After each sample the client polls every
200 ms for up to three seconds for a new stamp. Repeated cache hits are
skipped. A stale sample, conflicting duplicate, backward timestamp, frame
change, observer restart or changed Body binding aborts the capture. The
client buffers the summaries before opening the recording. Use only a
successful result with `ok=true`. Discard any incomplete directory on error.

Keep the entire output directory together. The JSON result names the
`practice_id`, MCAP path, SHA-256, sample count and elapsed time between first
and last receipt (zero for one sample). Each event retains the original
ROS header stamp, unknown clock domain and Body binding. These historical
summaries exclude raw beams, pose and motion authorization. For optional
SeekDB indexing after provisioning, pass the returned ID as `PRACTICE_ID`
and use your configured memory scope.

```bash
rosclaw db practice-recordings --data-root ./laser-check \
  --practice-id "$PRACTICE_ID" --scope "$ROSCLAW_MEMORY_SCOPE" \
  --outbox "$ROSCLAW_HOME/recording-outbox.db" --index-chunks
```

### Limo ROS1 pose observations

A signed Limo ROS1 Pack can declare `observation.protocol` as
`rosclaw.limo.robot-pose-worker.v2` and a `max_age_ms` between 500 and 5000.
The daemon starts the read-only collector through the revision-locked Adapter.
The operator must configure `ROS_MASTER_URI` in the daemon's service environment
with an explicit port that matches the instance's `ros1://` host and port. The
ROS Melodic environment must expose `rospy` and `tf` to `/usr/bin/python2`.
An absent or mismatched endpoint is reported in the daemon's Pack status.
Navigation and initial-pose workers also require this match before launch.
Recovery retains the recorded goal when the configured endpoint differs, so
the operator can restore the correct binding and investigate the pending goal.

`get_robot_state` reads the daemon's cached `map` → `base_link` pose and includes
its original TF timestamp. If the collector has no valid sample, the call reports
unavailable provenance. If an older cached sample exceeds the signed freshness
limit, it is marked stale. Manual instance binding permits this read-only query.
The response carries `usable_for_real_execution=false`. Action preflight,
operator approval, and physical verification use their existing contracts.

### Candidate Limo joint diagnostics

`--observe-only limo-diagnostics` requires a **new signed** Limo Pack declaring
both the pose protocol above and `observation.diagnostics_protocol` set to
`rosclaw.limo.diagnostics.v1`. The locked TF worker must implement the fixed
diagnostic channel. The bundled 0.1.32 Pack cannot open it. Keep using
`limo-scan` with that Pack. The `record-scan` command only accepts that
single-stream profile.

The candidate observer reads map → base_link TF, odom → base_link twist and
laser returns. The MCP observe profile reports each header stamp in its own
section. It requires ROS wall time, limits the span across the three stamps
to 500 ms, and rejects a wall/ROS receipt discrepancy above 50 ms. The
oldest stamp determines expiry under the tighter of the signed limit and
2.5 seconds. A missing or regressing input invalidates the joint sample.
These are provisional diagnostic bounds. They do not establish synchronized
sensing, a calibrated map, stopping, or permission to move. The observer
registers no actuators and has no command ledger. Qualification requires
separate hardware evidence from the signed pair.

## Support Tiers

| Tier | Meaning |
|---|---|
| `H0_INDEXED` | Metadata only. |
| `H1_CONTRACT_VERIFIED` | Signed Pack, schemas, dependencies, policy, Body profiles, and fail-closed loader pass. |
| `H2_SIMULATION_VERIFIED` | A physics-backed path passes; not applicable to this perception-only camera Pack. |
| `H3_HARDWARE_READ_VERIFIED` | Live identity, stream profiles, real artifacts, hashes, receipt, and independent physical observation pass. |
| `H4_HARDWARE_ACTUATION_VERIFIED` | Independent real actuation acceptance passes; not applicable to this Pack. |
| `H5_AGENT_BLACKBOX_VERIFIED` | An external Agent completes the guarded path without direct driver access. |
| `H6_REFERENCE_SUPPORTED` | A maintained reference release has passed H5 and its published support contract. |

A local read-only run can produce an `H3_HARDWARE_READ_VERIFIED` candidate.
It never edits canonical product status and never self-declares independent
observation. Until an independent hardware report is reviewed, the bundled
RealSense Integration remains H1 in `src/rosclaw/product/status.yaml`.

Candidate receipt validation requires the canonical REAL action/body contract,
an exclusive body resource lease, ordered timestamped control transitions,
driver ACK and verification decisions, and color/depth hashes and modification
times consistent with the receipt execution window.

## Current Limits

- No independent D405/D435i hardware evidence is committed yet.
- No RealSense H5 external-Agent run is committed yet.
- The current receipt records a host-side capture-completion timestamp; it does
  not yet carry a device-native frame timestamp or hardware clock correlation.
- Execution receipts are canonical Runtime records but are not yet signed by a
  machine identity; H3 therefore still requires independent evidence review.
- Native device ACL isolation must still be validated on the hardware host.
- The daemon permit/action ledger is durable and authenticated across restart,
  but automatic compaction, TPM-backed keys, and a remote witness are not implemented.
- The current Integration installer supports trusted built-in/local Integration
  directories; Hub publication and remote Robot Integration resolution remain open.
- RH56 has a real LeRobot/SerialModbus path and developer-observed hardware
  evidence, but it is not yet packaged as a production daemon-side signed Robot
  Integration Worker. Do not advertise an RH56 install command until that migration passes.
