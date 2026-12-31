---
name: rosclaw-robot
description: Check ROSClaw runtime readiness by reading the MCP resource rosclaw://daemon/status on server rosclaw. Use MCP directly without shell access. Skill instructions are available at rosclaw://skills/rosclaw-robot/SKILL.md. For authorized SHADOW work call request_action once, then get_action_status with the same ID. For REAL use request_guarded_action. Cancel tasks or verify results.
---

## Start with observations

For runtime readiness, use `get_runtime_status` or read `rosclaw://daemon/status`. For a status-only request, read once and report `daemon_instance_id`, `supervision_state` and the observed `daemon_blocker_values`. A null value means unknown. An empty list still requires fresh capability and operator checks. The observation always has `usable_for_real_execution=false` because it cannot authorize motion. REAL work requires an ARMED daemon, privilege separation, an intact writable ledger, no recovery requirement and no latched stop. These checks alone grant no permission. If the daemon is unavailable, quote `error.code`, report the state as unknown and stop.

Use `get_robot_state` and `list_body_capabilities` for the selected robot. Check frame, readiness, and the advertised action contract before preparing a target. Use the catalog's `robot_id` and `body.body_snapshot_hash` for the action. A state error or unavailable capability is a reason to diagnose the connection before submitting motion.

## Read the current sample

Use `get_robot_state` once for the latest sample, including the frame currently
loaded in REPLAY. Quote `body_state.source` exactly, `is_stale` and the requested
values in `body_state.raw`. Even a stale frame can answer a question about that
recording. Replay never establishes live readiness or permission to move.

For replay goals in millimetres pass `replay_offset` on the first read.
Resolve any ambiguity about the reference before submitting an action.

Both references yield an **absolute** target. Choose the starting point from the
user's instruction, even when the actuator takes an absolute coordinate.

- Use origin only for a displacement from zero (相对原点).
  `{"replay_offset":{"field":"y_m","reference":"origin","offset_mm":-12}}`
  gives −12 / 1000 = −0.012 m regardless of the recorded position.
- For a displacement from the sample (从回放位置出发), use
  `{"replay_offset":{"field":"y_m","reference":"recorded_position","offset_mm":-12}}`.
  This subtracts 12 mm from the recorded y. Only set `round_reference_mm` if
  the user asked to round the sample first.

Before any authorized SHADOW submission check that `target_m - reference_m`
equals the signed displacement in metres and that the absolute target is in
bounds. If the capability takes `target_m`, copy the returned `replay_offset.target_m`
verbatim into `arguments.target_m`. Repeat the same `replay_offset` **input**
beside `arguments` in `request_action`. The tool rechecks the latest recorded
coordinate for that body before submission. It cannot pin a moving replay.
On mismatch stop and report the discrepancy. Even with a COMPLETED receipt,
check the final measurement against the user's target before claiming success.

## Inspect historical evidence

For original errors on the newest match by body, domain and terminal state alone,
read `rosclaw://history/{body_id}/{domain}/{final_state}`
on local stdio. Substitute the body ID, uppercase domain and terminal state.
Report the historical action ID, final state, original error codes and any
omissions. The search covers the newest 20 entries for that body and domain.
If the receipt is unavailable, quote the error code and report the outcome
as unknown. A state in a query is only a filter. An empty window cannot
establish that no such event occurred.

Use `query_memory` to find past actions for a known body. For the newest match set
`top_k` to 1. Cite `hits[0].evidence.evidence_id` and read `action_id`, `fault_code`
and `final_state` directly from `hits[0].value`. These fields need no further
receipt or status call. On ABSTAIN stop and report the gap.
For multi-source questions, report each supported answer even if another
source is missing. A missing document cannot be recovered by repeatedly
searching sensor streams or fetching an unrelated action receipt. Keep the exact
fault even if a more specific fault name looks similar. For example, to inspect
SHADOW results, replace the example body ID with the one from the inventory.

```json
{"query":{"body_id":"example-body","allowed_domains":["SHADOW"],"episode_search":{},"top_k":3}}
```

Pass `query` as an object. To find a named primary fault, use `fault_code`.
Omit `final_state` unless the user explicitly asks to filter by a specific
outcome. To report the outcome, read it from the returned record. Guessing
`FAILED` would miss blocked, timed-out or orphaned actions.

For example, to look up a lost action lease across all outcomes, use

```json
{"query":{"body_id":"example-body","allowed_domains":["SHADOW"],"episode_search":{"fault_code":"ACTION_LEASE_EXPIRED"}}}
```

An expired execution deadline maps to `ACTION_DEADLINE_EXPIRED`.
A timeout alone cannot distinguish these causes.
Use `not_before` (inclusive) and `before` (exclusive) for dated requests,
including UTC offsets. Preserve the requested body and execution domain.
Older records may lack a public fault. Never infer an obstacle, map change
or physical stop from a failure code alone.
Keep the original scope and filters. Only if asked for the original receipt
or error details, pass **both** fields in that hit's `get_execution_receipt` object
unchanged to `get_execution_receipt` or `explain_execution`. If the digest
is unavailable or mismatched, report that the record could not be reconciled.
Never retry without the digest or repeat the action to recover a receipt.

For indexed history alone, replace `episode_search` with the selected
`action_id` and set `expected_fact_sha256` to its `evidence.digest_sha256`.
Keep body and domain fixed. The operator configures scope. Stop if the
selected record is missing or ambiguous.
When the answer requires the original PowerContext Source, set
`include_powercontext: "required"` with only `action_id` or `episode_search`
and `top_k: 1`. On abstention, report the gap and stop. Never relax that
requirement or use a historical action to infer a separate decision.

For a PowerContext reference, set `include_powercontext: true` in the same
query as `episode_search` (checks the first returned action) or `action_id`
(checks that exact action). Cite `hits[].powercontext.source_id` for the original
Source. Cite `artifact_id` and integer `revision` separately from the
SeekDB evidence ID and source revision. If the link is missing, report
`omissions.powercontext`. A withdrawn artifact cannot support a current
recommendation. Do not request credentials.
Report partial results and abstentions. A dispatch acknowledgement does
not establish task success. Historical evidence cannot establish current
readiness or authorize execution.

The recording examples below use `UNKNOWN` for captures without verified
provenance. For a mock session or an imported test fixture, substitute
`allowed_domains=["FIXTURE"]` throughout. Keep the requested domain on
every page. Neither domain can demonstrate physical execution.

**Known time and context**. Omit `recording_streams`. Search across batches in
one `query_memory` call using `body_id`, `allowed_domains=["UNKNOWN"]`,
`recent_recordings=true`, `recording_window` and `recording_search`.

**Discovering a window**. For a named batch, call `query_memory` directly with the batch name as
`practice_id`, the body ID, `allowed_domains=["UNKNOWN"]` and `recording_streams={}`.
For an indexed capture of unknown name, use `query_memory` with the body ID,
`allowed_domains=["UNKNOWN"]` and `recent_recordings=true`. Replace
`recent_recordings` with the hit's `evidence.evidence_id` as `recording_id`
and `recording_streams={}`. Choose the requested stream in
`value.recording_streams.streams`. Replace `recording_streams` with that
row's exact `recording_window`. Keep all revisions and decimal time strings.
An earlier page is available when `earlier_end_ns` is present and non-null.

For each follow-up, pair `recording_id` or `practice_id` with the same hit's
`evidence.digest_sha256` as `expected_recording_fact_sha256`. For similarity,
pin the reference inside `similar_to`. Only pin the outer recording for an
exact candidate. Never substitute the asset hash. Stop on `FACT_DIGEST_MISMATCH`.
Report `matches_truncated` and omissions before drawing conclusions.

Choose the selector that matches the observation.

- For a position, keep `map_revision` in the window. In `recording_search` set
  `modality="spatial"`, `near_xyz_m=[x,y,z]` and a positive `radius_m` in meters.
  Use the requested center and radius in the recorded frame.
- For a gyro or foot contact set `modality="motion-contact"`.
- For a color or depth sample first set only `modality="visual"`. Omit both
  `pixels_uv` and `event_id` during discovery. On a unique match replace
  `recent_recordings` with the hit's evidence ID as `recording_id`. Keep the
  same window and add the matched `event_id` and `pixels_uv=[[column,row]]`
  inside `recording_search` for the second query. Stop on ABSTAIN.
  For `RGB_ONLY`, use recorded labels or color similarity only. Report depth
  as unavailable. Omit pixel sampling and never relax requested depth gates.

For a model detection use modality `visual` and the exact `object_label`.
Keep the hit's recording ID for event readback. State any limits in `omissions`.
Never guess a frame, calibration or map to get a match.

For similar views across all recent recordings, copy the reference stream's
`recording_window`, changing only its start and end to the requested log range.
For all times use `"0"` and `"18446744073709551615"`. Use `recent_recordings=true`
without an outer batch ID. Set `recording_search` like this, replacing all example
values with the requested criteria and reference metadata.

```json
{"modality":"visual","similar_to":{"practice_id":"run-1","event_id":"cam-0","log_time_ns":"120","max_cosine_distance":0.2,"depth_uv":[120,90],"max_depth_delta_m":0.01}}
```

For the last frame of a stream use its `last_event_id` and the original
`end_ns` string for `log_time_ns`. Omit both depth fields unless requested
for a fixed view. Cite the returned practice and event IDs. Similarity and
historical model labels cannot establish current object identity.

## Request and supervise work

- For a configured Robot Pack, pass the exact `body_id`. Omit `body_snapshot_hash` to bind the installed snapshot before confirmation. Keep an explicitly requested snapshot unchanged. If it is stale, stop and report the conflict. A standalone executor requires a separately verified snapshot. Never guess a hash.
- Use `request_action` for SHADOW validation. Submit REAL work through `request_guarded_action` with the exact target, constraints, and expected effect visible to the operator. On `APPROVAL_PENDING`, save `proposal.request_id`, `proposal.daemon_instance_id` and `proposal.created_at`. Pass the first two as `request_id` and `expected_daemon_instance_id` to `get_approval_status` or `cancel_approval`. If withdrawal is uncertain, query once using the same pair. Never substitute a different daemon instance or repeat the withdrawal.
- For a RealSense D400 frame, check the exact instance with `describe_capability`. The signed `camera.capture_rgbd` contract uses REAL, `arguments={}` and `required_evidence="PHYSICALLY_OBSERVED"`. Keep both hashes and the original action ID. To recheck the files, call `get_execution_receipt` with that ID as `run_reference` and `verify_rgbd=true`. Report the separate `rgbd_verification` result. Missing files, a host timestamp or an unavailable risk model cannot establish scene safety. Never launch or reset a camera through another tool.
- Follow the returned action ID with `get_action_status`. A short wait or a lost reply can leave an action active. Read the original action or approval before considering another submission.
- Keep the ROSClaw MCP transport alive while the host owns the action. The daemon controls authorization, lease deadlines, and behavior on disconnect. Use the MCP boundary for motion and stop requests.

## Recover a lost action ID

Save the ticket's `action_id` and `action_ref` together across sessions.
For deferred approval, check the original `get_approval_status` result against
the saved request, daemon instance and creation time. Once submitted, save
`proposal.action_id` and `proposal.action_ref` from that same record.
On status, receipt and explanation reads, pass the saved `action_ref` as
`expected_action_ref` with the ID. It identifies one submission and grants
no control. Keep any historical fact digest too. If the reference fails to
match or cannot be checked, stop and report uncertainty. Never drop or
replace the reference to get a result.

For `cancel_action`, supply the original ID and `expected_action_ref`. If the
reply is lost, check the same pair with `get_action_status`. Do not resend.
A cancellation request does not confirm a physical stop. Emergency stop
works independently of the ticket.

If the ID is missing, call `get_action_status` with only `active_for_body` set to the exact body ID.
This lists up to eight queued or running actions for the same Unix user. Check
the daemon instance, capability, body snapshot and deadline before following
the original `action_id`. If you saved a reference, require an exact match.
Without it, even one candidate cannot prove which task you lost. If several
match, report the ambiguity. An empty
or truncated result cannot rule out a dispatch. Never issue another action to
recover state. These reads leave the original owner and lease unchanged.
Report sensor observations separately from queue state and historical memory.
When a confirmation returns `OUTCOME_UNKNOWN`, keep both lookup IDs. A null
`command_dispatched` means the submission is uncertain. A true value confirms
daemon submission only. Verify the outcome from the receipt and observations.

## Verify the outcome

Pass the original action ID as `run_reference` to `get_execution_receipt` and `explain_execution` for terminal results. Report the achieved pose or observed effect from those results. For cancellation, distinguish the request, the ROS goal acknowledgement, and the stop observation. Use `emergency_stop` when an immediate stop is requested. If stop evidence is unavailable, report the uncertainty to the operator and keep the original action ID.
