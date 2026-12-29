# ROSClaw CLI Command Form

这份表单列出常用命令和部分兼容命令。请用 `rosclaw commands --json` 查看已安装版本的命令目录，用各子命令的 `--help` 核对参数。

## Core commands

For RGB-D, `rosclaw test realsense --body BODY --action-id ACTION --json`
rechecks an existing capture. `rosclaw bench realsense --input FILE --output DIR
[--duration SECONDS] [--json]` analyzes a [recorded summary](ROBOT_PACKS.md#analyze-a-recorded-rgb-d-summary)
offline. Both commands leave camera control with rosclawd.

| Command | Description | Usage |
|---------|-------------|-------|
| `rosclaw` | ROSClaw - Self-Evolving Runtime Infrastructure for Physical AI & Embodied Agents | `rosclaw [-h] [--version] {init,setup,daemon,app,run,start,status,...} ...` |
| `daemon` | Inspect or call the local rosclawd control plane | `rosclaw daemon [-h] {serve,status,acknowledge-recovery,arm,permit-issue,disarm,session-create,session-heartbeat,session-status,session-close,request-action,action-status,receipt,cancel,renew-action,worker-status,worker-start,worker-stop,worker-restart,emergency-stop,security-check,stop} ...` |
| `app` | Install, author, and run Capability Apps | `rosclaw app [-h] {install,list,init,add,validate,run} ...` |
| `init` | Prepare the active workspace or DIR. Use --force to back up and fill missing settings. | `rosclaw init [-h] [--force] [DIR]` |
| `run` | Foreground alias for `daemon serve` | `rosclaw run --help` |
| `start` | Foreground alias for `daemon serve` | `rosclaw start --help` |
| `status` | Show runtime status | `rosclaw status [-h] [--json] [{modules,capabilities}]` |
| `stop` | Request daemon shutdown as the service UID | `rosclaw stop [--socket PATH] [--json]` |
| `runtime` | Inspect backends, run diagnostics or manage rosclawd | `rosclaw runtime {backends,doctor,start,status,stop} ...` |
| `dashboard` | Open/show dashboard | `rosclaw dashboard [-h] [--open]` |
| `doctor` | Run health diagnosis | `rosclaw doctor [-h] [--level {package,configured,runtime,connected,execution,verified}] [--ros2] [--ros] [--endpoint ENDPOINT] [--bootstrap] [--full] [--fix] [--json] [--gpu] [--network]` |
| `firstboot` | Run ROSClaw first boot wizard | `rosclaw firstboot [-h] [--yes] [--workspace WORKSPACE] [--profile {offline,cloud,hybrid}] [--robot ROBOT] [--safety {strict,moderate,relaxed}] [--enable-sandbox] [--disable-sandbox] [--enable-mcp] [--disable-mcp] [--enable-ros2] [--enable-memory] [--enable-practice] [--enable-auto] [--telemetry] [--no-telemetry] [--dev] [--force] [--dry-run] [--json]` |
| `config` | Configuration commands | `rosclaw config [-h] {show,path,validate,edit} ...` |
| `profile` | Profile management | `rosclaw profile [-h] {list,use,current} ...` |
| `uninstall` | Uninstall ROSClaw | `rosclaw uninstall [-h] [--keep-data] [--purge]` |
| `logs` | Show runtime logs | `rosclaw logs [-h] [--tail TAIL] [--level {DEBUG,INFO,WARNING,ERROR,CRITICAL}] [--module MODULE] [--files FILES]` |
| `events` | EventBus commands | `rosclaw events [-h] [--tail TAIL] {tail,publish,list} ...` |
| `ros` | ROS bridge commands | `rosclaw ros [-h] {ping,discover,compile,list-capabilities,inspect-capability,validate-capability,execute-capability,emergency-stop} ...` |
| `body` | Body / embodiment commands | `rosclaw body [-h] {init,create,switch,remove,list,validate,render,show,state,query,fault,maintenance,calibration,retrofit,capability,link-eurdf,inspect,diff,update-state,note,history,export,fleet-compat} ...` |
| `hub` | ROSClaw Hub asset discovery, verification, and lifecycle | `rosclaw hub [-h] {validate,ref,schema,login,whoami,logout,sync,search,verify,policy,install,uninstall,update,list,publish} ...` |
| `robot` | Robot registry and Integration commands | `rosclaw robot [-h] {discover,install,add,configure,rebind,verify,status,list,inspect,validate} ...` |
| `how` | How recovery commands | `rosclaw how [-h] {explain,recover,advise,decide,replay-patch,selective-metrics} ...` |
| `provider` | Provider commands | `rosclaw provider [-h] {list,invoke} ...` |
| `auto` | Auto self-evolution commands | `rosclaw auto [-h] {init,run,status,champion,deadends,report} ...` |
| `skill` | Skill commands | `rosclaw skill [-h] {list,check,invoke,champions,lineage,rollback,init,validate,mine,eval,promote,package,verify-package,upload} ...` |
| `sandbox` | Sandbox commands | `rosclaw sandbox [-h] {list-worlds,validate,run,replay,check} ...` |
| `runtime` | Runtime backend commands | `rosclaw runtime [-h] {backends} ...` |
| `firewall` | Firewall safety checks | `rosclaw firewall [-h] {check} ...` |
| `forge` | Forge bundle commands | `rosclaw forge [-h] {sdk-to-mcp,validate,install} ...` |
| `memory` | Memory commands | `rosclaw memory [-h] {status,query,explain} ...` |
| `practice` | Practice episode commands | `rosclaw practice [-h] {list,show,replay,export} ...` |
| `know` | Knowledge base queries | `rosclaw know [-h] {search,robot,recommend} ...` |
| `sense` | Body sense and readiness commands | `rosclaw sense [-h] {now,state,readiness,watch,events,explain} ...` |
| `fleet` | Fleet-wide body operations | `rosclaw fleet [-h] {status,stop} ...` |
| `demo` | Run demonstration scenarios | `rosclaw demo [-h] {mobile-pid,tabletop-grasp} ...` |
| `agent` | Agent onboarding and diagnostics | `rosclaw agent [-h] {plugins,install,init,doctor,test} ...` |
| `mcp` | MCP server commands | `rosclaw mcp [-h] {serve,install,list,health} ...` |

## Body commands

| Command | Description | Usage |
|---------|-------------|-------|
| `body init` | Initialize the legacy body or register an instance in an existing registry. Forced replacement archives the previous directory under `bodies/_archive/` | `rosclaw body init [-h] --robot ROBOT [--profile PROFILE] [--name NAME] [--workspace WORKSPACE] [--force] [--no-alias] [--render] [--validate] [--body BODY]` |
| `body create` | Create and select a registered body. Use `--force` to archive and replace an existing instance | `rosclaw body create [-h] --robot ROBOT --name NAME [--nickname NICKNAME] [--workspace WORKSPACE] [--force] [--no-alias]` |
| `body switch` | Switch the active body | `rosclaw body switch [-h] [--workspace WORKSPACE] body_id` |
| `body remove` | Remove a body instance | `rosclaw body remove [-h] [--workspace WORKSPACE] [--archive] body_id` |
| `body list` | List registered bodies | `rosclaw body list [-h] [--workspace WORKSPACE] [--json]` |
| `body validate` | Validate body workspace | `rosclaw body validate [-h] [--json] [--workspace WORKSPACE] [--body BODY]` |
| `body render` | Force re-render of EMBODIMENT.md and summaries | `rosclaw body render [-h] [--workspace WORKSPACE] [--body BODY]` |
| `body show` | Show body summary | `rosclaw body show [-h] [--agent] [--workspace WORKSPACE] [--body BODY]` |
| `body state` | Print unified body state | `rosclaw body state [-h] [--json] [--workspace WORKSPACE] [--body BODY]` |
| `body query` | Ask a question about the body | `rosclaw body query [-h] [--workspace WORKSPACE] [--json] [--body BODY] question` |
| `body fault` | Manage known faults | `rosclaw body fault [-h] {add,resolve} ...` |
| `body fault add` | Add a known fault | `rosclaw body fault add [-h] --component COMPONENT --severity {low,medium,high,critical} --summary SUMMARY [--workspace WORKSPACE] [--body BODY]` |
| `body fault resolve` | Resolve a known fault | `rosclaw body fault resolve [-h] [--summary SUMMARY] [--workspace WORKSPACE] [--body BODY] fault_id` |
| `body maintenance` | Add maintenance event | `rosclaw body maintenance [-h] {add} ...` |
| `body maintenance add` | Add a maintenance event | `rosclaw body maintenance add [-h] [--type {maintenance,repair,inspection,incident,safety}] --component COMPONENT --summary SUMMARY [--workspace WORKSPACE] [--body BODY]` |
| `body calibration` | Calibration commands | `rosclaw body calibration [-h] {update} ...` |
| `body calibration update` | Update calibration from a YAML file | `rosclaw body calibration update [-h] --file FILE [--workspace WORKSPACE] [--body BODY]` |
| `body retrofit` | Record a hardware retrofit | `rosclaw body retrofit [-h] {add} ...` |
| `body retrofit add` | Record a retrofit | `rosclaw body retrofit add [-h] --component COMPONENT --type {sensor_install,tool_install,actuator_swap,structural_mod,other} --summary SUMMARY [--workspace WORKSPACE] [--body BODY]` |
| `body capability` | Manage capabilities | `rosclaw body capability [-h] {disable,degrade,enable} ...` |
| `body capability disable` | Disable a capability | `rosclaw body capability disable [-h] --reason REASON [--workspace WORKSPACE] [--body BODY] capability_id` |
| `body capability degrade` | Degrade a capability | `rosclaw body capability degrade [-h] [--mode {slow,sim_only,restricted_workspace,human_supervised}] --reason REASON [--workspace WORKSPACE] [--body BODY] capability_id` |
| `body capability enable` | Enable a capability | `rosclaw body capability enable [-h] [--after-validation AFTER_VALIDATION] [--workspace WORKSPACE] [--body BODY] capability_id` |
| `body link-eurdf` | Link current body to an e-URDF profile | `rosclaw body link-eurdf [-h] [--version VERSION] [--instance-id INSTANCE_ID] [--nickname NICKNAME] [--workspace WORKSPACE] [--force] [--mode {copy,lock-only}] [--body BODY] profile_id` |
| `body inspect` | Inspect current body state | `rosclaw body inspect [-h] [--json] [--agent] [--source-trace] [--capabilities] [--components] [--skills] [--body BODY]` |
| `body diff` | Compare body states | `rosclaw body diff [-h] [--against AGAINST] [--format {text,json,patch}] [--only ONLY] [--body BODY]` |
| `body update-state` | Update body instance state | `rosclaw body update-state [-h] [--set SET] [--unset UNSET] [--enable-capability ENABLE_CAPABILITY] [--disable-capability DISABLE_CAPABILITY] [--component-status COMPONENT_STATUS] [--reason REASON] [--source SOURCE] [--dry-run] [--no-skill-check] [--from-ros] [--ros-endpoint ROS_ENDPOINT] [--body BODY]` |
| `body note` | Add a maintenance/incident note | `rosclaw body note [-h] [--type {note,maintenance,calibration,incident,repair,inspection,safety}] [--severity {info,warning,critical}] [--affects AFFECTS] [--tags TAGS] [--author AUTHOR] [--body BODY] message` |
| `body history` | List body snapshots | `rosclaw body history [-h] [--json] [--workspace WORKSPACE] [--body BODY]` |
| `body export` | Export body directory as an archive | `rosclaw body export [-h] [--format {zip,tar}] [--workspace WORKSPACE] [--body BODY] dest` |
| `body fleet-compat` | Aggregate skill compatibility across all bodies | `rosclaw body fleet-compat [-h] [--workspace WORKSPACE] [--json] [--body BODY]` |

## Sense commands

| Command | Description | Usage |
|---------|-------------|-------|
| `sense now` | Get current BodySense snapshot | `rosclaw sense now [-h] [--mock MOCK] [--robot-id ROBOT_ID] [--json]` |
| `sense state` | Show detailed BodyState | `rosclaw sense state [-h] [--mock MOCK] [--robot-id ROBOT_ID] [--json]` |
| `sense readiness` | Show body readiness | `rosclaw sense readiness [-h] --task TASK [--mock MOCK] [--robot-id ROBOT_ID] [--json]` |
| `sense watch` | Watch body sense stream | `rosclaw sense watch [-h] [--mock MOCK] [--robot-id ROBOT_ID] [--interval INTERVAL] [--limit LIMIT]` |
| `sense events` | Show recent body events | `rosclaw sense events [-h] [--mock MOCK] [--robot-id ROBOT_ID] [--limit LIMIT] [--json]` |
| `sense explain` | Explain task block | `rosclaw sense explain [-h] --task TASK [--mock MOCK] [--robot-id ROBOT_ID]` |

## Skill commands

| Command | Description | Usage |
|---------|-------------|-------|
| `skill list` | List packaged readers and handler availability | `rosclaw skill list [--json]` |
| `skill check` | Inspect a manifest or compare all skills with the current Body | `rosclaw skill check (SKILL_ID or --all) [--workspace DIR] [--json]` |
| `skill invoke` | Read existing evidence with a packaged skill. Alias `skill run` | `rosclaw skill invoke SKILL_ID [JSON_OBJECT] [--body BODY_ID] [--workspace DIR] [--trace-id TRACE_ID] [--json]` |
| `skill champions` | Skill champion management | `rosclaw skill champions [-h] {list} ...` |
| `skill lineage` | Show skill lineage | `rosclaw skill lineage [-h] skill_id` |
| `skill rollback` | Rollback skill to version | `rosclaw skill rollback [-h] --to TO skill_id` |
| `skill init` | Initialize a new skill package from a template | `rosclaw skill init [-h] [--robot ROBOT] [--category CATEGORY] [--namespace NAMESPACE] [--template TEMPLATE] [--output OUTPUT] [--force] name` |
| `skill validate` | Validate a skill package against the ROSClaw Skill Hub schema | `rosclaw skill validate [-h] [--name NAME] [--workspace WORKSPACE] [--json] [skill_dir]` |
| `skill mine` | Mine a candidate skill from a source artifact | `rosclaw skill mine [-h] --from SOURCE --task TASK [--robot ROBOT] [--output OUTPUT] [--candidate CANDIDATE] [--json]` |
| `skill eval` | Evaluate a skill candidate against evaluation evidence | `rosclaw skill eval [-h] [--name NAME] [--candidate CANDIDATE] [--mode {replay,sandbox}] [--save-evidence] [--json] [skill_dir]` |
| `skill promote` | Promote a skill to a new lifecycle stage/version | `rosclaw skill promote [-h] --to-version TO_VERSION [--stage STAGE] [--require-eval-pass] [--workspace WORKSPACE] [--json] skill_ref` |
| `skill package` | Package a skill into a distributable archive | `rosclaw skill package [-h] [--name NAME] [--output OUTPUT] [--format {tar.gz}] [--include-evidence {none,summary,full}] [--workspace WORKSPACE] [--json] [skill_dir]` |
| `skill verify-package` | Verify a packaged skill archive | `rosclaw skill verify-package [-h] [--json] archive` |
| `skill upload` | Upload a skill package to the ROSClaw Hub | `rosclaw skill upload [-h] [--name NAME] [--visibility {public,private,org,unlisted}] [--hub-base-url HUB_BASE_URL] [--api-key-env API_KEY_ENV] [--dry-run] [--force] [--workspace WORKSPACE] [--json] [skill_dir]` |

## Robot commands

| Command | Description | Usage |
|---------|-------------|-------|
| `robot list` | List available robots | `rosclaw robot list [-h] [--json]` |
| `robot install` | Install and verify a signed Robot Integration | `rosclaw robot install SOURCE [--install-adapter] [--json]` |
| `robot inspect` | Inspect robot profile | `rosclaw robot inspect [-h] [--json] robot_id` |
| `robot validate` | Validate robot e-URDF | `rosclaw robot validate [-h] robot_id [--json]` |
| `robot discover` | Read-only supported-device discovery | `rosclaw robot discover [--type camera] [--backend auto\|sdk\|sysfs] [--json]` |
| `robot add` | Compatibility alias for `robot install` | `rosclaw robot add SOURCE [--install-adapter] [--json]` |
| `robot rebind` | Bind a reviewed Body snapshot | `rosclaw robot rebind INSTANCE --body-snapshot HASH [--home HOME] [--json]` |
| `robot configure` | Bind an Integration to a device and Body instance | `rosclaw robot configure INTEGRATION [--instance ID] [--serial SERIAL] [--json]` |
| `robot verify` | Produce contract or hardware-read evidence | `rosclaw robot verify TARGET [--stage contract\|read-only] [--receipt FILE] [--json]` |
| `robot status` | Show installed Integration or instance readiness | `rosclaw robot status TARGET [--json]` |

## Daemon commands

| Command | Description | Usage |
|---------|-------------|-------|
| `daemon serve` | Run rosclawd in the foreground | `rosclaw daemon serve [--socket PATH] [--socket-mode MODE] [--socket-group GROUP] [--robot-id ID] [--observe-only limo-scan]` |
| `daemon robot-state` | Read a cached observation with its provenance. See [Limo diagnostics](ROBOT_PACKS.md#limo-laser-diagnostics) | `rosclaw daemon robot-state [--socket PATH] --json` |
| `daemon inventory` | List registered modes and observation status | `rosclaw daemon inventory [--socket PATH] --json` |
| `daemon status` | Show Runtime supervision, Sessions, workers, ledger, and recovery | `rosclaw daemon status [--json]` |
| `daemon acknowledge-recovery` | Persist daemon-UID review of interrupted REAL evidence | `rosclaw daemon acknowledge-recovery --review-id REVIEW_ID --reason REASON [--json]` |
| `daemon arm` | Arm this daemon generation as the service UID | `rosclaw daemon arm --reason REASON [--json]` |
| `daemon permit-issue` | As the service UID, approve one exact REAL action for a target Agent UID | `rosclaw daemon permit-issue ACTION_JSON --principal-id ID --target-uid UID --reason REASON [--expires-in SEC] [--json]` |
| `daemon disarm` | Disarm and request coordinated safety stop | `rosclaw daemon disarm --reason REASON [--json]` |
| `daemon session-create` | Create a scoped Agent Session | `rosclaw daemon session-create --session-id ID --actor-id ID --agent-framework NAME --body BODY --capability CAPABILITY [--ttl-ms MS] [--json]` |
| `daemon session-heartbeat` | Renew a Session heartbeat | `rosclaw daemon session-heartbeat SESSION_ID [--json]` |
| `daemon session-status` | Read one Session | `rosclaw daemon session-status SESSION_ID [--json]` |
| `daemon session-close` | Close a Session and apply orphan policy | `rosclaw daemon session-close SESSION_ID [--reason REASON] [--json]` |
| `daemon request-action` | Submit canonical ActionEnvelope JSON and optionally wait for terminal status | `rosclaw daemon request-action ACTION_JSON [--wait SEC] [--json]` |
| `daemon action-status` | Read queued or terminal Action status | `rosclaw daemon action-status ACTION_ID [--json]` |
| `daemon receipt` | Read an owned ExecutionReceipt and optionally check its historical fact digest | `rosclaw daemon receipt ACTION_ID [--expected-fact-sha256 HEX] [--json]` |
| `daemon cancel` | Cancel queued work or request active cancellation | `rosclaw daemon cancel ACTION_ID --expected-action-ref REF [--json]` |
| `daemon renew-action` | Renew Action Lease and Session heartbeat | `rosclaw daemon renew-action ACTION_ID SESSION_ID --expected-action-ref REF [--json]` |
| `daemon worker-status` | Show Adapter Worker health | `rosclaw daemon worker-status [WORKER_ID] [--json]` |
| `daemon worker-start` | Start an Adapter Worker as the service UID | `rosclaw daemon worker-start WORKER_ID [--json]` |
| `daemon worker-stop` | Stop an Adapter Worker as the service UID | `rosclaw daemon worker-stop WORKER_ID [--json]` |
| `daemon worker-restart` | Restart an Adapter Worker as the service UID | `rosclaw daemon worker-restart WORKER_ID [--json]` |
| `daemon emergency-stop` | Request emergency stop outside the action queue | `rosclaw daemon emergency-stop [--reason REASON] [--json]` |
| `daemon security-check` | Check the caller's local least-privilege boundary | `rosclaw daemon security-check [--json]` |
| `daemon stop` | Request daemon shutdown as the service UID | `rosclaw daemon stop [--json]` |

## App commands

| Command | Description | Usage |
|---------|-------------|-------|
| `app install` | Install a local or bundled App | `rosclaw app install SOURCE [--home HOME] [--force] [--json]` |
| `app list` | List installed Apps | `rosclaw app list [--home HOME] [--json]` |
| `app init` | Create a minimal App manifest | `rosclaw app init NAME [--path PATH] [--force] [--json]` |
| `app add` | Add a declared Capability step | `rosclaw app add CAPABILITY [--app APP] [--save-as NAME] [--input JSON] [--json]` |
| `app validate` | Validate a local or installed App | `rosclaw app validate [TARGET] [--json]` |
| `app run` | Run an App through rosclawd. [REAL steps need independent review](APPS.md#review-each-real-step). | `rosclaw app run NAME --body BODY [--snapshot HASH] [--mode MODE] [--input JSON] [--json]` |

## Sandbox commands

| Command | Description | Usage |
|---------|-------------|-------|
| `sandbox list-worlds` | List available sandbox worlds | `rosclaw sandbox list-worlds [-h]` |
| `sandbox verify` | Run deterministic MuJoCo sandbox verification | `rosclaw sandbox verify [-h] [--case {ur5e-joint-preview}] [--robot ROBOT] [--world WORLD] [--steps STEPS] [--json]` |
| `sandbox validate` | Validate robot in sandbox | `rosclaw sandbox validate [-h] robot_id` |
| `sandbox run` | Run a sandbox episode | `rosclaw sandbox run [-h] --robot ROBOT [--world WORLD] --task TASK [--backend BACKEND] [--trace-id TRACE_ID]` |
| `sandbox replay` | Strictly replay and verify simulation evidence, or inspect a legacy episode | `rosclaw sandbox replay [episode_id] [--receipt RECEIPT] [--robot ROBOT] [--world WORLD] [--json]` |
| `sandbox validate-evidence` | Check a local MCAP recording, a fixed Lean proof, a pinned MuJoCo trajectory, or a trusted numeric property | `rosclaw sandbox validate-evidence REQUEST.json ARTIFACT` |
| `sandbox check` | Check static profile limits offline | `rosclaw sandbox check [-h] --robot ROBOT --action ACTION [--trace-id TRACE_ID] [--json]` |

For example, `rosclaw sandbox check --robot ur5e --action '{"target":[0.3,0.2,0.4]}' --json`
checks the declared coordinate limits. A perception-only profile accepts a
recognized operation name such as `capture_rgbd` with no extra parameters.
The command rejects unsupported actions, unavailable maps and malformed targets.
An `ALLOW` result covers only those static checks. It provides no assessment of
reachability, obstacles, virtual planes or current device readiness. The JSON
always sets `usable_for_real_execution` to `false`.

`validate-evidence` prints one `rosclaw.validation-result.v1` report. Exit status
is 0 for a verified property, 1 for any other verdict, or 2 for an invalid request.
A report identifies its evidence kind, checked property, input digest and toolchain.
Reports from this command carry `usable_for_real_execution: false`.

On Linux the checkers use Bubblewrap with private PID, mount and network
namespaces. The launcher verifies their identities and waits for the namespace
init process to exit before returning a result, including on cancellation or
timeout. `VALIDATION_WORKER_CLEANUP_UNCONFIRMED` means cleanup could not be
verified within the additional one-second observation window. Inspect the
worker environment before retrying. A cancelled verification job gives no
information about the motion of any robot.

Use the [Lean verifier](../packages/rosclaw-sandbox-lean/README.md) to check
the fixed clamp theorem. Numeric checks require both `--plugin-dir` and
`--plugin-trust`. Keep the operator-managed pins outside the plugin directory.
Requests, results, manifests and audit transcripts reject duplicate JSON keys.

See [headless MuJoCo trajectory validation](mujoco-harness.md) for the
optional plugin, Linux worker isolation requirements, and scenario contract.

Install `.[recording]` from a source checkout to validate a Practice MCAP file.
Save a request with the following structure, using the actual file SHA-256,
recorded robot and Practice IDs, and inclusive nanosecond window.

```json
{
  "schema_version": "rosclaw.validation-request.v1",
  "request_id": "review-observations-001",
  "scope_id": "lab",
  "backend_id": "mcap",
  "backend_version": "1.0",
  "evidence_kind": "REPLAY_ANALYSIS",
  "subject_digest": "0000000000000000000000000000000000000000000000000000000000000000",
  "assumption_digest": "0000000000000000000000000000000000000000000000000000000000000000",
  "property_ids": ["practice.observations.present"],
  "details": {"robot_id": "robot-a", "practice_id": "episode-a", "start_ns": 10, "end_ns": 30}
}
```

Where capture metadata is available, `details.match` can require an exact
`stream_id`, `clock_id`, `clock_epoch` and `frame_id`. Add `body_id`,
`tf_revision` or `calibration_revision` when the query must match that
identity. Reports include source sequence gaps and clock changes. Use
`details.max_source_gap_ns` to report gaps above a selected source-clock
interval. A presence result does not establish cross-device synchronization.

This checker reports the count and timestamps of recorded observations. It
accepts uncompressed and Zstandard MCAP chunks and bounds file, chunk and
message sizes. The assumption digest binds caller context to the request. The
recording property verifies presence and identity within the supplied bytes.

In the Python API, submission snapshots the request. Replacing a queued file
causes a digest mismatch. Each call to `job.result()` returns an independent
copy. Modifying that copy cannot change the job's verdict.

The optional [`rosclaw-sandbox-lean` prototype](../packages/rosclaw-sandbox-lean/README.md)
uses the same command to prove a fixed bound in an abstract numeric model.

## Practice commands

Event-only Practice recording writes to the configured data root. The Python
control-cycle recorder keeps its ring buffer exports in `<data-root>/flywheel`.
Existing `./rosclaw_data` files are left in place. Direct users of the standalone
`DataFlywheel` class retain their existing storage settings.

Practice event writers require JSON objects with unique text keys and finite
measurements. Store binary data separately and use a payload reference.
`JsonlWriter.write` raises on invalid input and `McapWriter.write` returns
`False`. A recording with a rejected observation cannot be sealed as complete.
The MCAP log time and envelope UTC time refer to the same instant.
`source_timestamp_ns` belongs to the device clock and can differ or be absent.
The 1.3 migration keeps both original log timestamps with the source inventory.
An imported recording remains historical evidence.

| Command | Description | Usage |
|---------|-------------|-------|
| `practice list` | List recorded episodes | `rosclaw practice list [-h]` |
| `practice show` | Show episode details | `rosclaw practice show [-h] [--json] episode_id` |
| `practice replay` | Replay episode trace | `rosclaw practice replay [-h] episode_id` |
| `practice record` | Record a deterministic fixture | `rosclaw practice record --fixture FIXTURE --out DATA_ROOT [--json]` |
| `practice verify` | Verify event envelopes and artifacts | `rosclaw practice verify practice_id --data-root DATA_ROOT [--strict] [--json]` |
| `practice distill` | Distill closed-loop evidence | `rosclaw practice distill practice_id --data-root DATA_ROOT [--json]` |
| `practice ingest-seekdb` | Ingest into SeekDB | `rosclaw practice ingest-seekdb practice_id [--seekdb-url MYSQL_DSN] [--json]` |
| `practice query` | Query distilled Practice data | `rosclaw practice query {episodes,failures,body-cognition,sim2real,candidates,interventions,explain-episode,explain-failure} ...` |
| `practice export` | Export Practice artifacts | `rosclaw practice export practice_id --format {parquet,lerobot} --output PATH` |

## Memory commands

| Command | Description | Usage |
|---------|-------------|-------|
| `memory status` | Show memory status | `rosclaw memory status [-h]` |
| `memory query` | Query memory | `rosclaw memory query [-h] [--limit LIMIT] query` |
| `memory action-receipt` | Read a historical fact from scoped SeekDB receipt storage | `rosclaw memory action-receipt ACTION_ID --body BODY --domain DOMAIN` |
| `memory procedure` | Find verified planning evidence for a published simulation procedure | `rosclaw memory procedure SKILL_ID --body BODY --body-snapshot-hash HASH --domain SIMULATION --json` |
| `memory explain` | Explain last failure | `rosclaw memory explain [-h] [--task-id TASK_ID]` |

Set `ROSCLAW_MEMORY_SCOPE` and `ROSCLAW_MEMORY_SEEKDB_URL` in the trusted
operator environment for `memory action-receipt`. Use a SELECT-only SQL account
restricted to the deployment's authorized receipt records. This command reads
the historical receipt by exact identity and returns its digest and source
revision. For live action status, use `rosclaw daemon action-status`.

If more than one source recorded the same scoped action, an unqualified
read returns `FACT_AMBIGUOUS`. To read one selected history hit, pass its
`evidence.digest_sha256` as `--expected-fact-sha256` to `memory action-receipt`
or `memory physical --action-id`. Keep the original body and domain. The reader
requires one intact matching record and never retries without the digest.

`memory procedure` reads the active ContactPush simulation release with the
deployment's pinned registry and role keys. It reports the exact release
receipt and generation. Run `rosclaw memory procedure --help` for the registry
configuration. The result is evidence for planning.

## Know commands

| Command | Description | Usage |
|---------|-------------|-------|
| `know search` | Search knowledge base | `rosclaw know search [-h] [--robot-id ROBOT_ID] query` |
| `know robot` | Show robot knowledge | `rosclaw know robot [-h] [--task TASK] robot_id` |
| `know recommend` | Recommend robots for task | `rosclaw know recommend [-h] task` |

## How commands

| Command | Description | Usage |
|---------|-------------|-------|
| `how explain` | Explain recorded advice | `rosclaw how explain [-h] advice_id` |
| `how recover` | Generate recovery plan | `rosclaw how recover [-h] [--output OUTPUT] episode_id` |
| `how decide` | 回放录制对应的决策 | `rosclaw how decide --body BODY --failure SYMPTOM --data-root ROOT` |
| `how replay-patch` | 按时序合约复核历史回合 | `rosclaw how replay-patch --practice-id ID --data-root ROOT --patch FILE` |
| `regime status` | 查看指定手最后一次已记录的工况 | `rosclaw regime status --data-root ROOT --hand right` |
| `how selective-metrics` | 按证据域计算风险 | `rosclaw how selective-metrics [--domain HARDWARE]` |

`how decide` 仅记录 REPLAY 决策，即使输入为历史实录，也不会执行建议或接收效果评价。
`how selective-metrics` 默认查询 HARDWARE，可另选 FIXTURE、SIMULATION、SHADOW 或 REPLAY。
`passed` 只描述所选域的统计检查。截断、缺少必要字段、未裁定的 APPLY、相互冲突的结论以及回放均不能通过。
重复投递同一决定或评价保留首条结果。相同 ID 的内容冲突会报错，检索原账本核对来源后再决定如何处理。

### RH56 位置误差回放

当录制里有 `runtime` 来源的 `physical_feedback_event` 时，回放可以使用带明确回合、手别和单位的核验帧。沿用 `PhysicalFeedbackPayload`，约定在 `payload.metadata` 中记录 `phase=verification`、`position_unit=rh56_rs485_raw` 和 `round_id`。每手每回合只认一个核验帧，帧和事件各有唯一 ID。记录时钟与采样时钟必须能对应到同一回合，最早在帧写入后参与复核。旧录制缺少这些信息时保持缺测。

`regime status`、`regime explain`、`regime replay` 与 `how decide` 的 `verification` 字段报告核验帧状态。核验位置与温度各自只用截至本轮连续有效的观测。缺帧、串口超时、关节缺测或帧过期会中断相应窗口，后续新样本从头累计。回合结论最早在回合结束、核验和结果记录均已可用时出现。回放按录制顺序检查时间，发现倒退或跨回合重叠时拒绝拼接。

显式标注采集时钟时，健康检查、逐回合核验和结算各用专用流。使用 Practice 信封的 `stream_id`、`clock_id`（`utc` 或 `host_utc`）、`clock_epoch`、`source_timestamp_ns`。同手参与融合的显式时钟和 epoch 必须相同。流内的 `source_sequence` 如有记录须连续递增，坐标系和标定版本须稳定。发生重置或切换后，按新的独立录制复核。信封的 `frame_id` 标识坐标系，载荷的 `frame_id` 标识单次采样。

核验帧从采集到最后已记录的接收、日志或持久化时间的延迟，计入已知 `sync_error_ns` 后最多 500 毫秒，沿用 Practice 的离线数据质量默认值。温度只关联开始前最近 20 秒内已可用的健康检查，对应 RH56 RPS 默认单回合预算。旧录制可按同回合的载荷秒时间与记录时间回读，未记载的时钟代次和误差界保持未知。这些限值只用于历史分析，不改变控制租约、现场保护或动作授权。

`target` 和 `actual` 使用同一关节的 RS485 原始计数，`position_error` 等于目标减实测。回放核对三者，将每轮的误差绝对值用于窗口 P95。指定关节时只使用该关节，无指定时用手内已核验关节的最大值。时间不符、超时、非原始计数或数值矛盾不产生测量，重复帧及归属冲突会中止回放。

热机复核需要温度、位置误差和近期失败率，以及匹配任务和身体的已验证历史。带 `thermal_history_review` 的建议只提示复核历史，`suggested_patch` 为空。回放结果不代表现场设备状态。

工况适用性记录按每次实际应用的来源引用去重。调用 `ApplicabilityStore.record_outcome` 时，调用方必须先核实执行和评价，再提供跨会话唯一的 `evidence_ref` 与布尔结论。仅有旧引用的记录不推断原结论。会话回填只记录观测。
同一引用收到相反评价后，保留原结论并标记争议，决策返回 `incomplete_applicability_evidence`。可通过 `ApplicabilityStore.query` 核对争议。对已有 ID，`upsert` 只接受完全相同的内容。
`memory_applicability.evidence_refs` 的 JSON 数组保留旧字符串，新判定保存引用、判定与争议标记。请通过适用性接口读取，旧版不能解释新增条目。回滚需使用升级前的备份。

RH56 命令默认读取安装包内的工况和时序配置。显式指定的文件缺失或无法解析时，命令报告错误。
单手工况按录制身份、回合与手势归属筛选，手侧不明时不能用命令行指定的手补写。
`how replay-patch` 用 `validation.allowed` 表示时序模型是否接受补丁，退出码 0 表示满足该模型的条件。
模型保留实测最大回合耗时和展示时刻的观测数量。没有观测时，预计展示偏移使用合约窗口中点。
`allowed_for_real_experiment` 固定为 false。回放不能授予真机实验许可。

升级前先保留备份。更新后的 SQL 账本需要管理员通过 `rosclaw db provision` 补齐来源列，普通查询不会自动改表。
领域导出格式为 v4，仍能读取 v2、v3。未标域的历史行保留在 `unattributed` 计数内，不参与任何域的通过率。
Python 调用方创建 `SelectiveRiskLedger` 时须显式指定 `domain`，并自行核验执行及评价证据。

## Auto commands

| Command | Description | Usage |
|---------|-------------|-------|
| `auto init` | Initialize an auto task | `rosclaw auto init [-h] --task TASK [--robot ROBOT] --skill SKILL [--env ENV] [--type {skill_tuning,failure_repair}]` |
| `auto run` | Run auto evolution | `rosclaw auto run [-h] --task TASK [--rounds ROUNDS] [--episodes EPISODES] [--dry-run] [--policy POLICY]` |
| `auto status` | Show auto status | `rosclaw auto status [-h] [--task TASK]` |
| `auto champion` | Show current champion | `rosclaw auto champion [-h] --task TASK` |
| `auto deadends` | List dead ends | `rosclaw auto deadends [-h] [--task TASK]` |
| `auto report` | Generate evolution report | `rosclaw auto report [-h] --task TASK [--output OUTPUT] [--format {md,json}]` |

## Provider commands

| Command | Description | Usage |
|---------|-------------|-------|
| `provider list` | List registered providers | `rosclaw provider list [-h]` |
| `provider health` | Show provider health/capability contracts | `rosclaw provider health [provider_id] [--json]` |
| `provider route` | Explain capability route selection | `rosclaw provider route --capability CAPABILITY [--json]` |
| `provider benchmark` | Build a no-call benchmark plan | `rosclaw provider benchmark --dry-run [--json]` |
| `provider invoke` | Invoke a provider capability | `rosclaw provider invoke provider_id [input] [--capability CAPABILITY] [--json]` |
| `provider infer` | Evaluate a configured physical perception model | `rosclaw provider infer --type physical_model --manifest provider.yaml --input observation.json` |
| `provider diagnose` | Diagnose interfaces against an active body | `rosclaw provider diagnose [--body BODY] [--workspace WORKSPACE] [--json]` |

Install the `provider` extra for HTTP inference against an endpoint you trust
with the input image. This preview supports the `perception.regions`
capability. The provider manifest specifies `type: physical_model`, an HTTP
runtime, `safety.executable: false`, and `safety.requires_guard: true`.
Its `physical_model` section binds the model ID, version, artifact SHA-256,
framework, device, body/calibration/world revisions, optical frame, and time and
confidence limits. The `rosclaw.model-request.v1` input includes that scope, a
UTC capture timestamp in nanoseconds, the base64 image and requested labels.

The endpoint returns `rosclaw.model-response.v1` with the canonical request
digest, the model identity, status and normalized image boxes. Successful
results contain proposals with a capture timestamp, a host issue timestamp and
a validity horizon. Set `physical_model.output_validity_ms` to cap validity
from the issue timestamp. Capture expiry always sets the latest possible
deadline. If the manifest declares `physical_model.worker_revision`, the
endpoint must return that revision in its reply.

Proposal provenance records the bound model and worker revision, provider
manifest digest, verified Pack binding when present, and canonical reply
digest. A worker can report `ood` to block a proposal. A successful reply
has OOD status `unknown`. Applying any physical action requires submitting
it independently through the normal daemon flow.

For a Pack-bound proposal, pass `--robot-pack` with the exact installed
reference, such as `rosclaw://robot_pack/vendor/model-pack@1.0.0`. ROSClaw
verifies the Pack against its installation lock and active signing key before
contacting the endpoint. The signed `physical_model_policy` pins the SHA-256
of the exact provider manifest bytes, which include the endpoint, model
identity and observation scope.

```yaml
physical_model_policy:
  provider_manifest_sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
  timeout_ms: 1500
  max_age_ms: 4000
  min_confidence: 0.75
```

ROSClaw applies the lower timeout and capture-age limits and the higher
confidence threshold. The CLI timeout can reduce the bound further. A Pack
or provider mismatch stops inference before the image is
sent. Stale captures, incompatible replies and out-of-distribution status
produce a blocked result without a proposal. The result records the verified
Pack reference and digest, the provider manifest digest, the effective
limits, and the canonical request digest when the input can be parsed.
Standalone evaluations report `robot_pack: null`.

## Events commands

| Command | Description | Usage |
|---------|-------------|-------|
| `events tail` | Tail EventBus events | `rosclaw events tail [-h] [--tail TAIL]` |
| `events publish` | Publish an event | `rosclaw events publish [-h] [--payload PAYLOAD] [--source SOURCE] [--trace-id TRACE_ID] topic` |
| `events list` | List published events | `rosclaw events list [-h] [--limit LIMIT]` |

## Firewall commands

| Command | Description | Usage |
|---------|-------------|-------|
| `firewall check` | Alias for the offline profile check | `rosclaw firewall check [-h] --robot ROBOT --action ACTION [--world empty] [--trace-id TRACE_ID] [--json]` |

## Runtime commands

| Command | Description | Usage |
|---------|-------------|-------|
| `runtime backends` | List available runtime backends | `rosclaw runtime backends [-h]` |

## Forge commands

| Command | Description | Usage |
|---------|-------------|-------|
| `forge sdk-to-mcp` | Convert SDK doc to MCP bundle | `rosclaw forge sdk-to-mcp [-h] --name NAME [--sdk-docs SDK_DOCS] --output OUTPUT` |
| `forge validate` | Validate a bundle | `rosclaw forge validate [-h] bundle_path` |
| `forge install` | Install a bundle | `rosclaw forge install [-h] [--staging] bundle_path` |

## Hub commands

| Command | Description | Usage |
|---------|-------------|-------|
| `hub validate` | Validate an asset manifest.yaml | `rosclaw hub validate [-h] [--json] manifest` |
| `hub ref` | Asset reference utilities | `rosclaw hub ref [-h] {parse} ...` |
| `hub ref parse` | Parse a rosclaw:// URI | `rosclaw hub ref parse [-h] [--json] ref` |
| `hub schema` | Manifest schema utilities | `rosclaw hub schema [-h] {export} ...` |
| `hub schema export` | Export the manifest JSON Schema | `rosclaw hub schema export [-h] [--format {json,yaml}] [--output OUTPUT]` |
| `hub login` | Authenticate with a Hub registry | `rosclaw hub login [-h] --registry REGISTRY --token TOKEN [--insecure-local]` |
| `hub whoami` | Show the active Hub registry identity | `rosclaw hub whoami [-h]` |
| `hub logout` | Forget stored Hub credentials | `rosclaw hub logout [-h] [--registry REGISTRY]` |
| `hub sync` | Sync the local catalog index | `rosclaw hub sync [-h] [--registry REGISTRY] [--clear]` |
| `hub search` | Search the local catalog index | `rosclaw hub search [-h] [--type TYPE] [--namespace NAMESPACE] [--official] [--license LICENSE] [--robot ROBOT] [--compatible] [--limit LIMIT] [--json] [query]` |
| `hub verify` | Verify asset integrity (checksums, artifacts, signatures) | `rosclaw hub verify [-h] [--no-signature] [--trust-store TRUST_STORE] [--json] asset_dir` |
| `hub policy` | Check asset against local permission and license policy | `rosclaw hub policy [-h] {check} ...` |
| `hub policy check` | Check permissions and license policy | `rosclaw hub policy check [-h] [--allow-real-robot] [--accept-license] [--json] asset_dir` |
| `hub install` | Install an asset from a local directory or registry reference | `rosclaw hub install [-h] [--dry-run] [--yes] [--accept-license] [--no-mcp-merge] [--skip-health] [--no-verify-signature] [--trust-store TRUST_STORE] [--allow-real-robot] [--allow-safety-config-changes] [--allow-network-inbound] [--json] asset_dir` |
| `hub uninstall` | Uninstall an asset by reference | `rosclaw hub uninstall [-h] [--yes] [--json] ref` |
| `hub update` | Update an installed asset from a local directory | `rosclaw hub update [-h] [--dry-run] [--yes] [--accept-license] [--no-mcp-merge] [--skip-health] [--no-verify-signature] [--trust-store TRUST_STORE] [--allow-real-robot] [--allow-safety-config-changes] [--allow-network-inbound] [--json] ref asset_dir` |
| `hub list` | List installed assets | `rosclaw hub list [-h] [--installed] [--json]` |
| `hub publish` | Prepare and publish a ROSClaw Hub asset | `rosclaw hub publish [-h] [--dry-run] [--private] [--public] [--sign] [--signing-key SIGNING_KEY] [--signing-key-id SIGNING_KEY_ID] [--registry REGISTRY] [--output OUTPUT] [--json] asset_dir` |

## Mcp commands

| Command | Description | Usage |
|---------|-------------|-------|
| `mcp serve` | Start the harness or a read-only telemetry client over stdio. HTTP and SSE expose public metadata only | `rosclaw mcp serve [-h] [--tool-profile {harness,observe,compat}] [--transport {stdio,http,sse}] [--host HOST] [--port PORT] [--robot-id ROBOT_ID] [--project-root PROJECT_ROOT] [--log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}]` |
| `mcp install` | Install/register a Hardware MCP server | `rosclaw mcp install [-h] [--version VERSION] [--dry-run] [--allow-dangerous] [--offline] [--skip-body] [--json] [--from-git URL] [--revision REVISION] [--local-path PATH] [--python PYTHON] [--no-install-deps] [--yes] [alias]` |
| `mcp list` | List installed and available Hardware MCP servers | `rosclaw mcp list [-h] [--installed] [--available] [--type TYPE_FILTER] [--bound] [--unbound] [--offline] [--json] [--project-root PROJECT_ROOT]` |
| `mcp health` | Run health checks for installed Hardware MCP servers | `rosclaw mcp health [-h] [--full] [--json] [--project-root PROJECT_ROOT] [server_name]` |

## Agent commands

| Command | Description | Usage |
|---------|-------------|-------|
| `agent plugins` | Build Codex and Claude Code plugins | `rosclaw agent plugins OUTPUT_DIR [--require-codex-mcp] [--project-root PROJECT_ROOT] [--daemon-socket PATH] [--workspace PATH]` |
| `agent install` | Install cross-agent ROSClaw onboarding files. | `rosclaw agent install [-h] [--project-root PROJECT_ROOT] [--profile PROFILE] [--robot ROBOT] [--transport {stdio,http,sse}] [--host HOST] [--port PORT] [--check] [--dry-run] [--skip-secrets] [{universal,all,claude-code,codex,openclaw}]` |
| `agent init` | Initialize agent onboarding files for Claude Code. | `rosclaw agent init [-h] [--project-root PROJECT_ROOT] [--profile PROFILE] [--robot ROBOT] [--transport {stdio,http,sse}] [--host HOST] [--port PORT] [--check] [--dry-run] [--skip-secrets] {claude-code}` |
| `agent doctor` | Diagnose ROSClaw agent onboarding configuration. | `rosclaw agent doctor [-h] [--project-root PROJECT_ROOT] [--skip-secrets] {universal,all,claude-code,codex,openclaw}` |
| `agent test` | Run onboarding and MCP tests for ROSClaw agent integrations. | `rosclaw agent test [-h] [--project-root PROJECT_ROOT] [--quick] [--verbose] [--mcp-probe] {universal,all,claude-code,codex,openclaw}` |

### Export an artifact with a local JSON schema

Use `rosclaw artifact show "$ARTIFACT_ID" --json` to find the recorded task, revision and role. Review the local schema and its SHA-256 before requesting the export.

```sh
rosclaw artifact export "$ARTIFACT_ID" report.json \
  --schema ./report.schema.json --schema-sha256 "$REVIEWED_SCHEMA_DIGEST" \
  --expect-task "$TASK_ID" --expect-revision "$REVISION" --expect-role report
```

All five options are required together. Scoped export checks the reviewed schema digest, task, revision, role and stored artifact digest. It validates the owned snapshot bytes before creating the destination. Success prints JSON with those identities, the recorded producer, both digests and the exported path. The check applies to that invocation.

The schema is a bounded JSON Schema subset. It supports types, `const`, `enum`, object properties and required keys, array items, additional properties and numeric or length bounds. The schema limit is 64 KiB and the artifact limit is 256 KiB. Local and remote references are rejected. Use `rosclaw artifact export` without the schema options for an ordinary digest-verified copy.

Numeric comparisons use exact decimal values. Each JSON number may have up to 1,024 characters and an explicit exponent from −2,048 to 2,048. An artifact value must use an integer token such as `1` to satisfy the schema type `integer`.

## Config commands

| Command | Description | Usage |
|---------|-------------|-------|
| `config show` | Show current config | `rosclaw config show [-h]` |
| `config path` | Show config file path | `rosclaw config path [-h]` |
| `config validate` | Validate config schema | `rosclaw config validate [-h]` |
| `config edit` | Open config in editor | `rosclaw config edit [-h] [--editor EDITOR]` |

## Profile commands

| Command | Description | Usage |
|---------|-------------|-------|
| `profile list` | List available profiles | `rosclaw profile list [-h]` |
| `profile use` | Activate a profile | `rosclaw profile use [-h] {offline,cloud,hybrid,ros2,sim}` |
| `profile current` | Show active profile | `rosclaw profile current [-h]` |

## Demo commands

| Command | Description | Usage |
|---------|-------------|-------|
| `demo mobile-pid` | Mobile base PID control demo | `rosclaw demo mobile-pid [-h] [--robot-id ROBOT_ID] [--target TARGET] [--kp KP] [--ki KI] [--kd KD] [--backend {mock,ros2}]` |
| `demo tabletop-grasp` | Tabletop grasp demo | `rosclaw demo tabletop-grasp [-h] [--robot-id ROBOT_ID] [--object OBJECT]` |

## Fleet commands

| Command | Description | Usage |
|---------|-------------|-------|
| `fleet status` | Show fleet status | `rosclaw fleet status [-h] [--workspace WORKSPACE] [--json]` |
| `fleet stop` | Check observed stops across registered bodies | `rosclaw fleet stop [-h] [--workspace WORKSPACE] [--socket SOCKET]... [--reason REASON] [--json]` |

## Ros commands

| Command | Description | Usage |
|---------|-------------|-------|
| `ros ping` | Ping rosbridge endpoint | `rosclaw ros ping [-h] [--endpoint ENDPOINT] [--robot-id ROBOT_ID] [--json]` |
| `ros discover` | Discover ROS graph | `rosclaw ros discover [-h] [--endpoint ENDPOINT] [--robot-id ROBOT_ID] [--json] [--out OUT]` |
| `ros compile` | Compile CapabilityManifest from ROS graph | `rosclaw ros compile [-h] [--endpoint ENDPOINT] [--robot-id ROBOT_ID] [--json] [--output OUTPUT] [--graph GRAPH]` |
| `ros list-capabilities` | List compiled capabilities | `rosclaw ros list-capabilities [-h] [--endpoint ENDPOINT] [--robot-id ROBOT_ID] [--json] [--manifest MANIFEST]` |
| `ros inspect-capability` | Inspect a capability | `rosclaw ros inspect-capability [-h] [--endpoint ENDPOINT] [--robot-id ROBOT_ID] [--json] [--manifest MANIFEST] capability_id` |
| `ros validate-capability` | Validate args against safety contract | `rosclaw ros validate-capability [-h] [--endpoint ENDPOINT] [--robot-id ROBOT_ID] [--json] [--manifest MANIFEST] [--args ARGS] capability_id` |
| `ros execute-capability` | Explicit dry run; physical execution fails closed | `rosclaw ros execute-capability [-h] [--endpoint ENDPOINT] [--robot-id ROBOT_ID] [--json] [--manifest MANIFEST] [--args ARGS] [--dry-run] capability_id` |
| `ros emergency-stop` | Request emergency stop through rosclawd | `rosclaw ros emergency-stop [-h] [--endpoint ENDPOINT] [--robot-id ROBOT_ID] [--json]` |
