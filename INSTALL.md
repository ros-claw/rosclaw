# ROSClaw Installation Guide

For the fastest path, see [QUICKSTART.md](QUICKSTART.md).

## Install the 1.5 preview

Use Bash, Git and Python 3.11–3.13 with `venv`. Start from a clean checkout.
The branch moves as development continues. For a reproducible installation,
run `git checkout --detach COMMIT` with the reviewed full SHA before installing.

```bash
git clone --branch refactor/1.5-convergence https://github.com/ros-claw/rosclaw.git
cd rosclaw
bash install.sh
. .venv/bin/activate
rosclaw version --diagnostic --json
rosclaw firstboot --yes --profile offline --no-telemetry
rosclaw doctor --level package
```

`bash scripts/install.sh` is the same installer. It writes to `.venv` in
the checkout. Set `ROSCLAW_PYTHON` to select the interpreter when creating
the environment. Existing virtual environments are preserved. Use a separate
checkout if you want an independent trial. Package installation requires
a package index or a prepared local wheelhouse with the build backend.
The offline first boot profile leaves hardware disabled. Inspect
`rosclaw status --json` once a daemon is configured.

To prepare just the directory structure and offline defaults, run
`rosclaw init`. This uses `ROSCLAW_HOME` or `~/.rosclaw`. For a separate
workspace, run `rosclaw init /path/to/workspace` and set `ROSCLAW_HOME` to that
directory for subsequent commands. Use `rosclaw config path` and
`rosclaw config validate` to inspect the generated file (by default
`~/.rosclaw/config/rosclaw.yaml`). `rosclaw init --force` backs up that file
and fills missing settings. It preserves the workspace identity and existing
choices. ROSClaw ignores the legacy rosclaw.yaml at the project root.
Select a verification backend explicitly for simulation tasks.

For `rosclaw provider infer --type physical_model` over HTTP, install
`python -m pip install '.[provider]'` in the same environment from the reviewed
checkout. If you installed a wheel, use its `[provider]` extra at the same
version. `MODEL_PROVIDER_UNAVAILABLE` means the client could not import
`aiohttp` and sent no request. The model runs in a separate worker and returns
proposals that still require the runtime guard.

Preview the first boot choices with `rosclaw firstboot --dry-run --json`.
Product telemetry is off by default on all profiles. Check the current
workspace with `rosclaw feedback telemetry status`. See
[product telemetry](docs/FIRSTBOOT.md#product-telemetry) for the event fields
and consent controls.

Run `rosclaw doctor` or `rosclaw doctor --json` from any directory to check
the installed Core, its robot profiles and any configured workspace. Local
RealSense checks are advisory. Use `rosclaw doctor --full --json` for the
extended workspace, CLI and optional runtime checks. Check the package
alone with `rosclaw doctor --level package`. None of these checks grants
permission to move a robot.

When upgrading an earlier preview, keep the original workspace intact.
The Body snapshot now includes the model, calibration and device binding
digests. Test a complete private copy with the reviewed Pack and locked
adapter in a separate workspace. Preserve the full fault and repair journal.

Back up the MCP directory in the active ROSCLAW_HOME. The default paths
are `~/.rosclaw/mcp/installed.yaml`, `~/.rosclaw/mcp/lock.yaml` and
`~/.rosclaw/mcp/permissions.yaml`. Each file must be a regular file with one
link. If a command returns `MCP_METADATA_INVALID`, preserve the affected
workspace and check the reported file against that backup. Repair the copy
and rerun `rosclaw mcp list --installed --offline --json` before checking the
adapter and its permissions. Deleting a damaged file can lose an explicit
denial or a version pin.

`MCP_INSTALL_BUSY` means another installer holds the workspace. Retry the
read when it finishes. If you see `MCP_INSTALL_INCOMPLETE`, preserve the
workspace, including the marker, staging directory and source backups.
Restore the last complete reviewed copy in a separate workspace and verify
the adapter revision, project configuration and Body before use. Clearing
the marker alone cannot restore the previous files.

For an operator-approved adapter install, ROSClaw prepares declared Python
dependencies in a fresh environment under the adapter directory. A failed
dependency install discards that environment. Source installs from an older
Alpha need reinstallation to bind the selected interpreter. Keep the same
absolute path when restoring a virtual environment. See the
[adapter setup guide](docs/HARDWARE_MCP_ONBOARDING.md) for offline setup.

Record a fault on the affected instance with
`rosclaw body fault add --body "$BODY_ID" --component "$COMPONENT" --severity high --summary "$SYMPTOM"`.
Keep the returned fault ID. After a verified repair, record the outcome with
`rosclaw body fault resolve "$FAULT_ID" --body "$BODY_ID" --summary "$OUTCOME"`.
High and critical faults restrict motion in the compiled Body. An ordinary
maintenance note cannot close a fault. A fault declared in the instance's
local Body definition requires a reviewed change to that file. Keep the full
`maintenance.log` with its Body. If the history check fails, restore the reviewed log from backup
and run `rosclaw body render --body "$BODY_ID"`. Recording a fault does
not request an emergency stop or confirm that the robot stopped.

The daemon checks the loaded Pack, adapter, instance and current Body when
listing capabilities, approving work and handing an action to the executor.
For a supervised navigation worker it checks again before allowing goal
publication. `ROBOT_PACK_BINDING_CHANGED` blocks new work. Keep the running
daemon available to cancel or stop existing work. Verify the physical outcome,
disarm and review changes before restarting. A publication attempt in the
ledger alone does not establish that the controller received a goal.

After shutdown, [review the Body and rebind the same instance](docs/ROBOT_PACKS.md#after-maintenance)
with `rosclaw robot rebind "$BODY_ID" --body-snapshot "$REVIEWED_HASH"`.
This operator command preserves calibration and repair history. Obtain new
previews and approvals after restarting.

For the optional simulation, run these commands in the same checkout.

```bash
bash install.sh --sim
rosclaw demo run ur5e-reach
rosclaw explain latest
```

See [Release and rollback](#release-and-rollback) for authenticated bundles.

### Optional e-URDF bundles

The built-in Body profiles ship with Core. Importing a manifest bundle
also requires the [Zoo package](https://github.com/ros-claw/e-urdf-zoo/tree/779b1adaf4a8d3da3e3d286b4bdffa0179ab9ad1),
which installs MuJoCo. Use a separate environment for this workflow. With
the preview installed, try a local sample from the ROSClaw checkout.

```bash
python -m pip install 'e-urdf-zoo @ git+https://github.com/ros-claw/e-urdf-zoo.git@779b1adaf4a8d3da3e3d286b4bdffa0179ab9ad1' 'mujoco>=3.13,<3.14'
export ROSCLAW_HOME="$(mktemp -d)"
asset=grippers/panda/default
rosclaw eurdf validate "$asset" --zoo-path e-urdf-zoo/robots --json
rosclaw eurdf pull "$asset" --zoo-path e-urdf-zoo/robots --version 1.0.0
rosclaw body init --robot "$asset" --name panda-test
```

Review validation warnings. The small samples omit publisher checksums.
When a checksum inventory is declared it must exist and match the payload.
A self-reference is excluded with a warning. The local digest covers the
entire bundle, including the inventory. It records what was imported and
grants no hardware permissions. The cache keeps one immutable copy per ID.
Preserve conflicting or pre-digest caches and test a reviewed replacement
in a fresh workspace before switching.

## Install the pinned Alpha

The website installer selects its own snapshot. Inspect the script and its
pinned revision before choosing that channel. Check the installed version
and commit separately from the 1.5 branch.

```bash
curl -fsSL https://rosclaw.io/get -o rosclaw-install.sh
bash rosclaw-install.sh
export PATH="$HOME/.local/bin:$PATH"
rosclaw --version
```

### Install the GitHub release wheel

Download the wheel and `SHA256SUMS` from the [v1.3.0 Internal Alpha release](https://github.com/ros-claw/rosclaw/releases/tag/v1.3.0).
Run these commands from the download directory in a fresh Python 3.11–3.13
virtual environment.

```bash
sha256sum --ignore-missing -c SHA256SUMS
python -m pip install ./rosclaw-1.3.0-py3-none-any.whl
rosclaw --version
```

On macOS, use `shasum -a 256 rosclaw-1.3.0-py3-none-any.whl` and compare the
digest with the wheel entry in `SHA256SUMS`. Run first boot and the demo above
to verify the installed runtime.

### Install a specific source revision

Follow the [1.5 preview steps](#install-the-15-preview) with a detached
commit. `bash install.sh --sim` adds the matching MuJoCo verification plugin.

For rendering and system identification, use `./packages/rosclaw-sandbox-mujoco[render]`.
From local wheels, pass the Core and plugin wheels to `pip install` together.
The headless workflow needs no window or video encoder. MuJoCo 3.13 still
declares Python GL and GLFW bindings. Core can run diagnostics and fixtures
with the optional plugin absent. MuJoCo validation reports `PLUGIN_MISSING`
until the plugin is installed.

Use `rosclaw status --json` for daemon prerequisites. Exit 1 means
`UNAVAILABLE` or `BLOCKED`. Exit 0 reports a running daemon whose reported
prerequisites are met. It grants no action authority. Scripts checking Python
imports should migrate to `rosclaw status modules --json` for the previous
module health fields and exit codes. Use `rosclaw status capabilities --json`
for the versioned product claims.

Install `.[dashboard-lite]` for the built-in web dashboard or `.[dashboard]`
for the separate dashboard package. Core uses Chinese bigrams for legacy
memory searches. Install `jieba` for word segmentation, also included with
`.[knowledge]`. Local stdio `--tool-profile compat` can read an existing
`$ROSCLAW_HOME/data/memory/knowledge.sqlite` archive. An empty workspace
returns `ARCHIVE_ABSENT`. The default harness reads scoped physical history.

Install `.[provider]` if you configure a ROSClaw HTTP model provider.
Run `rosclaw agent plugins dist/host-plugins` from your project with Core 1.5
installed to build the Codex and Claude Code plugins. See the
[host installation guide](plugins/rosclaw-harness/README.md) for activation.
For project-scoped configuration without a plugin, run
`rosclaw agent install --project-root . --skip-secrets`.

Install `.[recording]` to write MCAP recordings, or `.[practice-export]` for
MCAP and Parquet exports. A core install can still export JSONL and LeRobot
datasets, and reports unavailable optional formats in the export result.

For a synthetic practice session, use `rosclaw practice start --robot demo --sources runtime,dds --mock --duration 2s`.
One foreground recorder owns each workspace. From a second terminal with
the same `ROSCLAW_HOME`, run `rosclaw practice stop --practice-id ID` using
the ID printed on startup. This requests recording finalization only.
Check the recording process for the final result. For a robot emergency,
use the independent physical stop and follow the device procedure.

Practice recordings stay local by default, even with `ROSCLAW_SEEKDB_URL`
set. To ingest session facts at close, add `--seekdb` to `practice start`
and configure a SeekDB SQL server in the workspace or environment.
SDK callers opt in with `SeekDBConfig(url=dsn)`. The CLI does not start an
HTTP bridge. Local recording success and SQL commit are reported separately.
If commit or catalog reconciliation is unconfirmed, the command exits
nonzero. Check the destination and retry `rosclaw practice ingest-seekdb ID`
with the same data root and database. This reconciles recorded facts without
starting a new session or repeating an action.
In JSON, `committed: null` indicates an unconfirmed transaction. After a
lost commit acknowledgement the retry checks existing rows before accepting
them. A conflicting row fails reconciliation. Practice fact commands use
the SQL database. Configure retrieval indexes separately. The old
`seekdb+native://` and `--seekdb-path` options cannot provide atomic writes
for these commands.

The CLI has no attached DDS collector. For sensor recording in a Python
process, provide `PracticeConfig(..., sources=SourceConfig(dds=True, agent=False),
sense_runtime=runtime)` with a running DDS SenseRuntime for the same robot,
a configured freshness limit and a collector that produces real observations.
Alternatively register a DDS adapter before initializing the coordinator.
The built-in DDS stub supplies no measurements. Only fresh cached samples
are recorded, with separate sample and receive times. Recording confers
no motion authorization. Check the session outcome and failure labels.

First boot configures the local workspace. Your coding agent handles model
login. For legacy data, use the 1.5 CLI in a separate virtual environment
with `ROSCLAW_HOME` pointing to the old workspace. Run
`rosclaw migrate export-native-sessions --output ./legacy.zip` and add
`--include-missions` to archive the old mission database. Keep the original
workspace and its archive for rollback or offline inspection.

Existing task artifacts remain accessible with `rosclaw artifact list` and
`rosclaw artifact export ID PATH`. These commands read the historical
mission ledger without running the Native Agent.

### Migrating skills and host setup

Use the machine's package manager and the operator's deployment process for
ROS installation. ROSClaw 1.5 retires `host authorize`, `host execute`,
downloaded host planners and their MCP job tools. Existing host jobs are
read-only via `rosclaw skill job JOB_ID --json`. An archived authorization
cannot resume a job or authorize a physical action. Keep a private copy of
the old workspace including `skills/jobs` before upgrading.

`rosclaw skill run` remains an alias for `rosclaw skill invoke` for built-in
skills. The compatibility catalog supports discovery without auto-installing
packages. Use the daemon's capability inventory and `request_guarded_action`
for REAL work. Install sandbox plugins in the same environment as Core using
their own distribution names. ROSClaw no longer combines package directories
from other Python installations.

To recover committed execution receipts, point `rosclaw db receipt-facts`
at a stopped daemon's ledger or a consistent private copy of its database,
anchor and original key. The import leaves those files read-only. Use a
separate operator-owned outbox and an explicit organization scope.

```bash
rosclaw db receipt-facts --ledger ./backup/ledger.sqlite3 \
  --ledger-key ./backup/ledger.key --scope site-a \
  --outbox ./private-receipts/outbox.sqlite --stage-only
rosclaw db receipt-facts --outbox ./private-receipts/outbox.sqlite
```

Give receipt and recording imports separate outbox files, including one-time
imports. Each queue remembers its fact type and the destination host, port
and database as a digest. Writer credentials may rotate. Preserve the
`.destination` file with the queue. For a legacy one-time import that has
lost this file, verify its original target before upgrading. A queue that
has never been bound can be assigned a destination on first delivery.

The second command uses the SeekDB SQL DSN in `ROSCLAW_SEEKDB_URL`. It reports
pending retries and dead letters. After a successful staging run, use the
reported `last_sequence` with the same source and scope to resume scanning.

### Follow committed daemon receipts

Enable the daemon export with `--receipt-feed-dir` and `--receipt-feed-scope`.
Use a dedicated daemon-owned directory with mode 0750. Give the follower
read access via the group and configure the expected numeric daemon UID
in `DAEMON_UID`. Keep the delivery directory private to the follower (0700).
With `ROSCLAW_SEEKDB_URL` set for the scoped writer, run

```bash
rosclaw db receipt-facts --feed ./receipt-feed --feed-owner-uid "$DAEMON_UID" \
  --scope site-a --outbox ./receipt-queue/outbox.sqlite --follow
```

For [PowerContext delivery](plugins/powercontext-physical/README.md#follow-the-daemon-receipt-feed),
start from a fresh private queue pair and retain the feed for replay.
Use a separate queue for offline ledger imports. Once paired, only the
same live feed can stage additional pages into the receipt queue.

The feed contains projections of terminal receipts. Its sequence numbers
also cover other ledger events. Verify row counts and content separately
from the [delivery watermark](#follow-sealed-recordings).

### Try Core in Docker Compose

From a clean 1.5 checkout on a Linux Docker host, run the following with
Docker Compose v2. The build downloads dependencies. The running container
has no network, device mounts, or published ports.

```bash
docker compose up --build -d --wait
docker compose exec -T rosclaw rosclaw daemon status --json
docker compose exec -T rosclaw rosclaw simforge suite validate
```

Expect `running: true`, `supervision_state: DISARMED`, a verified ledger
and zero hardware actions on a new volume. Suite validation checks the five
built-in task definitions without installing a simulator. A healthy container
means the daemon answered its socket. It grants no permission to move.

For an external agent's stdio MCP configuration use `docker` as the command,
the absolute checkout directory as its working directory and these arguments.

```json
["compose", "exec", "-T", "rosclaw", "rosclaw", "mcp", "serve"]
```

Ask for `get_runtime_status`. The daemon instance ID should match the CLI.
The client and daemon share a user here, so keep this profile device-free.
For hardware follow the [operator and daemon setup](README.md#rosclawd-boundary).
For domain history use [a provisioned SeekDB](#back-up-and-recover-physical-facts)
from a separate network-enabled deployment.

Run `docker compose down` to stop this preview. Compose preserves the
project's `rosclaw-home` volume, including the local action ledger and its
private key. Keep the same project name to reuse it. Older Compose volumes
are left untouched. The old Alpine placeholder held no running SeekDB service.

### Isolate site history in SeekDB

Configure SQL credentials in each service's private environment. Use a URL
like `seekdb://sender@db.internal:2881/history`. The aliases `mysql://` and
`mysql+pymysql://` are supported. The port defaults to 2881. Include the
database explicitly, even for `rosclaw`. Percent-encode reserved characters
in credentials, including the `@` in a tenant-qualified user. Query strings
and fragments are rejected. Rotating the password leaves the queue bound to
the same host, port and database.

Use a separate database per site or restrict the two physical fact tables
using [SeekDB views](https://docs.seekdb.ai/seekdb/create-view/). The
`ROSCLAW_MEMORY_SCOPE` filter alone cannot restrict direct SQL queries.
An account with SELECT on the base tables can read every site in them.

1. Run `rosclaw db provision` once as the migration user for the base
   database. In this example it is named `history`. Keep migration credentials
   outside the MCP host, recorder and runtime.
2. Have the DBA prepare separate accounts for the view owner, delivery
   worker and history reader. Start with accounts that have no inherited
   access to base tables or other sites. For a site named `Lab`, the view
   owner needs these [grants](https://docs.seekdb.ai/seekdb/grant/).

   ```sql
   GRANT SELECT, INSERT ON history.daemon_receipt_facts TO view_owner;
   GRANT SELECT, INSERT ON history.practice_recording_facts TO view_owner;
   GRANT CREATE, CREATE VIEW ON labhistory.* TO view_owner;
   ```

3. Set `ROSCLAW_SEEKDB_URL` privately for the view owner with `history`
   as the explicit database. Run the following in a trusted operator shell.

   ```bash
   rosclaw db fact-views --scope Lab --database labhistory
   ```

   This creates a new database containing two views over the original
   tables. The views use byte-exact scope comparisons and reject inserts for
   other scopes. The command assigns no privileges and refuses to replace
   an existing database. If any step fails, have the DBA inspect partial DDL
   before granting any access. Use a fresh name for a replacement.
4. After verifying the returned scope and both views, the DBA can grant
   access on just those views. Use a separate writer per feed if desired.

   ```sql
   GRANT SELECT ON labhistory.daemon_receipt_facts TO labreader;
   GRANT SELECT ON labhistory.practice_recording_facts TO labreader;
   GRANT SELECT, INSERT ON labhistory.daemon_receipt_facts TO labsender;
   GRANT SELECT, INSERT ON labhistory.practice_recording_facts TO labsender;
   ```

5. Point the delivery worker's `ROSCLAW_SEEKDB_URL` at `labhistory` as
   `labsender`. Use a fresh private queue when changing the SQL destination.
   Retain the original queue until it has drained successfully. Point
   `ROSCLAW_MEMORY_SEEKDB_URL` at `labhistory` as `labreader` and set
   `ROSCLAW_MEMORY_SCOPE=Lab`. Run `rosclaw db status --facts` in the
   reader environment. It uses only those two settings and checks one
   sample per view for identity and content integrity. An `empty` sample
   means the reader could query the view but found no matching rows.
   Confirm the scope against a known record before relying on it.
   Check `SHOW GRANTS` under each account and
   verify both can read the intended rows, neither can select base tables,
   and the reader cannot write. Repeat after schema or grant changes.

The views cover execution receipts and sealed recording metadata. Control
access to raw recordings, PowerContext and other datasets separately. Use
the base database for complete backups and schema maintenance.

For a full database check run `rosclaw db doctor --json` as an operator
with read access to the base tables. The check counts every active memory
without a linked evidence row and every projected execution receipt missing
its link to the original action. A failed probe returns a nonzero exit code.
Keep the migration account separate for provisioning and schema changes.

Both `rosclaw db status` and `rosclaw db doctor` check the recorded SQL
versions and checksums against the installed migration scripts. A reachable
server can still report `MigrationIntegrityError`. A missing checksum, a
version gap, an unknown version or changed SQL blocks further migrations.
Recover the matching package and a verified database backup in isolation
before attempting the upgrade again. Never populate missing checksums from
an unverified local copy. For an intact history with pending versions,
inspect the changes and take a backup before using `rosclaw db doctor --fix`
as the migration user. DDL may have committed if an upgrade was interrupted.

### Find a past action

With a read-only SeekDB account and operator-configured `ROSCLAW_MEMORY_SCOPE`
and `ROSCLAW_MEMORY_SEEKDB_URL`, ask the agent for a historical outcome.
For example, to find the latest instance of a lost action lease for a specific
body on a given day, the agent can call `query_memory` with this input.

```json
{
  "query": {
    "body_id": "example-body",
    "allowed_domains": ["SHADOW"],
    "episode_search": {
      "fault_code": "ACTION_LEASE_EXPIRED",
      "not_before": "2026-12-01T00:00:00+08:00",
      "before": "2026-12-02T00:00:00+08:00"
    },
    "top_k": 1
  }
}
```

SeekDB applies these exact filters before the candidate limit. Time windows
include the lower bound and exclude the upper bound. Use a date and time
through seconds, an optional fraction of up to nine digits, and `Z` or a
numeric offset such as `+05:45`. Receipt and recording queries compare UTC
instants. They preserve the original timestamp and digest. Supply `capability_id`
or `final_state` only when known. For a specific hit, pass both values in
`get_execution_receipt` unchanged to the tool of that name for an owner check
and digest comparison. Historical records never authorize a new dispatch.

An offline import and a later index rebuild can preserve two different
projections of the same action. Keep both sources. An action ID alone is
ambiguous in this case. To read one indexed projection, pass the selected
hit's `evidence.digest_sha256` as `expected_fact_sha256` alongside `action_id`
in `query_memory`. The CLI accepts `--expected-fact-sha256` with either
`memory physical --action-id` or `memory action-receipt`. An older projection
may differ from the current daemon export. If owner verification fails, report
the discrepancy. Never drop the digest to force a match.

The daemon exports a reviewed primary fault code on new terminal events.
Private error text and unrecognized codes stay local. Existing ledger events
retain their original projections and digests. A missing code or no matching
record leaves the cause unknown. Upgrade feed readers before writers. Older
readers may reject pages containing the new optional field.

Check `omissions` before treating an empty result as missing history.
Each process allows four concurrent history reads, two live body reads
and two optional PowerContext checks. A timed-out read holds its slot
until the underlying driver returns. Other pools remain available.
`READ_CAPACITY_EXHAUSTED` means the selected pool is busy. Retry the read
with backoff. Never resubmit the action to refresh a receipt.
Episode search returns repeated identical facts once. If one evidence ID
has conflicting digests, the episode expert withholds the results and
reports `FACT_IDENTITY_CONFLICT`. Reconcile the source records before use.

### Verify a PowerContext deployment after a restart

Use the [viewer configuration](plugins/powercontext-physical/README.md#verify-an-artifact-as-a-viewer)
and a known active receipt that has already been indexed. Run this read-only
check with the installed `rosclaw[powercontext]` wheel. Supply the digest
from the original SeekDB fact. The plugin checks that fact again during
search. An empty search can indicate a missing, ambiguous or changed fact,
or an unavailable reader. Check the configured Core interpreter and its
read access to the correct SeekDB scope before reindexing.

```bash
rosclaw memory powercontext-ready --body "$BODY" --domain SHADOW \
  --action-id "$ACTION" --digest "$FACT_SHA256"
```

On PowerContext 1.6.2, the bundled plugins check the portable receipt
contract against the isolated Core reader before activation. If a replacement
fails to load, verify the installed reader and both plugin digests. Even
after activation a worker can restart or lose access to its database.
Each read checks the plugin contract again before opening SeekDB.
Roll back both plugins and the Core reader together, then repeat the
viewer probe before using history.
The usual history command can return
partial SQL evidence with exit code zero. Its exact link check reads the
artifact, captured Source and governance directly. A verified link alone cannot
confirm that the search worker is ready. The deployment probe also searches
as the same viewer and requires a single matching revision, Source and
receipt. After the worker returns it checks the original fact, Source and
active revision again. A different binding yields `LINK_CHANGED`. Only
`READY` exits zero.

If a coding host consumes prepared history, use this stronger startup check
after the database is ready and the plugins are loaded. Wait for exit code
zero before routing prompts that depend on historical context.

```bash
rosclaw memory powercontext-ready --body "$BODY" --domain SHADOW \
  --action-id "$ACTION" --digest "$FACT_SHA256" \
  --prepared-context --timeout-ms 30000
```

The extra `prepare` stage requests one physical family with the same viewer
and exact body, domain and action. PowerContext 1.6.2 must supply a selection
receipt for the same scope, artifact and revision. ROSClaw checks the complete
rendered text against the SQL fact, including the historical-use notice,
query and content hashes, byte counts and truncation. Empty context, a second
item, or an unrecognized rendering fails with `CONTEXT_MISMATCH`. The probe
does not resolve a host scope, use model credentials or start a model. Test
the host's own scope binding and prompt hook separately. Keep the probe out
of motion supervision and emergency stop paths.

The total budget is 30 seconds by default, including backoff. Set
`--timeout-ms` from 1 to 300000. Each read or request uses the remaining
budget up to its own deadline. `PROBE_TIMEOUT` means time ran out or the
remaining budget could not accommodate another one-second backoff.
This budget covers the readiness decision, excluding CLI startup and
process shutdown. A fresh invocation may select a new revision. Within
one invocation the first SQL fact, verified link, and configured viewer
stay fixed across retries.

Every attempt checks the SQL digest and direct link again. The probe records
temporary viewer failures, `PLUGIN_TIMEOUT` and `PLUGIN_UNAVAILABLE` on
separate lines before retrying, up to 12 attempts by default. Each search
or prepare request has a six-second client deadline, separate from the normal 500 ms viewer
budget. Use `--attempts 1` for a cold measurement and retain that result
separately from any later success. Each line includes elapsed time in
milliseconds for the attempt and each stage reached. `stages_ms.read` covers
the initial fact and viewer checks, `search` includes worker startup, and
`recheck` repeats the original checks after the search. The attempt timer
excludes CLI startup and retry sleeps. A missing or retired artifact,
access denial or evidence mismatch stops the check. It cannot write,
reactivate an artifact, or approve execution.

The probe uses the bundled plugin's `verify` mode for both search and
Prepared Context. `RECEIPT_STORE_UNAVAILABLE` stops the probe even if a
direct link was visible. Check the reader path, the matching plugin exports,
and the reader's access to SeekDB. Repeat the same viewer probe after repair.
`SEARCH_MISMATCH` means search did not confirm the exact revision and lineage.
Neither status establishes that the original receipt is missing.

### Review a runtime queue

Memory indexing and the optional Practice HTTP adapter can share the runtime
outbox within a workspace. Each target has its own destination binding.
Changing a database, port, Unix socket, adapter path or workspace requires a
separate queue. Rotating the SQL password or account on the same database
preserves the binding. The database server still enforces access.

Run `rosclaw db runtime-outbox` in the original workspace. This reads the
configured queue and computes a report locally. It opens no server connection.
Use `rosclaw db doctor --json` to check the configured services separately.

| Routing result | Recovery |
| --- | --- |
| `empty` or `matched` | No binding changes are needed. Inspect retry counts and dead letters separately. |
| `unbound` | An older queue has no saved destination. Review it before enabling a consumer. |
| `mismatch` | Restore the original workspace and destination settings. For a new destination, set a new `storage.outbox.path`. |
| `dedicated` | This file belongs to a fact follower. Keep the runtime queue separate. |
| `blocked` | Verify the queue backup, identities and outstanding leases. Preserve the pending and quarantined records. |

For an unbound queue, stop the previous writers, back up the queue and its
journal files and check the original settings against the deployment record.
A review digest proves only that the inventory and proposed destinations
remain unchanged. It cannot identify the original destination. If you can
verify that the proposed destinations are correct, use the `review_sha256`
from the report in the same workspace.

```bash
rosclaw db runtime-outbox --bind-existing "$review_sha256"
rosclaw db runtime-outbox
```

The binding transaction preserves the records, counters and dead letters.
An active or malformed lease, changed inventory, inconsistent identity or
invalid payload prevents adoption. Never clear a lease by hand. After a
worker crash wait for its lease to expire, check whether the original
destination already received the write and verify it supports idempotent
replay before binding. The next consumer retries with the existing key.
If the destination is unknown, keep the old queue offline, configure
a new queue and rebuild the index from the verified SQL source. The new
queue cannot recover outstanding HTTP events from the old one.

### Inspect a fact queue

Use the private queue path from the receipt, recording or PowerContext
delivery command. Inspection works offline and shows counters and up to
100 recent dead letters without receipt bodies or raw error logs.
`failed` counts outstanding records with previous failures.
`oldest_unacknowledged_sec` includes backoff and in-flight time.
Check `dead_letters` separately. The feed cursor reports staging progress.
Use one queue per fact type and destination. Offline staging can precede
the first online binding. After a restart, resume with the original database,
queue and cursor. The follower checks the destination again before claiming
or settling work, including on connections opened before the binding.
An active delivery lease blocks first-time binding. Let the original consumer
finish or reconcile the remote fact before retrying. Keep the queue and
its companion files together. If the cursor or identity is inconsistent,
restore a verified copy or replay the retained feed into a fresh private queue.
Confirm the final result through SeekDB and, when configured, the
[PowerContext artifact search](plugins/powercontext-physical/README.md).
Use separate environments for Core and PowerContext 1.6.2 Server. Run
`rosclaw memory powercontext-plugins --export DIR` in the Core environment
and [configure the server's isolated receipt reader](plugins/powercontext-physical/README.md#deploy-the-plugins).
Installing Core alone does not start a database or load a model.

```bash
rosclaw db fact-outbox --outbox "$QUEUE"
```

After reviewing the service logs and correcting the cause, select one
quarantined row by its returned `id`. Keep the original destination binding.

```bash
rosclaw db fact-outbox --outbox "$QUEUE" --requeue "$RECORD_ID"
```

This puts one checksum-verified record back into the local pending queue.
An active follower may pick it up immediately. Otherwise rerun the original
delivery command. The worker checks the destination binding and reconciles
the original identity. Damaged rows require recovery from trusted evidence.
Replaying the feed into the same queue leaves quarantined keys in place.

### Upgrade a SeekDB memory store

Stop writers and take a recovery copy with the installed version. Use
the migration account to run `rosclaw db status --json`, then
`rosclaw db provision` and `rosclaw db doctor --json`. For an already
provisioned database, `rosclaw db doctor --fix` can apply pending scripts.
Migration 042 introduces `forgotten_experience_sources`. If 042 is already
recorded but the table is missing, recover from a trusted backup. Creating
an empty table could make old recommendations searchable again.

History readers and legacy importers need SELECT on the new table.
The role performing `memory forget` needs SELECT, INSERT and UPDATE on it.
The offline importer also needs SELECT and UPDATE on
`physical_restore_guard` to serialize imports and restores. These grants
do not apply to callers that only read the two physical fact views.

Version 5 domain backups carry knowledge usage proof digests. An older record
without a matching proof remains historical even when it says `useful`.
Version 3 domain backups include the source digests. Version 2 backups
remain readable but cannot reconstruct links deleted before the upgrade.
Restoring a backup predating a deletion also predates its exclusion.
Reconcile those deletions before enabling search or importing old archives.
Keep all writers on the same schema version. For rollback, restore the
matching pre-upgrade backup offline and reconcile intervening changes.

### Migrate a frozen ROSClaw 1.3 database

Keep the original workspace and its journals offline. Make a recovery copy.
Use the installed 1.5 CLI with a private parent directory on a local disk.
Each export needs a new bundle path. Choose **one** source.

For SQLite, stop writers and preserve the original database **with** its
journals. Work on a separate copy with the matching SQLite tooling. Recover
pending transactions there, complete a checkpoint and close all connections
before taking the standalone copy. Never remove a WAL or copy only the main
file from a live database. A database supplied without its WAL may have
already lost committed rows, which the importer cannot detect.

Use a regular file without hard links or symbolic links. Keep the directory
offline throughout the operation. The domain exporter, legacy memory import,
compatibility archive reader and 1.3 Practice converter reject sibling
`-wal`, `-shm` or `-journal` files, including empty or dangling links.
Resolve these on a separate recovery copy. These readers never checkpoint
the original. Online recording and recovery journals are separate.

```bash
mkdir -m 700 ./upgrade
rosclaw db legacy-export --source-sqlite /offline/knowledge.sqlite --bundle ./upgrade/domain
```

For a ROSClaw 1.3 SQL copy, start a compatible SeekDB engine in isolation.
Set `ROSCLAW_LEGACY_SEEKDB_URL` through your secret manager to a read-only
account on the copy. It needs access to all 37 domain tables and the migration
ledger. The exporter verifies migrations 001, 037 and 039, including checksums,
and requires the original 16 columns in `regime_history`. It rejects mixed
schemas. Never run provisioning on the source.

```bash
rosclaw db legacy-export --source-seekdb-1-3 --bundle ./upgrade/domain
```

Record the returned `manifest_sha256`, per-table `rows` and `excluded` in a
separate trusted log. Supply the saved digest as `$digest` below. Verification
runs offline. Check all source counts and keep separate copies of the actual
recordings and artifacts. The export preserves their references only.
Old approvals, chat sessions, daemon keys and queued actions stay outside
the restored domain. Absent policy IDs, scope and usage proofs remain unknown.

```bash
rosclaw db legacy-verify --bundle ./upgrade/domain --manifest-sha256 "$digest"
```

Set `ROSCLAW_SEEKDB_URL` to a fresh target database. Provision it with
`rosclaw db provision` as its schema owner. Disconnect other writers. Switch
the target URL to a restore identity with SELECT on the domain tables, the two
fact tables and `schema_migrations`, INSERT on the domain tables and SELECT
and UPDATE on `physical_restore_guard`.

```bash
rosclaw db legacy-restore --bundle ./upgrade/domain --manifest-sha256 "$digest"
```

Restore compares each table and checksum inside the transaction. If the
commit reply is lost, retry the identical bundle and digest. An exact match
succeeds without new rows. A different destination is rejected. Reconcile
deletions and actual asset availability before enabling search. Retain
the frozen source for rollback. For sealed 1.5 facts use physical backup below.
Use the [separate recording importer](#import-a-closed-13-practice-recording)
for a closed 1.3 Practice workspace.

The [checkout migration script](scripts/seekdb/migrate_1_3_to_1_4.sh)
also supports offline collection migrations with a fresh collection database.
It uses `ROSCLAW_MIGRATION_FROM` and `ROSCLAW_MIGRATION_TO`. Collection
migrations rebuild vectors from metadata and lack transactional rollback.
Discard incomplete test targets and retry in a fresh namespace.

### Back up and recover physical facts

Freeze the source writers, including projection and recording followers.
Keep the destination offline until recovery finishes. The transaction guard
coordinates restore clients only. Ordinary writers must stay disconnected.
Use a read-only source DSN in `ROSCLAW_SEEKDB_URL` with SELECT on
`daemon_receipt_facts` and `practice_recording_facts`. Save the returned
manifest digest in a separately trusted log. The v1 snapshot includes the
linked MCAP and Practice manifests. It streams facts in ID order with a
16 MiB limit per encoded row, 100,000 asset paths and a 32 MiB manifest.
Allow temporary space for one complete copy of the assets.

```bash
mkdir -m 700 ./backup
rosclaw db physical-backup --bundle ./backup/facts --data-root ./practice-snapshot
```

For a database with tasks, calibration records, benchmarks or other mutable
domain data, export the whole ROSClaw SQL domain together with both fact
tables. Use the base database with SELECT on the domain tables, fact tables
and `schema_migrations`. A scoped fact reader can only export its v1 facts.

```bash
rosclaw db physical-backup --include-domain --bundle ./backup/combined \
  --data-root ./practice-snapshot --artifact-root ./artifact-snapshot
```

This v2 bundle uses one repeatable-read transaction. The trusted digest
also covers the domain manifest. Save the returned `domain_tables` counts.
A new export has its own timestamp and digest.

Use a dedicated frozen directory for local `artifact://` files. Omit
`--artifact-root` only when there are no such references. The exporter
checks URI fields in artifacts, episodes and memory evidence, plus
artifact lists in memory items and execution receipts. It copies each
referenced relative path once. Bare SHA-256 names, recorded sizes and
declared file hashes are verified when present. Other files get a digest
at export. Absolute paths, symlinks and multiple hard links are rejected.
Point consumers at `./recovered/artifacts` after verifying the restore.
MCAP recordings and Practice manifests retain their session paths.

Inspect the returned `external_references` count. References with other
schemes and plain paths retain their SQL values only. Back up those files,
files mentioned only inside recordings or opaque payloads, model weights
and PowerContext archives separately during the same freeze.

Before provisioning the target, check the frozen bundle against the digest
from your independent backup log. This command reads the referenced files
in place without connecting to SeekDB or creating a restore directory.
It accepts both snapshot formats.

```bash
rosclaw db physical-verify --bundle ./backup/combined --manifest-sha256 "$TRUSTED_DIGEST"
```

Compare the JSON report with the export report. A successful check covers
the listed SQL data and bundled assets only. Verify external references,
PowerContext archives, plugin stores and access bindings separately.
Restore repeats the checks before committing.

Switch the DSN to a dedicated empty target. Run the provisioning command
below as its schema owner, including on previously initialized targets.
Migration 041 installs the transaction guard. For restore, use a dedicated
account with SELECT and INSERT on both fact tables and SELECT and UPDATE on
`physical_restore_guard`. Keep the asset destination private.
For a combined restore also grant SELECT on `schema_migrations` and SELECT
and INSERT on all mutable domain tables. Use `--bundle ./backup/combined`
and its digest in the command below. Restore detects the format, verifies
both inventories and commits all tables together. An existing copy must
match in full. A partially populated database will be rejected.

```bash
rosclaw db provision
# Switch ROSCLAW_SEEKDB_URL to the dedicated restore account.
rosclaw db physical-restore --bundle ./backup/facts --data-root ./recovered \
  --manifest-sha256 "$TRUSTED_DIGEST"
```

If the process exits after publishing files or the commit response is lost,
repeat the same restore with the same digest and paths. A `RESTORE_BUSY`
error means the server still holds the destination lock, possibly while it
rolls back the interrupted transaction. Check that other writers are offline
and allow the transaction to finish before retrying. The command never
overrides the lock or automatically retries a write. It compares a fresh canonical digest of the SQL rows
with the trusted snapshot before publishing the files. Before committing,
both the first restore and every retry verify the published asset bytes
and inventory. The restoring account must own the tree, with directories
at mode 0700 and files at 0600. Unexpected entries, links and permission
changes stop the restore. Keep all other writers offline during recovery.
If a retry reports a conflict, keep the original offline and investigate
the difference in a separate clean destination.
Keep old restore clients offline during the upgrade because they use a
different locking protocol. Preserve the daemon ledger, keys and anchor
under separate operator control. See the [PowerContext recovery
procedure](plugins/powercontext-physical/README.md#recover-a-frozen-deployment)
for scope history, private plugin data and access bindings.

### Follow sealed recordings

Run one foreground follower per trusted, append-only Practice workspace.
Use distinct Practice, session and episode IDs for each capture. Install the
`recording` extra for chunk indexing. Provision the schema as described
[below](#index-recordings), then give the follower a dedicated private queue
outside the workspace and a limited `ROSCLAW_SEEKDB_URL` writer account.
The follower needs local catalog and file access. Keep daemon keys separate.

```bash
rosclaw db practice-recordings --follow --data-root ./practice \
  --scope site-a --outbox ./recording-queue/outbox.sqlite --index-chunks
```

The process waits for catalog creation, then stages existing and newly
closed, nonempty MCAP recordings in manifest insertion order. A recording
becomes visible after the recorder closes it and commits the manifest.
Use bounded sessions for periodic updates. Open sessions, empty sessions
and sessions without MCAP have no searchable recording. The follower
checks up to 16 commits per page. A failed integrity check stops the
follower at that recording. Repair from trusted evidence before restarting.

Both this command and [receipt delivery](#follow-committed-daemon-receipts) write newline-delimited
JSON progress under `--follow`. `last_sequence` counts staged recording commits
or identifies the last staged ledger sequence, respectively. `indexed_through`
reports that position only after SQL has acknowledged the queue with no
outstanding or quarantined items. It is null during retries and with
`--stage-only`. Check `more` for another recording page and inspect
`outbox.oldest_unacknowledged_sec` for delivery lag. PowerContext has its
own acknowledgement and retrieval checks.

After a successful delivery, a running SQL follower can wake up to 1,024
transient retries it observed on that queue. This happens at most once
per 30 seconds. It does not retry physical actions. Without a successful
write, or after a restart, the persisted retry schedule still applies
(exponential backoff up to five minutes). In-flight deliveries from a
crashed worker must wait for lease expiry.

Restart with the same root, scope, index options, database and queue.
Keep the queue alongside its cursor and destination binding. Each follower
records the position in the delivery queue before publishing the cursor
file. On restart it can finish an interrupted cursor update. An older queue
paired with a newer cursor stops delivery. For upgrades from builds without
queue checkpoints, keep the old files for recovery and replay the full
retained source into a new dedicated queue. Do not copy or edit a cursor
to skip history. If history is incomplete, restore the missing source
before replay and reconcile outstanding deliveries separately. After catalog
replacement, compaction, or loss of queue state, replay the complete
retained source into a fresh queue with identical settings. Repeated IDs
with identical content reconcile. Changed content is rejected. Keep the
original MCAP files available for window reads.

For discovery, configure `ROSCLAW_MEMORY_SCOPE` and a SELECT-only
`ROSCLAW_MEMORY_SEEKDB_URL`. Set `ROSCLAW_PRACTICE_DATA_ROOT` for local windows.

```bash
rosclaw memory physical --body "$BODY_ID" --domain UNKNOWN --recent-recordings --top-k 5
```

The harness tool `query_memory` takes the same selector as JSON.

```json
{"query":{"body_id":"body-a","allowed_domains":["UNKNOWN"],"recent_recordings":true,"top_k":5}}
```

Use a hit's `evidence.evidence_id` as `recording_id` for an exact read.
Save the same hit's `evidence.digest_sha256` as `RECORDING_FACT_SHA256`.
Pass it as `expected_recording_fact_sha256` with that ID or an exact
`practice_id` on each subsequent read. It covers the entire recording fact,
including the asset digest. On `FACT_DIGEST_MISMATCH` stop and rediscover the
recording before proceeding. Never silently drop the pin. When resizing
a query, retain the pin, context and time window. A byte limit can truncate
a recording's ranked matches. Check `matches_truncated` and `omissions`.
For a mock or fixture import use `--domain FIXTURE` and
`allowed_domains=["FIXTURE"]` throughout. `UNKNOWN` selects unlabeled
recordings, including older sessions with no domain marker. The SQL
reader filters by scope, body and domain before limiting results.
Neither category can attest a hardware action.
Discovery returns up to 20 summaries ordered by recording end time.
A truncated result includes an omission. History grants no execution permission.

To discover streams without guessing the frame, epoch or calibration, use
the recording reader and trusted asset root on the read side too.

```bash
rosclaw memory physical --body "$BODY_ID" --domain UNKNOWN \
  --recording-id "$RECORDING_ID" --recording-streams \
  --expected-recording-fact-sha256 "$RECORDING_FACT_SHA256"
```

For MCP, replace `recent_recordings` with `recording_id` and `recording_streams={}`.
If you know the capture batch name, skip listing recent recordings and use
`practice_id` with `recording_streams={}`. For example, run
`rosclaw memory physical --body camera-a --domain UNKNOWN --practice-id run-1 --recording-streams '{}'`.
Names are case sensitive within the operator scope and body. If two episodes
share a name, select an exact recording ID to disambiguate.

Choose a row in `hits[0].value.recording_streams.streams`. Use its
`recording_window` unchanged in place of `recording_streams` for an exact read.
Window bounds are inclusive MCAP log times. Keep decimal strings for
nanoseconds to avoid losing precision in JavaScript. Each page lists up to
32 observation contexts with source time for this body. Check the incomplete
count and truncation flag. With a non-null `earlier_end_ns`, pass that string
as `recording_streams.end_ns` for the previous page. Each indexed page verifies
up to 64 MiB including the channel chunk. An unindexed file must fit in full.
An omitted map matches only observations without a recorded map revision.

To search a known context across sessions, combine `recent_recordings=true`,
`recording_window` and `recording_search`. The CLI accepts `--recent-recordings`
with the two JSON selectors. Set the requested time range and keep the exact
stream, clock and revisions. Up to 20 recent recordings share one 64 MiB
budget for stored and decoded bytes. Results rank recordings by their best
matching observation, using spatial distance, model score or log time.
Each hit identifies the recording to use for event-level readback.
Check `omissions` even when hits are present. A limited search cannot
establish that an event never occurred.

### Save a camera observation

Install the recording extra. The operator must first enable
[image export for the owning account](docs/ROSCLAWD.md#reading-a-previously-captured-rgb-d-image).
Use the exact instance and action ID from a completed camera capture.
Choose a new directory in a private parent. It will contain raw image data.

```bash
rosclaw practice run --robot "$BODY_ID" --skill realsense_capture_rgbd \
  --action-id "$ACTION_ID" --output-root ./frame-01 --json
rosclaw practice verify "$PRACTICE_ID" --data-root ./frame-01 --strict --json
```

Set `PRACTICE_ID` from the first result. Keep the event ID, timestamp and
receipt digest with the recording. The command retrieves two verified PNGs
from the original daemon. It never opens a device, calls a model or uploads
the data. Supply `--socket` or `--workspace` if you use a separate daemon.
The recording contains one aligned RGB-D observation in MCAP and JSONL, up
to 2,400,000 pixels to fit the archive reader's 16 MiB chunk limit. Protect
both files. The depth scale is the adapter's reported value. The source
time is the host's capture completion time. The log time is the import time.
The copied recording has domain `UNKNOWN`. It cannot establish device
timestamps, calibration, exposure synchronization or physical qualification.
The original receipt stays in rosclawd. Index the recording separately
using the [recording workflow](#index-recordings).

For an offline demo with a linked RealSense profile, replace
`--action-id "$ACTION_ID"` with `--mock`. This writes a synthetic
Practice episode with domain `FIXTURE`. Add `--provider mock_vlm` for a
local brightness classification. Periodic camera recording with
`practice start` also requires `--mock`. External providers cannot be used
in either mode.

### Sample historical RGB-D

After indexing a single imported frame, use the `practice_id` and
`recording_search` object returned by `practice run`. Change `pixels_uv`
to select the pixels you need. For example, with those values saved as
shell variables, run

```bash
rosclaw memory physical --body "$BODY_ID" --domain UNKNOWN \
  --practice-id "$PRACTICE_ID" --recording-search "$RECORDING_SEARCH"
```

To recover a missing selector, request `--recording-streams '{}'` on the
same batch. When calibration or timing information is incomplete, the
response can include up to 32 `raw_frames` and an omission explaining the
missing context. Copy one `event_id` and its decimal `log_time_ns` into
`{"modality":"visual","event_id":"EVENT","log_time_ns":"TIME","pixels_uv":[[0,0]]}`.
This exact lookup accepts a single recording and returns raw pixels only.
It always leaves `camera_xyz_m` null. Omit `recording_window`, labels and
similarity filters. A missing or incorrect timestamp cannot select another
frame.

For a complete sensor context select the recording and window as above.
A visual search lists event IDs,
dimensions and whether the event carries inline samples. To read exact
pixels, set `recording_search` or pass the following JSON to `--recording-search`
after substituting the selected event ID.

```json
{"modality":"visual","event_id":"cam-0","pixels_uv":[[0,0],[1,1]]}
```

Each pair is a zero-based column and row. A single event can return up to
64 RGB8 and raw depth samples with SHA-256 for both complete planes. An
out-of-range coordinate or missing or invalid plane returns no sample. The
reader never follows a file path or URL in a camera event.

For capture, `RGBDFramePayload` supports aligned row-major base64 `rgb8` and
`depth_16uc1_le` fields with encodings `rgb8` and `16UC1`. The latter stores
little-endian unsigned 16-bit depths. Supply `rectified=true`, pinhole
`intrinsics=[fx,fy,cx,cy]` in pixels and `depth_unit_m` only when calibrated
for that frame. The reader derives `camera_xyz_m` in the optical frame for
nonzero depths with this information. Otherwise the point is null. The
coordinates are historical estimates and have no implied map transform.

To find detections recorded with the frame, try the following selector.
The label is case sensitive. Optionally pin the model artifact with
`model_sha256` and add `event_id` with `pixels_uv` to sample a region.

```json
{"modality":"visual","object_label":"orange cone","min_confidence":0.8}
```

Record the successful physical model receipt's `proposal` with the original
frame, `body_revision` and `world_revision`. The provider binds a single,
upright 8-bit RGB PNG up to 4,194,304 pixels to its decoded RGB8 digest. The
event must use `clock_id="utc"` and the original `source_timestamp_ns`.
Retrieval compares the pixels, dimensions, capture time, frame and revisions.
A missing or mismatched binding leaves the inference unverified. A match
reports what the model proposed at capture, including its provenance and
historical validity limit. It establishes neither current presence nor
permission to act.

An existing RGB-only stream may be replayed as `camera.rgb_frame`. Its
payload carries `width`, `height` and inline `rgb8` (base64, row-major,
three bytes per pixel). Omit depth fields. Supply the same capture context
and revisions as for RGB-D, plus the bound `proposal` or `visual_embedding`
for the query. The reader reports `RGB_ONLY` and permits historical detection
and color similarity. It cannot supply `pixels_uv`, metric coordinates or
depth comparisons. A damaged `camera.rgbd_frame` must stay labeled RGB-D.

### Find similar views

For cameras with recorded visual embeddings, select a reference event in
the same context. Copy its `log_time_ns_decimal` string to `log_time_ns` and
its hit's `evidence.evidence_id` and `evidence.digest_sha256` to the two fields
inside `similar_to` below. Replace all sample identifiers. A separate top-level
`expected_recording_fact_sha256` pins an exact candidate and must be omitted
for `recent_recordings`. You may replace the
reference `recording_id` field with the exact `practice_id` if known.

```json
{
  "modality": "visual",
  "similar_to": {
    "recording_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "expected_recording_fact_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    "event_id": "cam-0",
    "log_time_ns": "1800000000000000003",
    "max_cosine_distance": 0.2
  }
}
```

Set the outer `recording_window` to the candidate time range. The reference
and candidates share the exact sensor context and byte budget. The self
match is excluded. Shorter cosine distances rank first. Calibrate the
threshold on representative views before use.

The camera worker supplies `RGBDFramePayload.visual_embedding` as a
`rosclaw.contracts.perception.VisualEmbedding` with the model identity,
preprocessing digest, scope, dimensions, RGB8 digest, capture time and up
to 4096 finite vector components. Retrieval checks each binding and compares
compatible nonzero vectors within the selected evidence. The tool returns
source references and distances without sending vectors to the host.
Similarity alone cannot identify an object or establish a safe route.

For a fixed viewpoint with aligned depth, optionally add both
`"depth_uv": [320,240]` and `"max_depth_delta_m": 0.04` inside `similar_to`.
This constrains the optical-axis distance at a single corresponding pixel.
The result includes both depths and plane digests. A missing depth, invalid
pixel or different intrinsics leaves that comparison unverified. The
constraint assumes pixel correspondence and does not track a moving target.

### Index recordings

Index sealed MCAP recordings from a trusted local Practice workspace or a
private snapshot. Staging requires a closed session, a successful flush report for all
recording paths, and matching event counts, IDs, timestamps and types in the
catalog and offset index. Keep incomplete or older recordings without this
report for offline inspection. Staging leaves them out of the delivery queue.
Keep the outbox outside the source workspace. Run
`rosclaw db practice-recordings --outbox ./queue/outbox.sqlite --provision`
against the destination as its schema owner. For regular delivery, use
`ROSCLAW_SEEKDB_URL` with `SELECT` and `INSERT` grants on
`practice_recording_facts` and a dedicated outbox.

```bash
rosclaw db practice-recordings --outbox ./queue/outbox.sqlite \
  --data-root ./practice-snapshot --practice-id PRACTICE_ID --scope site-a --stage-only
rosclaw db practice-recordings --outbox ./queue/outbox.sqlite
rosclaw db practice-recording FACT_ID --verify-data-root ./practice-snapshot
```

The read command uses `ROSCLAW_MEMORY_SCOPE` and a `ROSCLAW_MEMORY_SEEKDB_URL`
credential with `SELECT` access. The index stores a workspace-relative file
reference, its size and digest. The MCAP stays in the Practice workspace.
Import preserves `FIXTURE` for labeled mock recordings. Older recordings
without a domain remain `UNKNOWN`. Neither can establish hardware execution.

For random windows in a large recording, install the `recording` extra and add
`--index-chunks` to the **first** staging command above. Use the same flag on
retries. Chunk indexing verifies the envelope identities, timestamps, sequence,
provenance, event count and reconstructed JSONL digest against the sealed
recording. Whole-file staging verifies metadata, size and file digests
without decoding the messages. Changing an existing immutable fact would conflict with its original
digest. Existing unindexed files retain the 64 MiB whole-file limit.

When the MCAP writer supports public chunk flushing, Practice isolates events
of at least 1 MiB of encoded JSON in separate chunks. This reduces reads for
small telemetry windows adjacent to large images. Existing files are unchanged.
More chunks can increase index size and reduce the duration that fits under the
16,384-chunk limit. For long captures, use
`RecorderConfig(mcap_enabled=True, mcap_split_large_events=False)` to keep
native writer chunking. Older writers without this API use native chunking.

Staging checks the complete file against the catalog and seals log-time
ranges, offsets, sizes and SHA-256 digests inside the scoped SeekDB fact. It
supports the single-channel Practice writer with uncompressed or Zstandard
chunks, up to 16,384 chunks of at most 16 MiB decoded each. A window verifies
the channel-defining first chunk and every overlapping chunk, with a combined
64 MiB budget charged at the larger of encoded and decoded sizes per chunk.
Narrow the time range on `RECORDING_SIZE_LIMIT`. Window reads make no claim
about untouched chunks. Use `--verify-data-root` for full-file verification.
Restore indexed snapshots with a version that supports `chunks_v1` in the
recording asset. Older readers may reject that additional field.

### Import a closed 1.3 Practice recording

Install the `recording` extra. Start with a trusted, frozen backup of the
entire Practice data root including its local catalog, manifests, episode
files and every JSONL segment. Use a clean checkpointed copy with no open
writers, WAL, shared memory or rollback journal. Preserve all originals.
Never delete journal files to get a backup through inspection.

Inspect one nonempty PracticeRecorder or PracticeCoordinator session at a
time. Use a private directory outside the backup with space for temporary
and final copies.

```bash
mkdir -m 700 ./conversion
rosclaw db practice-migrate-1-3 --data-root /offline/practice \
  --practice-id PRACTICE_ID
```

Check the session, outcome, original verification result, segment list and
event count against your own records. An existing single MCAP must reproduce
the JSONL stream. Without MCAP, conversion encodes that stream into a new
MCAP. Older writers did not seal every rotated segment. The returned
`source_sha256` binds the files at inspection time and cannot establish
their history before inspection. Keep incomplete or disputed backups offline.

Set `SOURCE_SHA256` to the reviewed digest. Choose a fresh destination.

```bash
rosclaw db practice-migrate-1-3 --data-root /offline/practice \
  --practice-id PRACTICE_ID --source-sha256 "$SOURCE_SHA256" \
  --out ./conversion/copy
```

Save the new `recovery_sha256` separately. Conversion checks the reconstructed
recording before publishing the local directory. The converted manifest keeps
the original close times, historical outcome and previous verification result.
The new seal covers the converted bytes. The evidence domain stays `UNKNOWN`.
Delivery to SeekDB is a separate decision. To prepare an import for inspection
without sending it, stage the converted catalog in a private local queue.

```bash
mkdir -m 700 ./conversion/queue
rosclaw db practice-recordings --outbox ./conversion/queue/outbox.sqlite \
  --data-root ./conversion/copy --practice-id PRACTICE_ID --scope site-a \
  --index-chunks --stage-only
```

### Recover a sealed Practice recording

For a nonempty single-file MCAP, keep the entire `sessions/` tree, including
the episode summary under the session ID. Save `recovery_sha256` from
`practice record-scan --json` or `PracticeRecorder.summary` separately in
trusted storage. ROSClaw uses it to verify the recovery.json file that the
recorder writes under `sessions/PRACTICE_ID/`. The MCAP digest alone cannot
establish a successful close. Install the `recording` extra for both paths
below.

To ingest a detached copy containing only `sessions/`, use the same scope
and chunk indexing choice as the original import. Supply the trusted digest
via `RECOVERY_SHA256`. This streams the MCAP and checks the original JSONL
digest even if JSONL was lost. No local recording index is created. The
delivery queue still needs its own private directory. Omit the digest for
a normal catalog import. Archive mode rejects a workspace with `indexes/`.

```bash
rosclaw db practice-recordings --outbox ./queue/outbox.sqlite \
  --data-root ./archive --practice-id PRACTICE_ID --scope site-a \
  --recovery-sha256 "$RECOVERY_SHA256" --index-chunks --stage-only
```

To recover local browsing and event offsets, choose a new output directory
outside the archive. Reserve space for the MCAP, decoded JSONL and index.

```bash
mkdir -m 700 ./restore
rosclaw db practice-rebuild --data-root ./archive --practice-id PRACTICE_ID \
  --recovery-sha256 "$RECOVERY_SHA256" --out ./restore/workspace
```

For an older recording with a complete commit report, export the receipt
**before** retiring the intact catalog and JSONL. Use a stopped, trusted
snapshot and a private destination. Save the returned digest separately.

```bash
mkdir -m 700 ./legacy
rosclaw db practice-recovery --data-root ./practice-snapshot \
  --practice-id PRACTICE_ID --out ./legacy/receipt.json
```

When recovering this archive, set `RECOVERY_SHA256` to the digest saved at
export and pass the exported file with `--receipt`. The same flag works
with the direct import command above.

```bash
rosclaw db practice-rebuild --data-root ./archive --practice-id PRACTICE_ID \
  --receipt ./legacy/receipt.json --recovery-sha256 "$RECOVERY_SHA256" \
  --out ./legacy/workspace
```

Recovery checks the manifest, episode, summary and commit watermarks. Each
metadata file is limited to 1 MiB. The chunk limits above apply. Missing
evidence or changed files cause failure. The new workspace contains only the
selected core recording. Keep the full backup for external media, custom
metadata, other episodes and delivery history. Original manifests retain
historical paths. The rebuilt catalog uses the new paths. Rebuilding does
not send facts, restore approvals or execute actions.

### Large recordings

When its catalog queue fills, `PracticeRecorder` keeps appending the source
events to disk. It remembers the first missing JSONL offset and catches up
the index at the next explicit flush or at close. An incomplete index prevents
a successful seal. The recorder moves finalization off the `practice.stop`
callback for a deferred index or at 64 MiB of JSONL. Call `recorder.wait_for_seal(timeout=...)` after
publishing the stop event, or `recorder.stop()` at shutdown. A timeout
leaves the same writer running. While `recorder.finalizing` is true, the
summary and final flush report are unavailable. Check the completed report
and saved digest before archiving. A subsequent start waits for that seal.

The regular event history keeps up to 10,000 events within an estimated
64 MiB by default. Oversized or deeply nested payloads can skip this
cache while still reaching live subscribers. Use MCAP for complete replay.
`EventBus.get_stats()` reports `history_bytes` and `history_byte_limit`.
The reserved priority queue has a separate count limit.

### Release and rollback

Before merging, run this check from the reviewed checkout with GitHub CLI
access. Use the branch under review and a new evidence filename each time.

```bash
scripts/check-pr-green.sh refactor/1.5-convergence \
  --sha "$(git rev-parse HEAD)" --evidence /tmp/rosclaw-checks.json
```

This checks push jobs on the named branch. PR merge commits, production
signing, hardware acceptance and publication require separate review.

`scripts/build_release.sh` builds the signed Linux offline bundle from a clean
Git checkout. Set `ROSCLAW_RELEASE_COMMIT` to the full Git commit when using an
exported source tree. The bundle records the same commit as the installed Core
wheel diagnostic. The default builder generates **development signatures**. Keep
`ROSCLAW_SIGNING_HOME` in a private directory outside the source and output.
The default build downloads wheel dependencies. For an isolated build set
`ROSCLAW_RELEASE_WHEELHOUSE` to the prepared dependencies and cache the
build backend for uv. Use the target CPU architecture and Python minor
version with venv support. Check the generated build-info.json for the exact interpreter
and commit, and the generated sbom-cyclonedx.json for installed dependency versions.

For a release build, provision an external signing executable and an
independently trusted public key. The signer reads the exact manifest bytes
from stdin and writes only the binary signature to stdout, compatible with
`openssl dgst -sha256 -verify`. Keep the private key in the signing service.
Use a fresh output directory per build. A failed build leaves older archives
untouched. The builder verifies the signature before publishing the archive.

```bash
export ROSCLAW_RELEASE_SIGNER=/path/to/approved-signer
export ROSCLAW_RELEASE_KEY=/path/to/release-public.pem
ROSCLAW_DIST_DIR="$(mktemp -d)" bash scripts/build_release.sh --release
```

Use `--require-release` on both install and rollback to enforce the signed
profile alongside the external key. Use separate prefixes and keys for
development and release. This installer refuses a development replacement
of an active release, including rollback. Keep the trusted installer and
prefix protected from modification. The profile identifies the signing
workflow. Version qualification and approval are separate release gates.

Authenticate the distribution and installer through a separate trusted
channel before running any included script. Obtain the public key separately.
Use an account-owned directory outside the extracted bundle and keep the
Python interpreter and installation prefix at stable paths. With OpenSSL
and the matching Python available, install from the extracted directory.

```bash
export ROSCLAW_PREFIX="$HOME/.local/share/rosclaw"
export ROSCLAW_RELEASE_KEY=/path/to/independent-release-public.pem
./install.sh --offline
export PATH="$ROSCLAW_PREFIX/bin:$PATH"
rosclaw --version
```

Installation always uses the signed wheels offline. It checks the installed
commit, dependencies, and the four commands `rosclaw`, `rosclawd`,
`rosclaw-mcp` and `rosclaw-mcp-serve` before and after activation. A failed
public check restores the previous command paths. Run one installer at a
time. Keep the services stopped during upgrades, including the first migration
from an older directory-based 1.5 installation.

On Linux, the bundled daemon shares a directory lock with the installer.
While it runs, install and rollback fail with `Release prefix busy`. The
daemon also refuses to start from a retired build, during a switch or
with an unresolved activation journal. Start it via the active prefix.
The lock only covers participating daemons under that prefix. Older
versions, separate installations and independent controllers still need
explicit shutdown. The installer never commands or verifies physical stop.

Before upgrading a configured robot, use the site's stop procedure and verify
the stopped state. Stop the ROSClaw services and save the old installer or
wheel, signed Pack and adapter, instance configuration, ledger with its key and
anchor, and matching database and Practice snapshots. Preserve new receipts
and recordings before restoring a previous data snapshot. Keep those facts in
separate archives for read-only recovery. On restart, verify the daemon is
disarmed and reconcile receipts by their original action IDs before an operator
authorizes new work.

For a signed 1.5 bundle use the trusted rollback script with the installed
prefix and the external key for the rollback target. It verifies the
`previous` payload and builds a fresh environment from its wheels. The
`current` and `previous` links point into `releases/`. Prior builds remain
there for recovery. Keep both linked builds. Reinstalling the identical
manifest builds a fresh environment and keeps a distinct rollback target.
If none exists, the previous link points to the most recent installed copy.
Changing the manifest, even at the same version, rotates the previous build.

Record the printed manifest SHA256 for each trusted installation. To select
an exact build, pass `--expected-manifest-sha256 "$target_digest"` to
`install.sh` or `rollback.sh` alongside `--require-release`. Use the approved
digest for the target build from your release records. A mismatch stops the
operation before installation. A match still requires the external key and
signature checks.
If the installer process dies
during activation, keep the robot disarmed and rerun the saved authenticated
installer with the same prefix and trust anchor. On acquiring the lock it
restores the previous pointers and launchers before retrying. Preserve any
`.activation-*` directory until recovery completes. This covers process exit.
For filesystem damage or power loss, use verified backups. After moving back to a legacy
installer, use the saved newer bundle's `rollback.sh --prefix "$ROSCLAW_PREFIX"`
for subsequent switches. For 1.3 use the archived 1.3 installer in a separate
prefix. Restore data and robot configuration separately using the snapshots
that match that version.

```bash
export ROSCLAW_PREFIX=/path/to/install
export ROSCLAW_RELEASE_KEY=/path/to/release-public.pem
"$ROSCLAW_PREFIX/current/rollback.sh"
```

### Create a local skill draft

Run `rosclaw skill init table_probe --output ./skills/table_probe` from
a project directory. Validate it with `rosclaw skill validate ./skills/table_probe`.
The draft remains local. Only a matching draft or an empty directory can be
replaced with `--force`. The command prints the saved copy's path. The CLI
refuses links, installed version trees and collisions with another registered
location. If registration fails, check the reported error and preserve the
original registry before repairing it.

Build a local archive with `rosclaw skill package ./skills/table_probe --output ./dist --include-evidence summary --json`.
Run `rosclaw skill verify-package ARCHIVE --json` on the resulting file.
The default `summary` choice includes only reports under `evidence/reports/`.
Use `none` to omit the evidence directory or `full` to include recordings and
other evidence. Review files for private data before sharing a package. Local
snapshots and upload receipts stay in the workspace.

Packaging checks the current files against any existing evaluation index.
After editing a validated policy, evaluate and promote the updated candidate
before packaging it. Each new archive contains its own file index, manifest
and dependency lock. The verifier checks their consistency and rejects older
archives without this evidence selection and lock binding. Rebuild those
from a trusted workspace. Verify publisher identity and the archive digest
separately. A package check grants no permission to control a device.

Local skill handlers must return an explicit `status` of `success`, `blocked`,
`degraded` or `error`. Existing handlers returning a literal boolean `ok` or
`done` remain supported. Missing handlers return `SKILL_HANDLER_UNAVAILABLE`.
An unrecognized or inconsistent completion fails. Only success exits zero.
Handler success describes the local operation. For physical work always
check the original daemon receipt and its observation evidence.

A pinned `name@version` uses only that version's handler and Body manifest.
Unversioned plugins can serve a bare name with just one registered version.
Rollback keeps deprecated entries inspectable and blocks execution.
Each attempt has its own episode ID. If `metadata_persisted` or
`completion_published` is false, check history services and the original
result before taking further action. Never retry motion to repair history.
Versioned skill counters use distinct rows in SeekDB. Legacy unversioned
totals remain historical and are excluded from new per-version counts.

For explicit catalog installs, `rosclaw skill install NAMESPACE/NAME` checks
the catalog digest, identity and version before updating the local index.
The `official` label reports catalog provenance. It does not verify a
publisher signature. A cached registry can still answer offline searches.
Installing a new pin requires a fresh catalog. Downloads are limited to
64 MiB. The installer reads metadata without importing downloaded code.

Reinstalling the same version with identical contents leaves the existing
directory intact. After interruption, repeat the same command to verify
and adopt an identical complete directory. If the directory differs or
the index is damaged, back up your skills directory before restoring from
a trusted copy. Locate the installation index with
`ls -l "$ROSCLAW_HOME/skills/installed.lock.json"`.
Local edits to indexed files hide the affected skill
from discovery. Previous versions remain on disk.

## Developer Install from Source

Run `make install` for editable Core, developer dependencies and the local
MuJoCo plugin. `make setup` also runs first boot in the checkout's
`.rosclaw` directory and full diagnostics. Set `ROSCLAW_HOME` explicitly
if you prefer a separate development workspace.

```bash
make setup
. .venv/bin/activate
```

Run the test suite:

```bash
PYTHONPATH=src pytest tests -q
```

---

## Website installer options and troubleshooting

| Setting | Default or behavior |
|---|---|
| `ROSCLAW_INSTALL_ROOT` | `~/.local/share/rosclaw` for source and the virtual environment |
| `ROSCLAW_BIN_DIR` | `~/.local/bin` for the CLI wrapper |
| `ROSCLAW_HOME` | `~/.rosclaw` for first boot and runtime state |
| `ROSCLAW_CHANNEL` | `stable` for the recommended Alpha snapshot, `main` for a pinned experimental snapshot |

If `rosclaw` is missing from PATH, use the wrapper path printed by the installer.
If Python is unsupported, put a Python 3.11, 3.12, or 3.13 interpreter with `venv`
on PATH as `python3`. The installer preserves existing installs. Use a fresh
virtual environment for a side-by-side source trial.

See [First Boot](docs/FIRSTBOOT.md) to configure the workspace and
[Quick Start](QUICKSTART.md#path-b-agent-integration) to connect a coding agent.

### Maintainer checklist for Python distributions

A push builds the Core, Lean and MuJoCo wheels and source archives. A tag
does not publish anything. The CI/CD manual dispatch also defaults to testing
only. Keep the protected environments `testpypi` and `pypi` separate, with
trusted publishing and independent approval configured for production.

1. On the default branch, verify the full commit you intend to release
   with [the candidate checker](scripts/ci/check_candidate.py). Use a new
   file for the evidence.

   ```bash
   python scripts/ci/check_candidate.py main --sha "$(git rev-parse HEAD)" --evidence push.json
   ```

   All four push workflows must pass on that commit. Resolve incomplete
   retries with a full rerun and review the new artifacts.
2. Download `dist-<attempt>` from that CI/CD push to an empty directory.
   Run `python scripts/ci/verify_distributions.py dist --sha <full-sha>`
   in a checkout of the same commit. The checker validates all six commit
   stamps and compares each installed payload with its source archive,
   including the relocated Core resources and MuJoCo assets. A matching
   package version alone cannot identify the reviewed build.
   Review the six archives, installation
   and rollback evidence, field acceptance and independent assessment.
   Record the printed digest of the **SHA256SUMS file** with the decision.
3. For a TestPyPI rehearsal, dispatch CI/CD on the default branch with
   `publish_testpypi` enabled, `approved_sha256` set to that digest and no tag.
4. For production, require a stable version and an existing matching tag
   at that head. After approval, the environment owner sets
   `ROSCLAW_APPROVED_SHA256` on the protected `pypi` environment only.
   Dispatch on the default branch with `release_tag` and `approved_sha256`,
   leaving TestPyPI disabled. Clear the approval variable after the attempt.
   The job rechecks the push and downloads its exact artifact. If the
   artifact expired, repeat qualification for the replacement build.

Python package approval does not sign the offline Linux installer. The
external signing and rollback checks above remain separate.
