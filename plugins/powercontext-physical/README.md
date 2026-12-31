# ROSClaw physical memory for PowerContext

These optional plugins project ROSClaw's historical action receipts into
PowerContext 1.6.2. The `physical-memory` family supports exact action ID
lookup in generic search and Prepared Context. Each revision cites the
original Source and the digest of the underlying SeekDB receipt.

## Deploy the plugins

Use two Python environments on the same host. Core uses MCP 2.x and
PowerContext 1.6.2 Server uses FastMCP with MCP 1.x. The Core environment
also serves the CLI and the agent's MCP server. No server dependency is
needed there.

When provisioning a new Core environment with uv, precompile the reviewed
wheel and its dependencies. Each eligible search starts an isolated reader that
can use existing bytecode but cannot write its own cache. Use the path to
the exact wheel approved for the deployment.

```sh
uv venv --python 3.12 .venv
uv pip install --compile-bytecode --python .venv/bin/python "${CORE_WHEEL:?Set CORE_WHEEL to the reviewed wheel path}[powercontext]"
```

With Core already installed in `.venv`, run the following commands from a
deployment directory owned by the service operator. Pick a new output
directory for each upgrade.

```sh
uv venv --python 3.12 .pc-server
uv pip install --compile-bytecode --python .pc-server/bin/python 'powercontext[server,cli,seekdb]==1.6.2'
export ROSCLAW_RECEIPT_PYTHON="$PWD/.venv/bin/python"
export POWERCONTEXT_SERVER_PLUGINS_DIR="$PWD/pc-plugins"
"$ROSCLAW_RECEIPT_PYTHON" -m rosclaw.entrypoint memory powercontext-plugins --export "$POWERCONTEXT_SERVER_PLUGINS_DIR"
```

The export includes each declaration and the portable receipt contracts
covered by its plugin digest. Without `--export` the command prints the
directory containing just the declarations. Keep the exported files and
both virtual environments under deployment control. If other plugins are
installed, stage both complete exported subdirectories alongside them.
Replace both plugins and the matching Core reader together and restart
the server. Verify both digests in `GET /v1/plugins`.

Before each activation, the PowerContext upgrade hook checks the contract
in the plugin snapshot against the imported modules and the installed
reader. This check runs the reader in isolated mode with an empty
environment and closed input. It does not connect to SeekDB. A missing,
older or incompatible reader fails activation. If a replacement fails,
check the version digests since the previous version can remain active.
After activation, each batch and latest-receipt request includes the
plugin contract digest. The reader verifies it before opening a database
connection. A mismatched deployment can interrupt search or capture
even when the server still lists both plugins as loaded. Check the
viewer probe again after any in-place reader change.

To roll back, restore the previous reader and both matching exports
together. Recheck the known receipt as a viewer before routing prompts.
The digest checks deployment consistency. It cannot authenticate a reader
or take the place of a reviewed installation.

1. Run PowerContext from `.pc-server` with access enforcement enabled.
   Bind its service environment to the two absolute paths above. Point the
   reader at the Core virtual environment's Python, preserving the venv
   symlink. The reader uses isolated Python mode, so Core must be installed.
2. Select a PowerContext Scope whose members can see the entire mapped
   receipt collection. Set `ROSCLAW_PC_SCOPE` to that Scope ID and
   `ROSCLAW_MEMORY_SCOPE` to the ROSClaw scope in SeekDB. Set
   `ROSCLAW_MEMORY_SEEKDB_URL` in the protected server environment. Use a
   SELECT-only account on the authorized receipt collection.
3. Configure contribution access for the background processing principal
   in the mapped Scope. Verify a complete Source and Artifact readback
   after startup. Cold plugin startup can initially return HTTP 503 even
   when the server itself is ready. With an indexed historical receipt, run
   [the installed viewer probe](../../INSTALL.md#verify-a-powercontext-deployment-after-a-restart)
   before routing prompts. Record the first outcome and search latency separately.
   A successful probe covers the selected viewer and receipt only.
   Deploy a new Scope if the authorized audience or receipt mapping changes.

Each Source check, generation batch or eligible search starts one bounded
Core reader. Its environment contains only the physical scope and database URL.
Receipt locators travel over standard input. PowerContext credentials and
the user's prompt stay out of the reader. Without a configured reader,
Source delivery reports the store as unavailable.

## Receipt visibility and review

Search and Prepared Context use only current, active receipt revisions.
The plugin checks the physical scope, canonical ID, exact receipt fields
and single direct Source. It excludes replacements, merged records and
derived artifacts. Exact ID search checks the selected receipts against
SeekDB in one read batch (at most 16 locators, three seconds for the
reader). The reader receives only body, action, domain and expected digest.
The digest selects one exact source when several projections share an action
ID. A latest-action search still requires an unambiguous action and timestamp.
Missing, ambiguous or changed facts are omitted. An unavailable reader
supplies no passage. For deployment checks only, exact searches with
`mode` set to `verify` require both body and domain filters. If the reader
cannot confirm a candidate because the store or reader is unavailable, the
plugin returns HTTP 424 with `receipt_store_unavailable`. The response
omits connection details. With no matching candidate it returns no hits,
without contacting the reader. Scope and lifecycle checks apply in both modes.
The plugin checks each confirmed revision again for
concurrent governance changes. It never fills a discarded slot from outside
the selected window. PowerContext 1.6.2 filters the current revision before
returning search results. Its search response omits governance fields.

A generated receipt is a historical projection. Writing it grants no
approval to an Experience candidate, skill or deployment. Forgetting a
projection deprecates it in PowerContext. The original SeekDB fact remains
available to authorized history readers. Replaying a Source cannot
reactivate a forgotten or retired projection. For audit purposes a caller
with the required access can still inspect an explicit historical revision.

## Verify an artifact as a viewer

Install `rosclaw[powercontext]` in the CLI or agent MCP environment. Configure
the same `ROSCLAW_MEMORY_SCOPE` and read-only `ROSCLAW_MEMORY_SEEKDB_URL` as
above. Set `ROSCLAW_PC_SOCKET` to the absolute path of the local PowerContext
Unix socket and `ROSCLAW_PC_SCOPE` to the mapped scope ID. The viewer and
receipt feed both require 1–160 ASCII letters, digits, underscores or hyphens.
Use the generated ID from the server, never a display name or URL. Provide a separate
`scope.viewer` credential in `ROSCLAW_PC_READ_TOKEN`. Keep contributor and
database write credentials in the history service. Rebuild the Codex plugin
after upgrading so it forwards the new variable names at launch.

```sh
rosclaw memory physical --body ROBOT_INSTANCE --domain SHADOW \
  --action-id ACTION_ID --include-powercontext
```

When a verified original is essential, use `--require-powercontext` in place
of `--include-powercontext`. In `query_memory`, set `include_powercontext` to
the string `"required"`. Use an exact action or an episode search with
`top_k: 1` (`--top-k 1`). Query other evidence separately. Missing, retired,
unreadable or mismatched evidence produces `ABSTAIN` with no hit (CLI exit 1).
Inspect `omissions.powercontext` and stop. A raw search result alone yields
`SOURCE_UNVERIFIED`. The original action Source can establish what was
recorded for that action. A separate decision needs its own source.

In `query_memory`, use `include_powercontext: true` with an exact action ID
or with `episode_search`. A search checks only the first returned action,
reading back its unique fact and matching all its evidence fields under the
same deadline. For another hit repeat with that exact action ID.
The second expert runs only for a verified, returned SeekDB receipt. The
client derives the artifact ID from the verified evidence ID and reads
`GET /v1/scopes/{scope}/artifacts/physical-memory/{artifact_id}` directly.
This avoids starting a search worker for an already identified receipt.
The viewer checks both scopes, exact content, stable ID and revision format.
It uses the same credential to read the original captured Source by its
expected ID and compare the locator and projection with the SeekDB fact.
The last read checks the exact artifact's `/governance` endpoint. All three reads share
one 500 ms budget within the query deadline. If the current revision
differs, has been withdrawn, or cannot be checked, only the original SQL
fact remains. A link describes the last read and may change afterward. It
does not grant authority or attest to live conditions. Missing, ambiguous,
mismatched and timed-out results leave the SQL evidence available and give
a reason in `omissions.powercontext`. For `POWERCONTEXT_ACCESS_DENIED`, check
the viewer binding for that scope. Do not retry with a writer identity.
A missing or conflicting original yields `SOURCE_NOT_FOUND` or
`SOURCE_MISMATCH`. Conflicting artifact identity yields `ARTIFACT_MISMATCH`.
A readable current revision whose governance says retired or deprecated
yields `ARTIFACT_WITHDRAWN`. Missing revisions yield `ARTIFACT_NOT_FOUND`.
The response contains the verified Source ID, never private Source annotations.
If space is tight the optional
`selected_experts` and `expert_status` summaries may be omitted.

## Recover a frozen deployment

Use a fresh offline target. Keep the original deployment available for
rollback. Record the freeze time, versions, plugin digests, scope mapping,
source sequence per feed, outstanding deliveries and asset locations.
Pause ingestion and plugin generation after draining accepted work. Treat
the following as separate checkpoints in the same maintenance window.

1. Back up [physical facts and linked recordings](../../INSTALL.md#back-up-and-recover-physical-facts)
   and any external assets. Preserve their hashes and the scope bindings.
2. Use PowerContext's [portable archive](https://powercontext.oceanbase.io/en/docs/operate/portable-archive/)
   for each complete scope. Record the archive hash, record counts and total
   digest. Export active access bindings separately with the administrative
   bindings API, including all pages, roles, resource types and expirations.
   Keep credentials out of these files.
3. Inventory plugin-owned stores. The two plugins here read immutable facts
   and use the PowerContext artifact catalog. For plugins that also own
   private data, use their supported export and restore procedure. For a
   dedicated SeekDB SQL store, a [logical export](https://docs.seekdb.ai/seekdb/upgrading-via-mysqldump/)
   can preserve the plugin's tables. Check every table's schema, row count,
   scope and ordered digest. A private store can span multiple scopes.
   PowerContext 1.6.2 names each sibling database after its plugin. A second
   catalog on the same tenant can still reuse the original private store.
   Verify on a separate instance or tenant and check that it is empty first.
   Never copy unrelated scopes into a less privileged deployment.
4. Verify the files against hashes retained outside the bundle. Provision a
   new SeekDB target and restore the physical facts. Run PowerContext
   `server db-migrate` on the new server, install the matching plugin
   declarations and run `archive restore --dry-run` before `archive restore
   --yes`. This includes an empty embedded SeekDB target. Check the bundle
   ID, totals and projection readiness. Restore any private data offline
   to its matching schema with a separate role. Restart the target server
   while isolated. Check database readiness, enforced access and the loaded
   plugin digests. PowerContext 1.6.2 can report a ready archive on an
   unmigrated embedded database whose server cannot start.
5. Confirm a normal reader is denied before reinstating access. Recreate
   only reviewed, unexpired grants using the bindings API with stable
   idempotency keys. Compare the active bindings, exact Source IDs,
   Artifact IDs, revisions, lineage and context with the frozen records.
   Test both an authorized reader and a principal outside the scope. Verify
   private-store lookups against the same revisions. Stop on any mismatch.
6. Resume ingestion from the recorded watermarks and reconcile pending
   deliveries by identity and digest. Keep hardware control and permits
   separate throughout recovery. No archive authorizes a new action.

## Follow the daemon receipt feed

Install `rosclaw[powercontext]` in the history service environment. Configure a
daemon receipt feed for the same `ROSCLAW_MEMORY_SCOPE` as the Source plugin.
Run the following command as the history service. Its Unix group needs read
access to the receipt feed. Give it a SeekDB `SELECT` and `INSERT` role for
receipt facts through `ROSCLAW_SEEKDB_URL`. Set `ROSCLAW_POWERCONTEXT_TOKEN`
through the service's protected environment to a credential with
`scope.contributor` on the mapped PowerContext scope.

```sh
rosclaw db receipt-facts --follow \
  --feed "$RECEIPT_FEED" --feed-owner-uid "$DAEMON_UID" \
  --scope "$ROSCLAW_MEMORY_SCOPE" --outbox "$RECEIPT_OUTBOX" \
  --powercontext-socket "$PC_SOCKET" --powercontext-scope "$ROSCLAW_PC_SCOPE"
```

Enable PowerContext with a fresh private receipt outbox. Keep offline ledger
imports and SQL-only queues separate, including pending and quarantined
records. Replay from the beginning of the retained feed. SeekDB reconciles
duplicates using their immutable identity. The outbox retains the configured
scope and socket binding across restarts.
The PowerContext worker queues only exact locators from committed SQL facts.
It checks for an existing Source before retrying a lost acknowledgement and
records the position only after verifying the captured Source and its projection.
The writer creates a Source only after the exact lookup returns HTTP 404
with PowerContext's `source_not_found` error code. A missing scope, an
unknown route or an incomplete reply cannot trigger a write. After a
transport failure the worker repeats the lookup before attempting creation.
A compact creation response requires a read of the same Source at the same
position. A conflicting response fails even if a later read would match.
The `powercontext_outbox` counters
include retries and dead letters alongside the SQL outbox counters. The
resulting Source and the artifact revision are separate observations. Query
the artifact search or Prepared Context to confirm indexing. The generator
rejects missing receipts and conflicting Source references, content or lineage.
A matching existing artifact keeps its original revision.

The generator checks up to 50 Sources per invocation before opening the
artifact transaction. A missing receipt blocks that window. After an outage,
compare each expected action ID, evidence digest and Source reference with
the matching search result. PowerContext 1.6.2 can report
`family_not_supported` on its processing-status endpoint for this plugin.
Treat that response as unknown. An empty delivery queue alone cannot tell
you how many revisions are searchable.

### Recover an interrupted follower

Restart with the same arguments, credentials and private directory. Keep the
SQL queue, its receipt cursor, both destination bindings and the PowerContext
queue together. Each Source enqueue is checkpointed in the Source queue and
then in the SQL queue before SQL delivery is acknowledged. The follower
reconciles a single interrupted handoff on restart. A missing, replaced,
rolled-back or remapped Source queue can hide undelivered receipts and
blocks delivery. The handoff also binds both local file identities.

If the follower is stopped and at least one page is checkpointed, you can
stage subsequent pages offline using the same feed, UID, scope and outbox
with `--stage-only`. Omit the PowerContext options. Offline staging locks
and checks both queues, requires no network credentials and starts no
delivery worker. It does not assert that SeekDB or PowerContext received
any data. Resume the full command above to deliver the backlog. A new pair
without a saved feed position needs its original follower configuration
for the first page.

For a pre-handoff queue pair or a restore to new files, keep the old queues
for reconciliation. Check the retained feed covers the entire required
history, then replay it into a fresh private directory with both destinations
configured. Verify the SQL identities, Source positions and artifact
revisions before retiring the old files. If history is incomplete, recover
the original feed first. Replaying a feed never dispatches robot actions.

During an outage, inspect the SQL queue and the Source queue separately.

```sh
rosclaw db fact-outbox --outbox "$RECEIPT_OUTBOX"
rosclaw db fact-outbox --outbox "$RECEIPT_OUTBOX.powercontext"
```

The follower retries transport failures, timeouts, rate limits, HTTP 424 and
server errors with a delay capped at five minutes. It reconciles by exact
Source ID before posting again. A full Source queue leaves the SQL job
outstanding for reconciliation. A mismatched acknowledgement or HTTP 401,
403 or 422 quarantines that job. Correct the underlying access or data
problem before [requeuing a single verified fact](../../INSTALL.md#inspect-a-fact-queue).
A Source response establishes delivery only. An indexing error after that
point needs investigation in PowerContext's background processing logs.

## Publish a receipt locator explicitly

Send a receipt locator to `POST /v1/scopes/{scope_id}/sources` with
`source_type` set to `rosclaw.physical-receipt`. Supply `body_id`, `action_id`,
`evidence_domain` and the exact `digest_sha256` inside `content`. Get the
digest from the trusted `rosclaw memory action-receipt` command. PowerContext
checks the contributor's scope. The Source verifies the locator before
acknowledging it. A missing or incompatible receipt returns HTTP 422 and an
unavailable receipt store returns HTTP 424. Once the receipt-store connection
recovers, resubmit the same locator. The background worker checks the receipt
again before publishing a searchable revision.

Query `POST /v1/scopes/{scope_id}/artifacts/physical-memory/search` with the
action ID in `query`, optionally setting `filters.body_id` and
`filters.evidence_domain`. Prepared Context accepts the same filters in a
`physical-memory` section. Both return revision-bound historical evidence.
Expand the original receipt through `rosclaw memory action-receipt` using the
printed identity in a trusted operator environment. Dispatch and authority
stay with `rosclawd`.

## Recall a previous result from a prompt

For a host that supports PowerContext prompt recall, opt in with a
`context_assembly` section like this one. Replace the example body, domain,
capability and literal aliases with the identifiers for your deployment.

```json
{
  "sections": [
    {
      "family": "physical-memory",
      "limit": 1,
      "search": {
        "history": {
          "body_id": "sled",
          "evidence_domain": "SHADOW",
          "capability_id": "lab.slide",
          "terms": ["slide", "滑动"]
        }
      }
    }
  ]
}
```

PowerContext 1.6.2's prompt lifecycle first resolves its scope. With access
enforcement, this operation requires `server.observe` even with an explicit
scope. The scoped search also needs read access. Use a separately provisioned
hook identity where that visibility is appropriate. The direct viewer
procedure above works without scope resolution.

After a restart, [verify prepared history](../../INSTALL.md#verify-a-powercontext-deployment-after-a-restart)
with the scoped viewer before routing prompts. The optional
`--prepared-context` check uses the configured scope directly. It tests
the returned passage and selection receipt independently of the host's
binding permission. A successful check is specific to that historical fact.
It cannot authorize a live action.

This section recognizes a bounded set of questions such as “What was the
result of the last slide?” or “上次滑动的结果如何？”. It returns at most
one result. An unrelated prompt, a negation, a live command, or a request
naming another body supplies no history. The selector is a retrieval hint.
PowerContext membership and the server's physical collection binding
control access.

The reader checks the newest matching SeekDB episode against its exact
receipt. A tie, missing fact, changed evidence, unindexed revision or
withdrawn artifact produces no passage. It never substitutes an older
success. The passage identifies the direct Source and evidence digest.
A historical outcome provides no authority to repeat the action. For
specific actions, continue to use exact ID lookup without the history profile.

## Review a ContactPush simulation lesson

Export a local draft from the current signed SimForge release. Use the registry
ID from the independently reviewed release request and the matching promotion
and public holdout aggregate used for that release.

```sh
rosclaw simforge release \
  --registry "$REGISTRY" --reviewer-public-key "$REVIEWER_PUBLIC_KEY" \
  --holdout-public-key "$HOLDOUT_PUBLIC_KEY" --stress-public-key "$STRESS_PUBLIC_KEY" \
  export-lesson --registry-id "$REGISTRY_ID" --pc-scope "$REVIEW_SCOPE" \
  --promotion "$PROMOTION_JSON" --holdout "$SIGNED_HOLDOUT_JSON" > contact-push-lesson.json
```

The export contains the exact simulation body, signed release receipt,
promotion and holdout digests, and paired outcome aggregates. It writes JSON
to standard output and requires only local files. A reviewer can check the
evidence and decide whether to submit it to a PowerContext Scope.

For submission, send the `source` object to PowerContext 1.6.2's
`POST /v1/sources/content` as an authorized contributor. Use the returned
`source` reference in the draft's `experience.source_refs` and submit the
`experience` object to `POST /v1/experience/propose`. This creates a pending
Experience Candidate for PowerContext review. ROSClaw's independent simulation
release approval remains the authority for the active ContactPush version.
