# ROSClaw physical memory for PowerContext

These optional plugins project ROSClaw's historical action receipts into
PowerContext 1.6.2. The `physical-memory` family supports exact action ID
lookup in generic search and Prepared Context. Each revision cites the
original Source and the digest of the underlying SeekDB receipt.

1. Install a matching ROSClaw Core wheel into the PowerContext server's Python
   environment. Start PowerContext with access enforcement enabled.
2. Create a PowerContext Scope whose members are allowed to see the selected
   ROSClaw receipt collection. In the server environment, locate both bundled
   declarations with `rosclaw memory powercontext-plugins`. For a dedicated
   plugin directory, use the absolute path printed by that command as
   `POWERCONTEXT_SERVER_PLUGINS_DIR`. If the server already loads other
   plugins, copy only `rosclaw-physical-source` and `rosclaw-physical-memory`
   from that path into its managed plugin directory. Check the loaded plugin
   digests after upgrades. The command does not install or start PowerContext.
3. Set `ROSCLAW_PC_SCOPE` to that PowerContext Scope ID and
   `ROSCLAW_MEMORY_SCOPE` to the ROSClaw scope in SeekDB. Set
   `ROSCLAW_MEMORY_SEEKDB_URL` in the protected server environment. Give the
   connector a SELECT-only account on the authorized receipt collection.
4. Check both plugins in `GET /v1/plugins`. Deploy a new Scope if the
   authorized audience or mapped receipt collection changes.
   Give PowerContext's background processing principal contribution access to
   the mapped Scope so it can create the searchable artifact revision.

## Receipt visibility and review

Search and Prepared Context use only current, active receipt revisions.
The plugin checks the physical scope, canonical ID, exact receipt fields
and single direct Source. It excludes replacements, merged records and
derived artifacts. PowerContext 1.6.2 filters the current revision before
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
   Never copy unrelated scopes into a less privileged deployment.
4. Verify the files against hashes retained outside the bundle. Provision a
   new SeekDB target and restore the physical facts. Run PowerContext
   `server db-migrate` on the new server, install the matching plugin
   declarations and run `archive restore --dry-run` before `archive restore
   --yes`. Check the bundle ID, totals and projection readiness. Restore
   any private data offline to its matching schema with a separate role.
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

Use a new private outbox when enabling PowerContext for a feed that was
already drained. Its checkpoint starts at the beginning of the available
feed. SeekDB reconciles duplicates using their immutable identity. The
outbox retains the configured scope and socket binding across restarts.
The PowerContext worker queues only exact locators from committed SQL facts.
It checks for an existing Source before retrying a lost acknowledgement and
records its returned position on delivery. The `powercontext_outbox` counters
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
queue together. A missing queue next to a saved cursor can hide undelivered
receipts. Restore the complete set or replay the retained feed into a new
private directory. Check that the feed still contains the required history.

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
