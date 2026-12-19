# ROSClaw physical memory for PowerContext

These optional plugins project ROSClaw's historical action receipts into
PowerContext 1.6.2. The `physical-memory` family supports exact action ID
lookup in generic search and Prepared Context. Each revision cites the
original Source and the digest of the underlying SeekDB receipt.

1. Install a matching ROSClaw Core wheel into the PowerContext server's Python
   environment. Start PowerContext with access enforcement enabled.
2. Create a PowerContext Scope whose members are allowed to see the selected
   ROSClaw receipt collection. Copy both plugin directories to the location
   configured in `POWERCONTEXT_SERVER_PLUGINS_DIR`.
3. Set `ROSCLAW_PC_SCOPE` to that PowerContext Scope ID and
   `ROSCLAW_MEMORY_SCOPE` to the ROSClaw scope in SeekDB. Set
   `ROSCLAW_MEMORY_SEEKDB_URL` in the protected server environment. Give the
   connector a SELECT-only account on the authorized receipt collection.
4. Check both plugins in `GET /v1/plugins`. Deploy a new Scope if the
   authorized audience or mapped receipt collection changes.
   Give PowerContext's background processing principal contribution access to
   the mapped Scope so it can create the searchable artifact revision.

## Verify an artifact as a viewer

Install `rosclaw[powercontext]` in the CLI or agent MCP environment. Configure
the same `ROSCLAW_MEMORY_SCOPE` and read-only `ROSCLAW_MEMORY_SEEKDB_URL` as
above. Set `ROSCLAW_PC_SOCKET` to the absolute path of the local PowerContext
Unix socket and `ROSCLAW_PC_SCOPE` to the mapped scope ID. Provide a separate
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
client checks the artifact content, source lineage, stable ID and revision
format. The returned link identifies the current matching projection. It
does not grant authority or attest to live conditions. Missing, ambiguous,
mismatched and timed-out results leave the SQL evidence available and give
a reason in `omissions.powercontext`. If space is tight the optional
`selected_experts` and `expert_status` summaries may be omitted.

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
