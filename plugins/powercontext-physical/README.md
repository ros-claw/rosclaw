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

Publish a receipt locator to `POST /v1/scopes/{scope_id}/sources` with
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
