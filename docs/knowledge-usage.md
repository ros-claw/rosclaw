# Knowledge usage in 1.5

A public EventBus notification cannot prove adoption. The runtime observes
presentations through its own KnowledgeFacade and never turns a critic
judgment into feedback. Ordinary reference_pack calls still return the same
pack. The public creation event now carries the item count only. Feedback
events identify the receiving service through their topic and report the
verdict and acknowledgement status. Consumers must stop relying on public
unit identifiers or using a pack ID to join separate attempts.

## Host integration

1. Attach one KnowledgeUsageTracker to the facade with subscribe(). Runtime
   does this when v2 knowledge is enabled. Keep the default send_feedback=False
   for observation. Never run knowledge I/O on a control or stop callback.
2. A trusted host calls tracked_reference_pack with opaque scope, attempt
   and role identifiers. Keep the returned UsageRef inside the host. A missing
   handle leaves the pack available for reading only. Each call creates a new
   presentation, including repeated reads of the same pack.
3. Supply usage=ref to advise only for a related request. Recommendations
   record advised. Call tracker.adopt(ref, episode=episode_id, units=ids)
   once with exactly the adopted subset. Do not infer adoption from a suggestion.
4. Resolve the episode and the distinct receipt ID from the host audit trail.
   Call tracker.settle(ref, episode=episode_id, receipt=receipt_id, success=ok).
   The host owns this mapping. A successful task alone leaves contribution
   unknown. A trusted verifier callback receives the handle, episode, receipt
   and unit. It must independently validate the contribution and return the
   SHA-256 of its evidence or None. A digest alone cannot establish trust.
5. Enable send_feedback=True only for an integration with those bindings.
   Delivery uses How. A failed acknowledgement leaves a frozen payload for
   explicit tracker.retry(ref) within the same process and TTL. Inspect stats
   for ledger_failed, read_failed, send_failed, created, duplicate and expiry.
   A missing ledger means in-process tracking only. A configured ledger
   must acknowledge each transition before the tracker accepts it. There
   is no durable delivery guarantee across process loss.

Call cancel(ref) on withdrawal. Unsubscribe to clear pending uses and return
to plain reads. Cancellation cannot retract a request already in transit.
An unavailable or changed source cannot authorize new feedback. Re-reading a
pack only detects changes exposed by the provider. The host must invalidate
uses when upstream permissions or sources change outside that API.

The data usage report excludes placeholder units, legacy unbound rows and
observations without an attempt. Historical rows remain intact. Each report
summarizes units across the selected store. Keep tenant boundaries at the store.
No feedback grants execution rights or changes active policy.

## Feedback identity

New reports use a versioned, ordered JSON array to derive the feedback ID.
It binds the usage reference, context hash, pack, unit, advice, receipt,
practice, origin and verdict. Identifiers may contain colons. A timestamp or
explanation change alone gives no extra credit. The wire schema stays at v1.

Retry a pending report using its original payload and ID. In particular,
do not regenerate an old manual report after upgrading. Earlier clients used
a different ID formula, so the receiver could count a regenerated report
again. Historical receipts and feedback IDs stay unchanged.

## Advice citations

Each recommendation and each accepted or rejected explanation decision
stands on its own. For every named unit, cite at least one reference from
an item containing that unit. Every citation must support a named unit.
One reference can cover several units when the pack links it to all of
them. Citations on another recommendation cannot supply missing support.

A cited evidence ID must resolve to one identical reference throughout the
pack, including its snapshot, location, content hash and excerpt. Advice
supplies full references and explanations supply IDs. A V2 recommendation
may still omit references for one known unit or make a general suggestion
without naming a unit. A multi-unit claim needs explicit citations.

A used decision must be accepted and cannot be marked incompatible.
A rejected decision must have its accepted flag cleared. One unit cannot
appear on both sides of the same explanation. These checks also apply to
saved explanations. A recommendation cannot rely on a rejected unit,
although an explicit abstention may cite one to explain why. An abstaining
bundle may ask for more checks but cannot recommend configuring or
implementing a change. Such checks earn no advice credit.

If any claim fails, the facade withholds the entire response and records
no advised units. The agent tool returns `unavailable`.

The facade starts watching for conflicting source observations before it
calls How. A later reissue cannot validate a response that crossed a known
withdrawal, including when reading a saved explanation.

Supplying `usage=ref` also requires a live handle for the returned pack
and a successful check of all its required sources. The facade withholds
scoped advice when that check fails or the ledger cannot confirm a write.
A transient read failure allows retry with the original handle. An exact
replay of a recorded recommendation produces no extra ledger rows. A
different request or changed advice needs a new presentation. The tracker
keeps a private digest of the request and response, excluding the generation
time, cache flag and age. Unscoped reads never create attribution.

## What the usage report counts

For each usage ID and exact unit ID, the report reconstructs presentation,
optional advice, adoption, outcome and contribution. It counts repeated
observations of the same transition once. The task, pack and scope trace
must agree. Adoption supplies the episode, and the outcome supplies a
distinct receipt. A conflicting observation prevents credit for that stage
and its dependents. An outcome can remain valid even when a contribution
cannot be verified.

A trusted verifier supplies a digest for each unit it can substantiate.
The ledger writes that digest to `evidence_sha256` on the contribution row,
even with feedback disabled. Its event ID includes a checksum over the
digest and attribution fields to detect accidental substitutions. The host
retains the original evidence and controls writes. The checksum establishes
neither the identity of the verifier nor the truth of the evidence.

Run `rosclaw data usage --unit UNIT --json` for the selected store.
The report fails on a read error or a result over 500,000 rows. Restrict
the query to one unit when the entire store would exceed that limit.
No match returns an empty object. Internally, observation-only callers can
use `aggregate(strict=True)` to surface storage failures.

Provision the target schema before upgrading writers. The new nullable
column is included in domain dump v5. Restore accepts v2 through v4 with
the field absent. Older outcomes can still count when all the bindings
are present. Historical claims without evidence receive no verified credit.
Restoring an older dump over newly added provenance fails the parity check.
For rollback, keep the original backup paired with its prior reader.
An older binary cannot read a v5 dump.

## Ledger failures

The tracker commits all units of one presentation, recommendation or
adoption together. At settlement, the outcome and contribution of every
adopted unit share one transaction. A failed insert rolls back that stage.
If the commit reply is lost, the rows may already exist. The tracker counts
one `ledger_failed` per unconfirmed transition, closes only that attempt
and sends no feedback for it. A failed presentation still returns the pack
for reading without a usage handle. Keep earlier stages for audit. Reconcile
against the original usage ID and receipt before attributing any outcome.
Never replay uncertain ledger writes as a new attempt.

## Required sources

For a conclusion that depends on several reference packs, the trusted host
can pass `required_packs=(manual, correction)` to `tracked_reference_pack`.
Resolve those packs in the same authorized scope. Include all required
sources even if they have left the recent-reference display. The tracker
retains their IDs and digests. Only units from the primary pack are eligible
for adoption. Track a supporting pack separately to attribute its units.

The dependency set ignores repeated identical packs and citation ordering.
A conflicting revision under one ID, an empty pack, truncation, or stale
input prevents a usage handle. Changes in scope, assumptions, warnings,
source revisions or content invalidate the affected use. The optional
private `dependency_issue(ref, pack_id, reason)` callback identifies the
first failed read or changed dependency. Keep this information off the bus.

Before adoption, settlement, each feedback item and final confirmation, the tracker
reads distinct packs in ID order and revisits the earlier IDs in reverse.
For example, if a provider withdraws A while serving B, the final read of A
can detect the withdrawal even without a notification. This costs at most
2N − 1 reads for N required packs including the primary. A single pack
still takes one read. The candidate review harness uses the same ordering.
The recent-reference view likewise revisits earlier packs in reverse
display order, within its original time budget. Withdrawal or revision
removes that pack and its metadata. A read error or timeout hides the
entire result. This bounded view never defines a task's dependencies.
Scoped advice relies on the original presentation. Rechecking a long
dependency list does not require renewing its display after recording.
An external change after an ID's final read, or a change reverted between
reads, can go undetected. Only the provider can enforce an atomic snapshot.

A read exception stops the operation and permits
an explicit retry while the handle is live. A missing pack invalidates the
handle even if the provider maps an outage to absence. Reads across services
are sequential. The host must still handle concurrent withdrawal. A later
failure cannot undo earlier deliveries or erase historical observations.

## Recovery at the service boundary

A reference read that returns HTTP 401, 403, 404, 409 or 410 ends all prior
uses of that source in the same facade, including uses that depend on it as
support. A changed source invalidates uses pinned to a different digest.
This also applies when the workspace or the advice reader observed the
change. A stale replica returning the old text cannot revive those uses.
A late read cannot revoke a presentation opened after that read began.
A response that was in flight across an observed conflict is unavailable
even if the same text has since been reissued. The workspace tracks the
latest digest and prior change for up to 50 sources by default. If the
required history has rolled out, repeat the lookup with a fresh request.
This check covers responses received by this facade. It cannot detect
changes that no local reader has observed.

A rejected feedback write with one of those status codes ends only the
individual use. A write conflict alone does not establish that the source
was withdrawn. A host may rebuild an authorized scope, recheck every source
and record a new adoption. Never transfer the previous adoption, proof or
feedback to the new handle. The tracker operates within one process and
cannot recall a write that the receiver has already stored.

On a temporary read failure (including 429 or 503), the open-reference
tool returns `unavailable`. The tracker keeps the handle within its original
lifetime. Repeat the interrupted host operation with the same identity.
If delivery already started, use `retry(ref)`. The tracker stops at the
first unconfirmed write and retains that item and the unsent remainder.
An explicit retry rechecks the sources and sends the original feedback ID
and payload. Both transports require a boolean acknowledgement. Only a
receiver that deduplicates that ID can prevent a second write after ACK loss.

A final acknowledgement confirms receipt by the service. The tracker
checks dependencies again before reporting success. If that read times
out, `retry(ref)` repeats the source checks without resending acknowledged
items. Withdrawal closes the handle even if the receiver saved a write.
These checks do not undo prior writes or change physical action status.
