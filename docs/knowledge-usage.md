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
   Settlement and ledger persistence are separate observations. There is no
   durable delivery guarantee across process loss.

Call cancel(ref) on withdrawal. Unsubscribe to clear pending uses and return
to plain reads. Cancellation cannot retract a request already in transit.
An unavailable or changed source cannot authorize new feedback. Re-reading a
pack only detects changes exposed by the provider. The host must invalidate
uses when upstream permissions or sources change outside that API.

The data usage report excludes placeholder units, legacy unbound rows and
observations without an attempt. Historical rows remain intact. Each report
summarizes units across the selected store. Keep tenant boundaries at the store.
No feedback grants execution rights or changes active policy.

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

Revalidation reads each distinct pack before adoption, settlement and each
outgoing feedback item. A read exception stops the operation and permits
an explicit retry while the handle is live. A missing pack invalidates the
handle even if the provider maps an outage to absence. Reads across services
are sequential. The host must still handle concurrent withdrawal. A later
failure cannot undo earlier deliveries or erase historical observations.

## Recovery at the service boundary

A missing, withdrawn or inaccessible reference (HTTP 404, 410, 401 or 403)
ends the affected use. A feedback write with any of those responses ends it
even when a read replica still returns the pack. A host may rebuild an
authorized scope, recheck every source and record a new adoption. Never
transfer the previous adoption, proof or feedback to the new handle.

On a temporary read failure (including 429 or 503), the open-reference
tool returns `unavailable`. The tracker keeps the handle within its original
lifetime. Repeat the interrupted host operation with the same identity.
If delivery already started, use `retry(ref)`. The tracker stops at the
first unconfirmed write and retains that item and the unsent remainder.
An explicit retry rechecks the sources and sends the original feedback ID
and payload. Both transports require a boolean acknowledgement. Only a
receiver that deduplicates that ID can prevent a second write after ACK loss.
