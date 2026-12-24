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
