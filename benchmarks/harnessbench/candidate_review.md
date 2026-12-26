# Comparing two offline revisions

This development harness runs outside the Core wheel. It has no release,
feedback, action or file replacement API. The host owns the selection.

1. Freeze a context per comparison. Name the authorized scope, set of
   subjects, assumptions (including scenario and time role), effective
   checker version and required source pack IDs per check. Include all
   inputs that can affect the decision. Resolve all IDs in one authorized
   facade. Subject order and repeated references to the same pack do not
   change the binding. Repeated measurements need distinct identities.
   Reject duplicate subject IDs before converting rows into a map. When
   the decision depends on per-subject values, pass `subject_facts` as a
   tuple of pairs such as `(("left", {"calibration": "r3", "gain": 1}),)`.
   Supply one nonempty set of named scalar facts per subject. The host
   derives the current rows independently at review. Types matter, so
   integer 1, decimal 1.0, boolean true and text "1" bind differently.
   Omit the field only for checks that depend on identity alone. The
   checker still compares artifact content to the expected facts.
   The evidence budget is part of each source binding. Recheck both
   revisions when it changes, even if the visible excerpt stays the same.
   Cache age alone does not change the binding.
2. The trusted host runs `capture` on each artifact's exact bytes. Use a
   fixed checker with the declared digest and a host-enforced time budget.
   The checker must use only the provided packs and fixed context. A
   timeout is recorded as unverified. The host retains exceptions as
   failed attempts. The harness does not run code supplied by a candidate.
3. Save both records, artifacts, context and check failures. Keep the
   ordered pair of record digests separately in the host's audit trail.
   Never accept a candidate's own replacement for the trusted pair.
   Digests detect changes only relative to that external record.
4. Call `review` with the retained pair, the actual artifact bytes on
   readback, the current context, and a trusted clock in the same integer
   units as the half-open validity windows. Store the returned reason.
   A source failure identifies the first affected source and its dependent
   checks. Recheck both versions if a required source changes.

During each capture or review, the workspace tracks observations of the
required source IDs through the same facade. A withdrawal or replacement
during a later read invalidates the comparison even if the original bytes
return before the operation finishes. The check tracks its own digests
until the operation ends, including when the display drops an older entry.
Unrelated reads and repeated observations of unchanged content do not count
as changes. The provider must still report revisions and withdrawals. A
change that no reader sees cannot be detected by this local check.

A regression on any previously passing check disqualifies a revision even
when more checks pass overall. Missing, timed-out or unknown outcomes yield
`incomplete`. A partial repair lists the remaining failures. Contradictory
scores on identical bytes require investigation. The host can retain the
draft without replacing anything. Even a full repair is a comparison within
the supplied assumptions and checks. It does not attest operator approval,
physical safety, scorer isolation or concurrent changes outside the read API.

Run the synthetic controls with
`python -m pytest -q tests/benchmarks/test_candidate_review.py`.
