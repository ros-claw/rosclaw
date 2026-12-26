# Offline paired host evaluation for X23 and D12

Run from a development checkout. No model, hardware, network or action authority is required.
The coordinator freezes the allocation and its canonical digest **before** collection.
The scorer independently records a receipt for each outcome, including failed and interrupted trials.
Keep private files outside the checkout. Use the exact input schemas from this revision.

```sh
python -c 'import json; from benchmarks.harnessbench.paired import Plan, Outcome, Receipt; print(json.dumps([m.model_json_schema() for m in (Plan, Outcome, Receipt)], indent=2))'
python -m benchmarks.harnessbench.paired "$PLAN" "$OUTCOMES_JSONL" \
  --plan-digest "$FROZEN_DIGEST" --receipts "$SCORER_JSONL" > "$REPORT"
```

Use `rosclaw.contracts.common.fact_digest` on each parsed object for the plan
and outcome digests. Receipts carry the unique run ID and the outcome digest.
A plan contains one entry per task. Keep the same task input, seed, permitted tools,
source access, safety gates, model revision, host, judge and total token limit across arms.
Use immutable installation manifests for the seven distinct combo digests.

| Arm | Core commit | Ordered component flags |
| --- | --- | --- |
| H0 | null, direct SDK | empty |
| H1 | old_core | empty |
| H2 | candidate_core | empty |
| H3 | candidate_core | knowledge |
| H4 | candidate_core | memory |
| H5 | candidate_core | knowledge, memory |
| H6 | candidate_core | knowledge, memory, on_demand |

K01–K20 form the main cohort, K21–K28 the reference cohort and K29–K38
the variants. Give independent holdouts distinct keys and the holdout group.
Predeclare required evidence digests per input, using an empty list for tasks
without an evidence requirement. Include them in the scorer's task record only.
Keep the answer key hidden from the candidate.

Submit one outcome per task and arm. Number independent attempts from 1 and
retain every failure and cost. Each attempt includes a unique trace digest,
observed calls (including repetitions), returned evidence grouped by actual source,
and disjoint counters for prompt, completion, background generation, embedding,
reranking and reconstruction tokens. Record elapsed and indexing milliseconds
and tool output bytes separately. Unknown costs must stay unmeasured. Never fill
them with zeros. SDK evidence is permitted in all arms. Only the final attempt
can support the score, selected evidence and output. H6 may omit optional calls.
Every other enabled component must run on a successful final attempt.

A partial allocation emits missing keys and exits 2. Invalid inputs or mismatched
receipts raise an error. A complete allocation can still contain failures or
cover only a preflight. Check main_20, full_38 and each group's omissions, losses,
costs and violations. Wilson intervals and paired bootstrap estimates use tasks
as the sample unit. Savings are shown only for two fully successful cohorts.
The hashes check consistency only. Independent identities, raw trace replay,
comparable source access, time windows and release qualification require separate
verification. The evaluator always sets release_authorized to false.
