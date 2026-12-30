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

## Check individual costs before interpreting group savings

For each complete comparison, `task_costs.by_task` reports candidate minus
baseline in tokens and milliseconds, including retries on both sides. Positive
values identify increases. Inspect `slower` and `more_tokens` even when the
group totals fall. The two lists can contain different tasks.

`no_increase` is true only if both arms succeeded on every task and neither
cost rose on any task. It is null if either arm has a failure. Missing trials
still suppress the whole comparison. These are observed differences in one
paired run. Timing noise can affect the lists. The report makes no automatic
promotion decision.

## Observing when the on-demand policy took effect

For a new H6 versus H5 timing study, freeze `require_timelines: true` in
the plan before allocating tasks. Include a `timeline` on every attempt
in these two arms only. The independent scorer binds it in the existing
outcome receipt. A legacy plan without this field remains readable and
yields `untraced` for single-attempt pairs. Do not impute steps from scores.

Record the following observations in order, from the same event stream as
the attempt trace. Freeze the normalization rules in the judge revision.
Remove incidental IDs and wall-clock times. Retain the exact task inputs,
evidence versions, parameters, tool results, remaining limits and failures
that can change the next decision.

1. Number each `step` from 1 and record the pre-decision `state_digest`.
2. Record `advice_digest` for the recommendation visible to the actor, or
   null if no recommendation arrived.
3. Record `action_digest` for the actual operation or terminal answer.
   List the ordered component `calls` in that operation, with repetitions.
   Their concatenation must match the attempt. Only the last interrupted
   step can have no action. An attempt that never began can have no steps.
4. In H6 mark `on_demand_before` as `advice` or `action` exactly when the
   policy ran before that event. Otherwise record null. A configured flag,
   a planned call and a later successful result do not establish that it ran.
   H5 always records null.

The group report keeps unconditional success, safety, token and latency
comparisons. Its separate `on_demand_timing` diagnostic lists each task
and the first observed differences. A different state at the intervention
step already counts as an earlier difference. A different suggestion at
that step also counts if the policy ran only before the action. Earlier
differences, unmatched steps, untraced pairs, retries, missing arms and
runs without an intervention are reported separately. A missing arm has
no score difference and contributes no tie.

For matching histories, `matched_advice` stratifies the first application
by identical, changed, introduced, withheld or absent recommendations.
It counts changed and missing outputs separately. Cost deltas cover the
whole pair, H6 minus H5. Component invocations measure SDK, knowledge and
memory traffic. They cannot establish the number of model requests.
These are descriptive subgroups. A matching prefix alone cannot establish
causality, and favorable subsets cannot qualify a release.
