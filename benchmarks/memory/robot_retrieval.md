# Checking robot memory retrieval

Run `python benchmarks/memory/run_benchmark.py` with the SeekDB extra installed.
Set `ROSCLAW_BENCHMARK_REPORT` to a fresh file to retain each comparison.
Use the same evaluator for both revisions. The run uses a disposable embedded
database and fails if any hybrid query falls back.

The report records `recency_reference`, the latest event timestamp in the
input corpus. All queries use that instant for recency scoring, including
the post-retirement checks. Live expiry and evidence rechecks still apply.
Earlier reports without this field used the run date, so rerun both
revisions before comparing scores. Equal scores can retain the order
returned by the search backend.

The 100 synthetic queries include 95 with annotated evidence and five decoys.
Use `answerable_hit@5` for the fraction of positive queries with at least one
labeled result in the first five. Use `answerable_label_recall@5` for the mean
fraction of distinct positive labels found in the first five per positive
query. This includes unreachable labels in the denominator. Some labels
are alternative answers. A task requiring several specific pieces of
evidence needs the separate `all_required` check. Use `decoy_empty_rate`
to measure abstention.
The historical `recall@k` key measures a binary hit per query, with credit on
a decoy only for an empty result. Older reports gave every decoy credit even
when it returned irrelevant memories. Report the two groups separately.
The labels are incomplete and some queries repeat. These are development
regressions, not independent estimates of real task success.

## Where the missing labels went

Each mode includes a separate `_coverage` audit of its saved rankings. Keep
the historical grades intact. Count each positive once per query. A scoped
query requires positive identification, including case and tenant, project,
site, robot, body, task, skill, outcome and allowed memory types when provided.
Report a missing owner as a scope violation. Inspect all returned IDs in the
first five for violations, including on decoys and unlabeled records.

For a positive query with G labeled items and R in scope, only min(5, R) can
fit in the first five. `original_label_ceiling` averages min(5, R) / G.
`reachable_label_recall` averages distinct in-scope hits / R. Across queries
`beyond_cutoff` counts the inevitable excess. `unfilled_reachable` counts
the remaining unused opportunities for positive labels. The `missing` map
lists every in-scope miss, including the unavoidable excess. A query with
zero reachable positives fails the fixture audit.

Some historical labels were taken from the first 15 records matching a
task or robot. Equally relevant documents can fall outside those labels.
Inspect individual misses and separately authored evidence cases before
changing ranking. Never tune for insertion order or relax scope to improve
the historical score.

## Index changes

The versioned collection indexes the observation followed by its title when
the title is missing from the observation. This retains bilingual identifiers
and fault codes without generating additional text. The indexed string is
shared by the embedding and full-text paths, incremental projection, and
build fingerprint. Original metadata is unchanged. For existing deployments,
build a fresh generation, verify and shadow-test it before activation. Keep
the previous collection available for rollback. Updating the Python package
alone does not backfill all historical records.

Compare first-stage candidate hits with final ranks before tuning fusion.
An absent candidate cannot be recovered by a reranker. For background see
[Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval)
and [An Analysis of Fusion Functions for Hybrid Retrieval](https://arxiv.org/abs/2210.11934).

## Optional lexical constraint

Use `--require-term-match` with `memory query --v2` or `memory explain --v2`
when each returned record must contain a query term or a known bilingual
alias in its title or document. SDK callers can set
`MemoryQuery(require_term_match=True)`. Blank queries retain metadata browsing.
Text that produces no tokens returns no results. A match does not establish
relevance, safety or authorization.

The benchmark compares the defaults with `keyword_term_match` and
`hybrid_term_match` on the same data and index. Check both positive hits and
decoy empty rates. Enforcing overlap can remove useful semantic matches, so
it remains opt-in. Five decoys are too few to calibrate general abstention.

For a recognized fault code, strict mode requires the complete code and
every literal device identifier named in the query to occur together in
one record's title and document (combined). Codes and devices are matched
case-insensitively at ASCII identifier boundaries. Named codes and devices
come from the robotics lexicon. Signed integers of one to four digits are
also treated as possible errno values. Use ordinary search for ranges,
negative measurements, alternatives, and semantic exploration. Co-occurrence
alone cannot establish causality or the current state of a device.

The separate `keyword_fault_pairs` and `hybrid_fault_pairs` sections hold
the device fixed and swap the fault code in four positive/negative pairs.
`positive_hits` counts finding the expected record anywhere in the results.
`positive_exact` requires that record alone. `negative_empty` counts empty
results for the absent code/device combinations. These cases share two
synthetic positive records. Keep them separate from the 100-query suite.

## Required evidence and revision controls

Each retrieval mode now saves its top ten IDs in a separate rankings map.
The original 100 questions have graded, sometimes alternative labels. For
69 questions the positive label set is larger than five. Keep those scores
separate from the eight fixed multi-record cases in the evidence sections.

The new cases name two or three specific records needed for a comparison.
Only the text and ordinary scope filters reach the retriever. At cutoff five,
`any_valid@5` measures at least one current required record, `all_required@5`
requires the entire set, and `coverage@5` averages the fraction found per
case. Repeated IDs earn credit once. The first valid rank is conditional on
a hit. Latency covers the whole query. Wrong-object and stale exposure rates
use all returned slots within the cutoff. An empty response contributes
no slots. Exposure measures what a user could read, not what they used.

In the three revision controls, grade 1 describes a historical reference.
Only the grade 2 ID counts towards `current_first`. The initial fixture
marks both versions active. The final phase retires the older rows in the
disposable source while leaving the embedded index unchanged. Returning
even one retired ID fails the run. These synthetic values are test data
and must never configure a controller.

For semantic memories, explicit temperature or electrical units provide a
ranking hint. Explicit historical notes receive less weight. Text cannot
change lifecycle state. Only source retirement removes the record from ordinary search.
The additional `*_filtered_evidence` arm combines strict lookup with
`safety_filter=True`. Explicit retirement notices are withheld from this
view even before the source status changes. `required_share@5` divides
distinct required hits per query by all returned slots, summed across
queries. The fixture carries inline references. SQL link integrity is
tested separately against a disposable server.
Strict lookup also distinguishes a bare negative errno from a negative
measurement with a recognized unit. It normalizes aliases such as ℃ and °C
while preserving magnitude spelling and unit case. No physical conversions
or range interpretation are performed.

Revision controls scope the three original prompts to semantic records for
the fixture task. Each must return all three old versions before retirement.
The standard 100-query arm retains its original filters. In a multi-device
comparison, literal device names boost failure records relative to generic
symptoms. This is a ranking signal and cannot guarantee complete coverage.

## Label coverage

Check `label_audit.out_of_scope` before interpreting any rank differences.
The frozen corpus includes 82 positive query–memory pairs outside the allowed
robot, body, task or memory type across 20 queries. The report lists their IDs
and retains the original labels for comparison. Do not broaden retrieval access
to match them. A duplicate ID, unmatched query, unknown memory, invalid grade
or positive query with no reachable evidence stops evaluation. Metadata
compatibility alone cannot establish relevance. Review the actual evidence
before attributing a lost hit to a retrieval regression.


## Failure-specific retrieval

The `*_intervention` arms use HOW retrieval without enabling the optional
term filter. Two positive controls and eleven negative controls include
the original five unrelated prompts, device and code substitutions, a
measurement, a generic failure and explicit English and Chinese denials.
Inspect each ranking and reason. `negative_empty` counts no returned
candidate. `negative_refused` also requires that legacy lookup is blocked.
A clean miss and a rejected candidate are distinct. An unavailable backend
fails the benchmark. These cases exercise retrieval, not execution.

Matching uses the configured identifiers and failure taxonomy. The denial
and historical markers are conservative text checks. They can withhold mixed
reports and miss unfamiliar phrasing. For example, a record saying "no
frames" may describe a real fault. A match alone cannot prove causality.
HOW requires reranking before automatic patch selection. An unavailable
required reranker leaves candidates inspectable and blocks automatic use.

## Frozen physical history (C24)

Use the separately retained C24 offline evidence directory and an installed
wheel with MCAP. No product database, model service or device is used.

    python -IB benchmarks/memory/physical_history.py \
      --corpus "$EVIDENCE/T10/c24-offline" --source-root "$EVIDENCE" \
      --output c24-replay.json

The runner verifies the frozen input manifest and the original installed
report by SHA-256. It scores the same 60 labels for the historical output, the
old fixture rows read verbatim by the current store, the explicitly pinned
archive, and synthetic rows with current identifiers and recording metadata.
Only the scorer for the synthetic arm translates identifiers. The files
under the input directory stay unchanged. The two damaged controls retain
their invalid digests. These fixture rows lack authenticated ledger provenance
and must never enter the production import path.

Inspect per-expert and per-group positive coverage, MRR, false hits on
negative queries, ordering, compatibility and the safety checks separately.
Eight additional diagnostic controls distinguish a fresh bound observation
from replay, diagnostics, invalid age, unknown or missing source, stale data
and binding loss. These controls are outside the 60-label denominator.
A missing original remains unverified even if a copy of its payload exists
inside the fixture. Exit 1 preserves the report for mismatches or incomplete
source checks. Exit 2 indicates an input or output error. The report never
qualifies a release.

### Reading a pre-ledger archive offline

A local Python caller can inspect an exact historical action or a single
recording window. Supply the SHA-256 from an independently checked inventory.
A digest from the same unchecked file would only identify its bytes.

```python
from rosclaw.contracts.physical_memory import PhysicalMemoryQuery
from rosclaw.memory.runtime_retrieval.archive import PhysicalArchive
from rosclaw.utils.files import read_regular_file

def read_failure(path, pinned_sha256, operator_scope, body_id, action_id):
    raw = read_regular_file(path.absolute(), max_bytes=2 * 1024 * 1024)
    archive = PhysicalArchive(raw, expected_sha256=pinned_sha256)
    query = PhysicalMemoryQuery(
        body_id=body_id, allowed_domains=["FIXTURE"], action_id=action_id,
        purpose="HISTORY",
    )
    return archive.retrieve(query, trusted_scope_id=operator_scope)
```

Input is a bounded JSON object of named legacy rows. The caller may offer an
explicit batch of entry names to reproduce a saved read. A repeated action in
the batch is ambiguous. A receipt may only describe FIXTURE, SHADOW or
SIMULATION. An UNKNOWN recording needs a corresponding Practice root and the
original MCAP bytes. Discovery, planning, live callbacks and PowerContext
lookups are unavailable. SQL validation never retries through the archive.
The file hash provides no proof of who recorded a row.

For a saved body comparison set `compare_current_body=True` and pass the
separately retained `snapshot` to `retrieve`. The response uses
`rosclaw.physical-archive-result.v1`. Its `current_body` is always null.
The original identity, row digest and archive reference stay with each hit.
A `snapshot_compatibility` match compares a declared body revision and
domain with the historical receipt. It gives no current observation or
permission to move. The strict benchmark keeps checking `compatibility`
against the original label even if the snapshot agrees.

## Direct symptom checks

The historical generator takes the first 15 failures on the requested robot
for some metadata queries, irrespective of the symptom. The old labels and
all original scores stay in the report. Each mode also includes a
`_direct_failures` audit on the same returned IDs. This diagnostic covers
all 12 occurrences of five specific failure templates, including repeated
questions. It matches the literal bilingual symptom in the fixture title
after removing only the robot or root-cause suffix. For the recent
overcurrent question the observation must be within 30 days of the frozen
reference. A high current reading or a spike alone does not establish that
a limit was exceeded.

Compare `found` with `possible` (sum of each query's capacity at the
cutoff) and with `required` (all matching query-record pairs). Each case
reports missing observations, the first direct hit and unsupported results.
An unsupported result may provide related context. The audit grants no
credit for it as direct evidence. This diagnostic was designed after
examining ranking changes and cannot serve as a blind holdout.

## Fault attribution in historical reports

A record can mention both CH340 and FTDI while reporting a different error
for each. A search for “CH340 EIO” may still return this record for manual
inspection. Failure reasoning and intervention with a literal device, code
or measurement abstain on reports containing multiple distinct device IDs.
Even a correct pair in such a report needs a separately bound observation.
The rule trades recall for fewer cross-device suggestions. Identifier
recognition is limited to the configured lexicon and model number syntax.

The legacy analogy reader requires the error description itself to support
the query. Tags still affect ranking and can disqualify a contradiction.
They cannot add a missing device, code or measurement to the observation.
