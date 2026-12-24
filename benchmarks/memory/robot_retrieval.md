# Checking robot memory retrieval

Run `python benchmarks/memory/run_benchmark.py` with the SeekDB extra installed.
Set `ROSCLAW_BENCHMARK_REPORT` to a fresh file to retain each comparison.
Use the same evaluator for both revisions. The run uses a disposable embedded
database and fails if any hybrid query falls back.

The 100 synthetic queries include 95 with annotated evidence and five decoys.
Use `answerable_hit@5` for the fraction of positive queries with at least one
labeled result in the first five. Use `decoy_empty_rate` to measure abstention.
The historical `recall@k` key measures a binary hit per query, with credit on
a decoy only for an empty result. Older reports gave every decoy credit even
when it returned irrelevant memories. Report the two groups separately.
The labels are incomplete and some queries repeat. These are development
regressions, not independent estimates of real task success.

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
