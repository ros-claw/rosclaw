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
