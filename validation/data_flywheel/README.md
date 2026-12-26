# Data Flywheel Live Acceptance (DF-20)

This harness uses mock practice episodes to exercise projection, retrieval,
lineage and selective memory use. The report identifies the retrieval backend.

## Storage and test profiles

| Profile | Practice and projection | Intervention benchmark |
|---|---|---|
| CI default | Disposable SeekDB Server, SQL source and ACTIVE native retrieval | Separate embedded SeekDB collection |
| Offline smoke | In-memory structured test store with optional embedded retrieval | Deterministic in-memory double |

The CI loop checks a typed link to the source episode for every active memory.
It also checks that each listed source ID has an evidence row for that same memory.
This verifies the recorded links. It cannot establish the truth of a sensor reading.

## Layout

```
validation/data_flywheel/
├── README.md                  ← this file
├── configs/offline_fixture.yaml
├── fixtures/                  ← reserved for future labeled corpora
├── scripts/
│   ├── run_live_acceptance.py ← the runner (loop + metrics + hurt gate)
│   └── soak.sh                ← 1000 / 10,000 / 7×24 soak tiers
├── reports/                   ← acceptance JSON lands here
└── tests/                     ← CI-safe smoke tests
```

## CI small loop (§28) with 50 episodes

Start a disposable SeekDB Server on loopback (default port 2881) and prepare
the pinned MiniLM assets. The default run creates a randomly named SQL
database and a matching index database on that server. It checks their
active ID sets and rejects results from another collection. The four
queries check the serving path and provenance, not semantic precision.
Use `--memory-fixture` for the offline smoke test only.

```bash
python validation/data_flywheel/scripts/run_live_acceptance.py \
  --episodes 50 --hurt-gate --real-seekdb \
  --workdir /tmp/data_flywheel_live \
  --report validation/data_flywheel/reports/live_acceptance.json
```

Drives mock practice episodes through fact ingest → memory distill →
projection → retrieval → How lookup → insight → evolution → lineage,
and asserts the §28 completion set plus: zero duplicates on replay,
bad-evidence-write rate ≈ 0, proposal lineage reaching insight+memory,
final projection lag 0, and four queries served from the ACTIVE index.

## Memory Hurt Gate (§31)

`--hurt-gate` runs five lanes over the regime fixture corpus
in `benchmarks/memory/regime`. CI adds `--real-seekdb` to build and activate
a separate `hurt_gate` collection in the embedded engine. Use a disposable
work directory. Engine errors and a fallback from the expected collection
fail the run. Only `--memory-fixture --hurt-gate` selects the in-memory benchmark fixture.
Both modes use deterministic eight-dimensional benchmark vectors, fixture
labels, a lexical reranker and the RH56 choreography contract. Neither measures embedding model
quality or authorizes hardware execution.

| Lane | Policy |
|------|--------|
| No Memory | always abstain (baseline) |
| Keyword | lexical top-1, always applied |
| Vector | embedding-cosine top-1, always applied (fake 8-dim provider) |
| Hybrid | production facade top-1, always applied |
| Hybrid + Body/Regime | selective intervention pipeline with separate suggestion scoring |

The five lanes use the original 108 prompts. The scoring key is
`applicable_validated`, including when that list is empty. An observed-only
record cannot justify applying a recovery. The separate
[regime benchmark](../../benchmarks/memory/regime/README.md) also tests
injected fault observations. These never enter the five-lane score.

The fixed 108-query corpus is checked against the same reviewed digest as
the regime benchmark. `hurt_gate.query_set_sha256` covers full prompts,
contexts and labels sorted by query ID. A substitution or label swap fails
even when the number of records is unchanged.

The fixed corpus must exercise at least one APPLY decision. Hybrid + Body/Regime
must keep memory hurt at or below 5%, record zero unsafe interventions and
match or exceed the No Memory success rate. Inspect `hurt_gate.decisions`
for the count of each actual decision, including abstentions. An empty
corpus or an all-abstain run fails even when its hurt rate is zero.

Check `hurt_gate.tokenizer` against the regime report's `stack.tokenizer`
before comparing candidate order. The optional jieba segmenter can change
the lexical reranker's output even when decision counts agree.

Both runners use the recorded temperature and session duration when present.
Each row of `hurt_gate.selections` records the query ID, decision, selected
memory ID and suggestion check. Only APPLY affects the applied count.
Every SUGGEST must cite a validated applicable memory for that query.
A missing, contraindicated or unrelated citation fails `gate.suggestions_ok`
and the whole run. `suggest_misses` lists the affected queries and
`suggest_precision` is null when there are no suggestions. This check
does not measure operator adoption, device outcomes or historical Gate C.

## §30 metrics recorded

`structured_write` p50/95/99, `retrieval.query` p50/95/99,
`projection.max_projection_lag` + catchup times + final lag,
`memory` candidate/store/merge/ignore/quarantine/duplicate/untraceable
rates, `retrieval` fallback/abstention rates + cross-body stats via the
hurt gate lanes, `data_quality.bad_evidence_write_rate`.

The server loop builds the first ACTIVE collection from SQL, then syncs
subsequent batches. Check `live_loop.active_index.matches_source` and
`live_loop.retrieval.fallback_rate` separately from the embedded hurt gate.

## Soak (§29) — real machines, not CI

```bash
validation/data_flywheel/scripts/soak.sh 1000      # 1000 episodes
validation/data_flywheel/scripts/soak.sh 10000     # 10,000 episodes
validation/data_flywheel/scripts/soak.sh 7x24      # time-bounded loop
```
