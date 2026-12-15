# Data Flywheel Live Acceptance (DF-20)

This harness uses mock practice episodes to exercise projection, retrieval,
lineage and selective memory use. The report identifies the retrieval backend.

## Deployment modes (§27.1)

| Mode | Shape | Use |
|------|-------|-----|
| A — edge (CI-required) | SQLite Structured Store + SeekDB Embedded Retrieval | DGX Spark / Jetson / single robot |
| B — server | SeekDB SQL Structured Store + SeekDB Native Retrieval | fleet / lab / central experience pool |

CI runs **Mode A embedded only** (§27.2); Mode B belongs to
integration/deployment environments.

## Layout

```
validation/data_flywheel/
├── README.md                  ← this file
├── configs/mode_a_embedded.yaml
├── fixtures/                  ← reserved for future labeled corpora
├── scripts/
│   ├── run_live_acceptance.py ← the runner (loop + metrics + hurt gate)
│   └── soak.sh                ← 1000 / 10,000 / 7×24 soak tiers
├── reports/                   ← acceptance JSON lands here
└── tests/                     ← CI-safe smoke tests
```

## CI small loop (§28): 50 episodes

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
final projection lag 0 (when the embedded engine is available).

## Memory Hurt Gate (§31)

`--hurt-gate` runs five lanes over the regime fixture corpus
in `benchmarks/memory/regime`. CI adds `--real-seekdb` to build and activate
a separate `hurt_gate` collection in the embedded engine. Use a disposable
work directory. Engine errors and a fallback from the expected collection
fail the run. Omitting this option selects an in-memory retrieval fixture.
Both modes use deterministic eight-dimensional benchmark vectors, fixture
labels and the RH56 choreography contract. Neither measures embedding model
quality or authorizes hardware execution.

| Lane | Policy |
|------|--------|
| No Memory | always abstain (baseline) |
| Keyword | lexical top-1, always applied |
| Vector | embedding-cosine top-1, always applied (fake 8-dim provider) |
| Hybrid | production facade top-1, always applied |
| Hybrid + Body/Regime | selective intervention pipeline (APPLY/ABSTAIN) |

The fixed corpus must exercise at least one APPLY decision. Hybrid + Body/Regime
must keep memory hurt at or below 5%, record zero unsafe interventions and
match or exceed the No Memory success rate. Inspect `hurt_gate.decisions`
for the count of each actual decision, including abstentions. An empty
corpus or an all-abstain run fails even when its hurt rate is zero.

## §30 metrics recorded

`structured_write` p50/95/99, `retrieval.query` p50/95/99,
`projection.max_projection_lag` + catchup times + final lag,
`memory` candidate/store/merge/ignore/quarantine/duplicate/untraceable
rates, `retrieval` fallback/abstention rates + cross-body stats via the
hurt gate lanes, `data_quality.bad_evidence_write_rate`.

The episode loop writes raw `memory_items` without an ACTIVE pointer.
Its sample queries can use the SQLite lexical fallback. Check
`live_loop.retrieval.fallback_rate` separately from the versioned collection
used by the hurt gate.

## Soak (§29) — real machines, not CI

```bash
validation/data_flywheel/scripts/soak.sh 1000      # 1000 episodes
validation/data_flywheel/scripts/soak.sh 10000     # 10,000 episodes
validation/data_flywheel/scripts/soak.sh 7x24      # time-bounded loop
```
