# LongMemEval-S session retrieval

Measure the lexical retrieval component on the [cleaned LongMemEval-S data](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f). See Wu et al., [LongMemEval](https://github.com/xiaowu0162/LongMemEval/tree/9e0b455f4ef0e2ab8f2e582289761153549043fc) (ICLR 2025). The public questions were used during development. Report results as regression measurements. This run does not test answer generation, physical grounding, PowerContext, vector search, or the MCP interface.

## Run

Install the checkout with the dev extra. For the reference run we used NumPy 2.4.6 and rank-bm25 0.2.2. NumPy versions can affect tie ordering. Use a fresh output path.

```bash
curl -fL https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json -o /tmp/longmemeval_s_cleaned.json
python -m benchmarks.memory.longmemeval /tmp/longmemeval_s_cleaned.json /tmp/results.jsonl
```

The runner checks the input SHA-256 and stores only question IDs, types, counts, exclusions, positional rankings, metrics and error classes. Keep the dataset outside the repository. Each question uses a fresh in-memory source store. The ROSClaw arm invokes the production retrieval facade. Both rankers receive only the question and concatenated user messages for each session in original order. ROSClaw uses anonymous positional IDs, equal event times and uniform metadata. The BM25 arm follows the upstream flat session baseline with literal space splitting.

## Interpretation

Follow the [session evaluation code](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/retrieval/run_retrieval.py). Retain all 500 questions in JSONL. Exclude the 30 abstention questions and 51 without positive user-turn labels from retrieval averages. Reclassify answer sessions without a positive user turn as distractors. Retain duplicate session IDs at their original positions and use the upstream set semantics for recall. A failed eligible query contributes zero and the process exits nonzero.

For k in 1, 3, 5 and 10, any@k counts questions where at least one evidence session is retrieved. all@k requires every evidence session. The [upstream nDCG](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/retrieval/eval_utils.py) gives equal weight to the first two ranks. Compare per-question regressions and run the separate robot retrieval suite before accepting a ranking change. Run the scorer tests without a download using `python -m pytest tests/benchmarks/test_longmemeval.py`.

## Full dialogue and distinct sessions

This separate protocol follows [TopoDB's published retrieval harness](https://github.com/TopoDB/TopoDB/tree/303a9dbac264f1e790f9f88e80582a89b26e96dd/benchmarks/longmemeval).
It uses the **original** LongMemEval-S file, both roles and the supplied answer
session IDs. It excludes 30 abstentions and grades 470 questions. Do not mix
these scores with the 419-question user-only evaluation above.

Run from the checkout with an installed ROSClaw package and fresh output paths.

```bash
curl -fL https://huggingface.co/datasets/xiaowu0162/longmemeval/resolve/2ec2a557f339b6c0369619b1ed5793734cc87533/longmemeval_s -o /tmp/lme-original.json
python -m benchmarks.memory.distinct_sessions /tmp/lme-original.json session /tmp/session.jsonl
python -m benchmarks.memory.distinct_sessions /tmp/lme-original.json turn /tmp/turn.jsonl
```

Each query uses a fresh source store. Only the question and role-prefixed
texts reach the lexical ranker. Rank up to 100 records, deduplicate session
IDs in first-hit order and score the first k distinct sessions. Recall is the
fraction of questions with any hit. Coverage averages the fraction of gold
sessions found per question. Neither measures answer accuracy. The two runs
measure the same ROSClaw lexical path, without embedding models or SeekDB.

## Multi-granularity replay

After generating both positional files above, run the following command.
Use the same checkout for both rankings. Each file must be complete and in
dataset order. New files carry the granularity. Legacy files lack this field,
so the caller must check their order.

```bash
python -m benchmarks.memory.fuse_sessions /tmp/lme-original.json /tmp/session.jsonl /tmp/turn.jsonl /tmp/fused.jsonl
```

The offline comparison gives each distinct session one reciprocal-rank vote
per channel (constant 60). Ties retain first encounter order, session channel
first. Saved scores and answer labels do not participate in fusion. Fused
positions refer to the first occurrence of each session. Compare against
each input separately, including top-one regressions.

The source lexical scorer uses term coverage for short observations. For
multi-term queries it blends in BM25-style frequency saturation from 32 to
128 body tokens at the lower median of the eligible source records. The
median also supplies the reference length. These are development heuristics.
Translations and title-only matches receive a single occurrence, with the
existing title bonus retained. Single-term queries and native index
shortlists skip this adjustment. The score breakdown exposes the blend as
`length_weight` (zero for the original coverage path).
