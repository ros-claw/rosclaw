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
