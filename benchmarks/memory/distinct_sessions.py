"""Full-dialogue LongMemEval-S retrieval. Do not mix with user-only results."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from benchmarks.memory.longmemeval import lexical

DIGEST = "08d8dad4be43ee2049a22ff5674eb86725d0ce5ff434cde2627e5e8e7e117894"


def evaluate(entry, mode, ranker=lexical):
    docs, ids = [], []
    for sid, turns in zip(entry["haystack_session_ids"], entry["haystack_sessions"], strict=True):
        texts = [f"{t['role']}: {t['content']}" for t in turns]
        if mode == "session":
            texts = ["\n".join(texts)]
        docs.extend(texts)
        ids.extend([sid] * len(texts))
    ranking = ranker(entry["question"], docs, limit=100)
    if len(set(ranking)) != len(ranking) or any(
        type(i) is not int or not 0 <= i < len(ids) for i in ranking
    ):
        raise ValueError("Invalid ranking")
    return score(entry, mode, ids, ranking)


def score(entry, mode, ids, ranking):
    sessions = list(dict.fromkeys(ids[i] for i in ranking))
    gold = set(entry["answer_session_ids"])
    scores = {}
    if "_abs" not in entry["question_id"]:
        if not gold or not gold.issubset(ids):
            raise ValueError("Missing evidence session")
        for k in (1, 3, 5, 10):
            hits = len(gold.intersection(sessions[:k]))
            scores[f"recall@{k}"] = int(hits > 0)
            scores[f"coverage@{k}"] = hits / len(gold)
    return {
        "id": entry["question_id"],
        "type": entry["question_type"],
        "mode": mode,
        "ranking": ranking,
        "scores": scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("mode", choices=["session", "turn"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.dataset.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            parser.error("Expected pinned original LongMemEval-S")
        f.seek(0)
        entries = json.load(f)
    scores = []
    with args.output.open("x") as out:
        for entry in entries:
            row = evaluate(entry, args.mode)
            print(json.dumps(row), file=out, flush=True)
            if row["scores"]:
                scores.append(row["scores"])
    print(
        json.dumps(
            {
                "mode": args.mode,
                "eligible": len(scores),
                **{key: mean(r[key] for r in scores) for key in scores[0]},
            }
        )
    )


if __name__ == "__main__":
    main()
