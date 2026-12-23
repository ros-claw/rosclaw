"""LongMemEval-S cleaned, session retrieval only. See longmemeval.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from rosclaw.memory.models import MemoryItem
from rosclaw.memory.repository import ITEMS_TABLE
from rosclaw.memory.retrieval import MemoryQuery
from rosclaw.memory.runtime_retrieval import build_retrieval_facade
from rosclaw.memory.seekdb_client import InMemoryStructuredStore

DIGEST = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"


def extract(entry):
    docs, ids = [], []
    for sid, turns in zip(entry["haystack_session_ids"], entry["haystack_sessions"], strict=True):
        users = [turn for turn in turns if turn["role"] == "user"]
        docs.append(" ".join(turn["content"] for turn in users))
        if "answer" in sid and not any(t.get("has_answer") for t in users):
            sid = sid.replace("answer", "noans")
        ids.append(sid)
    return docs, ids


def lexical(question, docs, *, limit=10):
    store = InMemoryStructuredStore()
    store.connect()
    try:
        for i, doc in enumerate(docs):
            item = MemoryItem(
                memory_type="episodic",
                robot_id="benchmark",
                title="",
                document=doc,
                memory_id=str(i),
                event_time=1.0,
                evidence_refs=[str(i)],
            )
            store.insert(ITEMS_TABLE, item.to_record())
        response = build_retrieval_facade(source_store=store).retrieve(
            MemoryQuery(text=question, robot_id="benchmark", limit=limit)
        )
        if response.retrieval_mode != "source_memory_v2_lexical":
            raise RuntimeError("Source memory unavailable")
        return [int(c.memory_id) for c in response.candidates]
    finally:
        store.disconnect()


def baseline(question, docs):
    import numpy as np
    from rank_bm25 import BM25Okapi

    model = BM25Okapi([doc.split(" ") for doc in docs])
    return np.argsort(model.get_scores(question.split(" ")))[::-1][:10].tolist()


def metrics(ranking, ids):
    if len(set(ranking)) != len(ranking) or any(
        type(i) is not int or not 0 <= i < len(ids) for i in ranking
    ):
        raise ValueError("Invalid ranking")
    targets = {k for k in ids if "answer" in k}
    if not targets:
        raise ValueError("No target")
    result = {}
    for k in (1, 3, 5, 10):
        retrieved = [ids[i] for i in ranking[:k]]
        result[f"any@{k}"] = int(bool(targets.intersection(retrieved)))
        result[f"all@{k}"] = int(targets.issubset(retrieved))
        # Upstream DCG assigns the same weight to ranks 1 and 2.
        weights = [1 / math.log2(max(2, rank)) for rank in range(1, k + 1)]
        gain = sum(w for w, doc in zip(weights, retrieved, strict=False) if doc in targets)
        result[f"ndcg@{k}"] = gain / sum(weights[: sum(doc in targets for doc in ids)])
    return result


def evaluate(entry, arms):
    docs, ids = extract(entry)
    qid = entry["question_id"]
    skip = "abstention" if "_abs" in qid else None
    if not skip and not any(
        t.get("has_answer") for s in entry["haystack_sessions"] for t in s if t["role"] == "user"
    ):
        skip = "no_user_target"
    row = {
        "id": qid,
        "type": entry["question_type"],
        "sessions": len(docs),
        "excluded": skip,
        "arms": {},
    }
    for name, ranker in arms.items():
        try:
            ranking = ranker(entry["question"], list(docs))
            scores = None if skip else metrics(ranking, ids)
            row["arms"][name] = {"ranking": ranking, "scores": scores}
        except Exception as exc:
            row["arms"][name] = {
                "error": type(exc).__name__,
                "scores": None if skip else metrics([], ids),
            }
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.dataset.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            parser.error("Expected pinned LongMemEval-S cleaned data")
        f.seek(0)
        data = json.load(f)
    arms = {"bm25": baseline, "source": lexical}
    rows = []
    with args.output.open("x") as out:
        for entry in data:
            row = evaluate(entry, arms)
            print(json.dumps(row), file=out, flush=True)
            rows.append(row)
    eligible = [r for r in rows if not r["excluded"]]
    summary = {"questions": len(rows), "eligible": len(eligible)}
    for name in arms:
        scores = [r["arms"][name]["scores"] for r in eligible]
        summary[name] = {key: mean(s[key] for s in scores) for key in scores[0]}
    errors = sum("error" in a for r in rows for a in r["arms"].values())
    print(json.dumps({**summary, "errors": errors}))
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
