"""Replay two positional rankings on the pinned original LongMemEval-S corpus."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from benchmarks.memory.distinct_sessions import DIGEST, score


def fuse(entry, session, turn):
    """Give each session at most one vote per channel. Preserve session order on ties."""
    ids = entry["haystack_session_ids"]
    turn_ids = [
        sid for sid, turns in zip(ids, entry["haystack_sessions"], strict=True) for _ in turns
    ]
    scores = Counter()
    for mode, row, units in (("session", session, ids), ("turn", turn, turn_ids)):
        if row.get("mode", mode) != mode:
            raise ValueError("Mismatched granularity")
        if row["id"] != entry["question_id"]:
            raise ValueError("Mismatched question")
        ranking = row["ranking"]
        if (
            not isinstance(ranking, list)
            or len(ranking) > 100
            or any(type(i) is not int or not 0 <= i < len(units) for i in ranking)
            or len(set(ranking)) != len(ranking)
        ):
            raise ValueError("Invalid retrieval positions")
        for rank, sid in enumerate(dict.fromkeys(units[i] for i in ranking), 1):
            scores[sid] += 1 / (60 + rank)
    positions = {}
    for i, sid in enumerate(ids):
        positions.setdefault(sid, i)
    return [positions[sid] for sid in sorted(scores, key=scores.__getitem__, reverse=True)[:100]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "session", "turn", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.dataset.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != DIGEST:
            parser.error("Expected pinned original LongMemEval-S")
        data.seek(0)
        entries = json.load(data)
    with args.session.open() as sessions, args.turn.open() as turns:
        rows = []
        for entry, session, turn in zip(entries, sessions, turns, strict=True):
            ranking = fuse(entry, json.loads(session), json.loads(turn))
            rows.append(score(entry, "fusion", entry["haystack_session_ids"], ranking))
    with args.output.open("x") as out:
        for row in rows:
            print(json.dumps(row), file=out)
    scores = [r["scores"] for r in rows if r["scores"]]
    print(json.dumps({key: sum(r[key] for r in scores) / len(scores) for key in scores[0]}))


if __name__ == "__main__":
    main()
