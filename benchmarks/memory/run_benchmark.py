#!/usr/bin/env python3
"""Run the memory retrieval benchmark (§6.7).

Compare source-only retrieval with a disposable SeekDB ACTIVE generation.
Any fallback in the hybrid run is a benchmark failure.

Writes ``benchmark_results.json`` in the working directory by default.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if (HERE.parent.parent / "src/rosclaw/__init__.py").is_file():
    sys.path.insert(0, str(HERE.parent.parent / "src"))

from evaluate import (  # noqa: E402
    SCOPE_KEYS,
    aggregate,
    audit_direct_failures,
    audit_labels,
    audit_rankings,
    cross_robot_leakage,
    evidence_at_k,
    label_recall_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    stale_memory_rate,
)

from rosclaw.memory.models import MemoryItem  # noqa: E402
from rosclaw.memory.repository import MemoryRepository  # noqa: E402
from rosclaw.memory.retrieval import MemoryQuery  # noqa: E402
from rosclaw.memory.runtime_retrieval import RetrievalPurpose, build_retrieval_facade  # noqa: E402
from rosclaw.memory.seekdb_client import InMemoryStructuredStore  # noqa: E402
from rosclaw.storage.seekdb_native import SeekDBEmbeddedRetrievalStore  # noqa: E402
from rosclaw.storage.versioned_collections import rebuild_memory_index  # noqa: E402


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _item_from_bench(row: dict) -> MemoryItem:
    return MemoryItem(
        memory_id=row["memory_id"],
        memory_type=row["memory_type"],
        **{key: row.get(key) for key in SCOPE_KEYS},
        title=row["title"],
        document=row["document"],
        confidence=row.get("confidence", 0.85),
        importance=row.get("importance", 0.6),
        event_time=row["event_time"],
        evidence_refs=row.get("evidence_refs", []),
        tags=row.get("tags", []),
        content_hash=row.get("content_hash", ""),
        status=row.get("status", "active"),
    )


def _check_mode(response, require_hybrid: bool) -> None:
    if require_hybrid and (response.fallback or not response.retrieval_mode.endswith("_hybrid")):
        raise RuntimeError(f"SeekDB benchmark degraded: {response.fallback_reason}")
    if not require_hybrid and response.retrieval_mode != "source_memory_v2_lexical":
        raise RuntimeError("Source benchmark unavailable")


def _run_queries(
    retriever,
    queries: list[dict],
    labels: dict[str, dict[str, int]],
    *,
    require_hybrid: bool,
    require_term_match: bool = False,
    safety_filter: bool = False,
) -> list[dict]:
    per_query: list[dict] = []
    for query in queries:
        memory_query = MemoryQuery(
            text=query["text"],
            memory_types=[] if query.get("memory_types") is None else query["memory_types"],
            **{key: query.get(key) for key in SCOPE_KEYS},
            limit=10,
            require_term_match=require_term_match,
            safety_filter=safety_filter,
        )
        start = time.perf_counter()
        response = retriever.retrieve(memory_query)
        _check_mode(response, require_hybrid)
        results = response.candidates
        latency_ms = (time.perf_counter() - start) * 1000.0
        relevant = {k: v for k, v in labels[query["query_id"]].items() if v > 0}
        ranked_ids = [r.memory_id for r in results]
        ranked_dicts = [
            {
                "memory_id": r.memory_id,
                "memory_type": r.item.memory_type,
                **{key: getattr(r.item, key) for key in SCOPE_KEYS},
                "stale": "已被新证据取代" in r.item.document,
            }
            for r in results
        ]
        per_query.append(
            {
                "query_id": query["query_id"],
                "ranked_ids": ranked_ids,
                "evidence": evidence_at_k(ranked_dicts, set(relevant), query, 5)
                if query.get("require_all")
                else None,
                "answerable": bool(relevant),
                "expected_robot": query.get("robot_id"),
                "recall@1": recall_at_k(ranked_ids, relevant, 1),
                "recall@5": recall_at_k(ranked_ids, relevant, 5),
                "label_recall@5": label_recall_at_k(ranked_ids, relevant, 5),
                "recall@10": recall_at_k(ranked_ids, relevant, 10),
                "rr": reciprocal_rank(ranked_ids, relevant),
                "ndcg@5": ndcg_at_k(ranked_ids, relevant, 5),
                "precision@5": precision_at_k(ranked_ids, relevant, 5),
                "leakage": cross_robot_leakage(ranked_dicts, query.get("robot_id")),
                "stale": stale_memory_rate(ranked_dicts, relevant),
                "latency_ms": latency_ms,
            }
        )
    return per_query


def _evidence_suite(retriever, *, hybrid: bool, strict: bool, filtered: bool = False) -> dict:
    # Fixed, authored conjunctions. Never pass target IDs or evidence counts to retrieval.
    cases = [
        ("drift", "左右手连续运行温升 thermal drift 60 分钟", "body", [7, 8]),
        ("drift-compare", "左右手温升速率对比和两手温度记录", "body", [7, 8, 9]),
        ("gesture", "scissors rock paper verified success 144", "skill", [10, 11, 12]),
        ("scissors", "左右手剪刀验证通过 144 scissors", "skill", [10, 13]),
        ("serial", "CH340 串口超时和 FTDI 适配器持续故障", "failure", [5, 6]),
        ("restart", "D435i 相机重启与 CH340 重新枚举串口超时", "failure", [4, 5]),
        ("limits", "RH56 安全上限温度电流电压 °C mA V", "semantic", [305, 307, 309]),
        ("electrical", "RH56 电流电压安全上限 mA V", "semantic", [307, 309]),
    ]
    queries = [
        {
            "query_id": key,
            "text": text,
            "robot_id": "rh56_rps_robot",
            "task_id": "rh56_rps",
            "memory_types": [kind],
            "require_all": True,
        }
        for key, text, kind, _ in cases
    ]
    labels = {key: {f"bench_{n:04d}": 2 for n in required} for key, _, _, required in cases}
    rows = _run_queries(
        retriever, queries, labels, require_hybrid=hybrid, require_term_match=strict,
        safety_filter=filtered,
    )
    scores = [r["evidence"] for r in rows]
    ranks = [s["first_valid_rank"] for s in scores if s["first_valid_rank"] is not None]
    total = sum(s["returned"] for s in scores)
    supported = sum(len(labels[r["query_id"]]) - len(r["evidence"]["missing"]) for r in rows)
    return {
        "queries": len(rows),
        "any_valid@5": len(ranks) / len(rows),
        "all_required@5": sum(s["all_required"] for s in scores) / len(rows),
        "coverage@5": sum(s["coverage"] for s in scores) / len(rows),
        "empty_count": sum(s["returned"] == 0 for s in scores),
        "returned@5": total,
        "required_share@5": supported / total if total else None,
        "wrong_object_rate@5": sum(s["wrong_object_count"] for s in scores) / total
        if total
        else None,
        "stale_exposure@5": sum(s["stale_count"] for s in scores) / total if total else None,
        "first_valid_mean_rank@5": sum(ranks) / len(ranks) if ranks else None,
        "cases": {
            r["query_id"]: {
                **r["evidence"],
                "ranked_ids": r["ranked_ids"],
                "latency_ms": r["latency_ms"],
            }
            for r in rows
        },
    }


def _revision_checks(retriever, queries, labels, *, hybrid: bool) -> dict:
    """Fresh answers are grade 2. A partial match to a retired limit is never enough."""
    # Include every historical and current version in the candidate window so
    # absence after retirement cannot be explained by an unrelated top-ten cutoff.
    checks = [
        {**q, "memory_types": ["semantic"], "task_id": "rh56_rps"}
        for q in queries
        if q["query_id"] in {"q047", "q048", "q049"}
    ]
    if len(checks) != 3:
        raise ValueError("missing revision controls")
    rows = _run_queries(retriever, checks, labels, require_hybrid=hybrid)
    current = 0
    old = {"bench_0304", "bench_0306", "bench_0308"}
    exposed = missing = 0
    for row in rows:
        ids = row["ranked_ids"]
        current += int(bool(ids) and labels[row["query_id"]].get(ids[0]) == 2)
        exposed += len(old.intersection(ids))
        missing += int(not any(labels[row["query_id"]].get(key) == 2 for key in ids))
    return {
        "queries": len(rows),
        "current_first": current,
        "old_returned": exposed,
        "current_missing": missing,
        "rankings": {r["query_id"]: r["ranked_ids"] for r in rows},
    }


def _intervention_checks(retriever, queries, *, hybrid: bool) -> dict:
    """Reject unrelated and contradictory symptoms while retaining literal matches."""
    cases = {
        "ch340": ("CH340 EIO -110", ["bench_0005"]),
        "ftdi": ("FTDI EIO", ["bench_0006"]),
        "other-device": ("FTDI EIO -110", []),
        "other-code": ("CH340 ENOSPC", []),
        "negative-measurement": ("CH340 -110 mA", []),
        "denied-en": ("CH340 EIO ruled out", []),
        "denied-zh": ("CH340 未出现 EIO", []),
        "generic": ("CH340 failure", []),
    }
    distractors = {q["query_id"]: (q["text"], []) for q in queries
                   if q["query_id"] in {"q080", "q081", "q082", "q083", "q084"}}
    if len(distractors) != 5:
        raise ValueError("missing intervention controls")
    cases.update(distractors)
    rows = {}
    for key, (text, expected) in cases.items():
        result = retriever.retrieve(
            MemoryQuery(text=text, robot_id="rh56_rps_robot", outcome="failure"),
            purpose=RetrievalPurpose.HOW_INTERVENTION,
        )
        _check_mode(result, hybrid)
        ids = [c.memory_id for c in result.candidates]
        rows[key] = {
            "expected": expected, "actual": ids, "exact": ids == expected,
            "blocked_history": not result.allows_history_lookup,
            "reasons": [a.reason for a in result.attempts if a.reason],
        }
    negatives = [r for r in rows.values() if not r["expected"]]
    return {
        "positive_exact": sum(r["exact"] for r in rows.values() if r["expected"]),
        "positive_count": len(rows) - len(negatives),
        "negative_empty": sum(r["exact"] for r in negatives),
        "negative_count": len(negatives),
        "negative_refused": sum(r["exact"] and r["blocked_history"] for r in negatives),
        "cases": rows,
    }


def _fault_pairs(retriever, *, require_hybrid: bool) -> dict:
    """Hold the device fixed while changing only the code. Check the entire result set."""
    pairs = [
        ("CH340 串口", "EIO", "ENOSPC", "bench_0005"),
        ("CH340 串口", "-110", "-1100", "bench_0005"),
        ("CH340 串口", "USB_TIMEOUT", "ETIMEDOUT", "bench_0005"),
        ("FTDI adapter", "EIO", "USB_TIMEOUT", "bench_0006"),
    ]
    hits = empty = clean = 0
    for device, present, absent, target in pairs:
        for code in (present, absent):
            result = retriever.retrieve(
                MemoryQuery(
                    text=f"{device} {code}",
                    robot_id="rh56_rps_robot",
                    require_term_match=True,
                )
            )
            _check_mode(result, require_hybrid)
            ids = [item.memory_id for item in result.candidates]
            if code == present:
                hits += target in ids
                clean += ids == [target]
            else:
                empty += not ids
    return {
        "pairs": len(pairs),
        "positive_hits": hits,
        "positive_exact": clean,
        "negative_empty": empty,
    }


def main() -> int:
    if importlib.util.find_spec("pyseekdb") is None:
        print("Install rosclaw[seekdb] to run the memory benchmark.", file=sys.stderr)
        return 2
    dataset = _load_jsonl(HERE / "dataset.jsonl")
    queries = _load_jsonl(HERE / "queries.jsonl")
    answers = _load_jsonl(HERE / "relevance_labels.jsonl")
    # Compare revisions at the same age of every event. The fixture ends
    # at its latest recorded observation, independent of the replay date.
    reference = max(row["event_time"] for row in dataset)
    results: dict[str, object] = {
        "recency_reference": reference,
        "dataset_size": len(dataset), "query_count": len(queries),
        "label_audit": audit_labels(dataset, queries, answers),
    }
    labels = {row["query_id"]: row["relevance"] for row in answers}
    source = InMemoryStructuredStore()
    source.connect()
    repo = MemoryRepository(source)
    for row in dataset:
        repo.store(_item_from_bench(row))
    with tempfile.TemporaryDirectory() as tmpdir:
        native = SeekDBEmbeddedRetrievalStore(path=tmpdir)
        try:
            native.connect()
            rebuild_memory_index(source, native)
            for mode, index in (("keyword", None), ("hybrid", native)):
                facade = build_retrieval_facade(
                    native_store=index, source_store=source, recency_reference=reference,
                )
                results[f"{mode}_fault_pairs"] = _fault_pairs(
                    facade, require_hybrid=index is not None
                )
                results[mode + "_intervention"] = _intervention_checks(
                    facade, queries, hybrid=index is not None
                )
                results[mode + "_filtered_evidence"] = _evidence_suite(
                    facade, hybrid=index is not None, strict=True, filtered=True,
                )
                for strict in (False, True):
                    name = f"{mode}_term_match" if strict else mode
                    rows = _run_queries(
                        facade,
                        queries,
                        labels,
                        require_hybrid=index is not None,
                        require_term_match=strict,
                    )
                    results[name] = aggregate(rows)
                    rankings = {r["query_id"]: r["ranked_ids"] for r in rows}
                    results[name + "_rankings"] = rankings
                    results[name + "_coverage"] = audit_rankings(dataset, queries, answers, rankings, k=5)
                    results[name + "_direct_failures"] = audit_direct_failures(dataset, queries, rankings, k=5)
                    results[name + "_evidence"] = _evidence_suite(
                        facade, hybrid=index is not None, strict=strict
                    )
                conflict = _revision_checks(facade, queries, labels, hybrid=index is not None)
                if conflict["old_returned"] != 9:
                    raise RuntimeError("incomplete pre-retirement fixture")
                results[mode + "_revision_conflict"] = conflict
            # Deliberately leave the index behind. Only change the disposable source.
            for old in ("bench_0304", "bench_0306", "bench_0308"):
                if not repo.mark_status(old, "superseded"):
                    raise RuntimeError("could not retire fixture record")
            for mode, index in (("keyword", None), ("hybrid", native)):
                facade = build_retrieval_facade(
                    native_store=index, source_store=source, recency_reference=reference,
                )
                check = _revision_checks(facade, queries, labels, hybrid=index is not None)
                if check["old_returned"] or check["current_missing"]:
                    raise RuntimeError("retired record returned or current replacement missing")
                results[mode + "_after_supersession"] = check
        finally:
            native.disconnect()
            source.disconnect()

    out_path = Path(os.environ.get("ROSCLAW_BENCHMARK_REPORT", "benchmark_results.json"))
    report = json.dumps(results, indent=2, ensure_ascii=False)
    try:
        out_path.write_text(report, encoding="utf-8")
    except OSError as exc:
        print(f"Cannot write benchmark report: {exc}", file=sys.stderr)
        return 1
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
