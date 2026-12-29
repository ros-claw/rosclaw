"""Evaluation metrics for the memory retrieval benchmark (§6.7)."""

from __future__ import annotations

import math
from typing import Any


def _in_scope(item: dict[str, Any], query: dict[str, Any]) -> bool:
    return all(
        query.get(key) is None or item.get(key) == query[key]
        for key in ("robot_id", "body_id", "task_id")
    ) and (not query.get("memory_types") or item.get("memory_type") in query["memory_types"])


def audit_labels(
    dataset: list[dict[str, Any]], queries: list[dict[str, Any]], labels: list[dict[str, Any]]
) -> dict[str, Any]:
    """Expose unreachable labels separately, preserving the historical denominator."""
    def index(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
        result = {r[key]: r for r in rows}
        if not rows or len(result) != len(rows):
            raise ValueError(f"empty or duplicate {key}")
        return result

    items = index(dataset, "memory_id")
    tasks = index(queries, "query_id")
    answers = index(labels, "query_id")
    if answers.keys() != tasks.keys():
        raise ValueError("query and label keys differ")
    conflicts = {}
    for key, task in tasks.items():
        grades = answers[key]["relevance"]
        if any(k not in items or type(v) is not int or v not in (0, 1, 2) for k, v in grades.items()):
            raise ValueError("invalid grade or unknown memory")
        relevant = {k for k, v in grades.items() if v}
        invalid = {k for k in relevant if not _in_scope(items[k], task)}
        if invalid:
            if invalid == relevant:
                raise ValueError(f"no reachable positive label for {key}")
            conflicts[key] = sorted(invalid)
    return {"out_of_scope": conflicts, "unreachable_count": sum(map(len, conflicts.values()))}


def recall_at_k(ranked_ids: list[str], relevant: dict[str, int], k: int) -> float:
    """1.0 when any relevant (grade >= 1) item appears in the top-k."""
    if not any(g > 0 for g in relevant.values()):
        return float(not ranked_ids)
    top = set(ranked_ids[:k])
    return float(any(relevant.get(rid, 0) >= 1 for rid in top))


def label_recall_at_k(ranked_ids: list[str], relevant: dict[str, int], k: int) -> float | None:
    """Fraction of distinct positive labels retrieved. Empty gold is scored separately."""
    if k <= 0:
        raise ValueError("positive cutoff required")
    gold = {key for key, grade in relevant.items() if grade > 0}
    return len(gold.intersection(ranked_ids[:k])) / len(gold) if gold else None


def reciprocal_rank(ranked_ids: list[str], relevant: dict[str, int]) -> float:
    if not any(g > 0 for g in relevant.values()):
        return 1.0 if not ranked_ids else 0.0
    for rank, rid in enumerate(ranked_ids, start=1):
        if relevant.get(rid, 0) > 0:
            return 1.0 / rank
    return 0.0


def dcg_at_k(ranked_ids: list[str], relevant: dict[str, int], k: int) -> float:
    score = 0.0
    seen: set[str] = set()
    for rank, rid in enumerate(ranked_ids[:k], start=1):
        grade = relevant.get(rid, 0)
        if grade > 0 and rid not in seen:
            seen.add(rid)
            score += (2**grade - 1) / math.log2(rank + 1)
    return score


def ndcg_at_k(ranked_ids: list[str], relevant: dict[str, int], k: int) -> float:
    if not any(g > 0 for g in relevant.values()):
        return 1.0 if not ranked_ids else 0.0
    ideal = sorted((g for g in relevant.values() if g > 0), reverse=True)[:k]
    ideal_dcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    if ideal_dcg == 0:
        return 0.0
    return dcg_at_k(ranked_ids, relevant, k) / ideal_dcg


def cross_robot_leakage(ranked: list[dict[str, Any]], expected_robot: str | None) -> float:
    """Fraction of results leaking a different robot into a robot-scoped query."""
    if expected_robot is None or not ranked:
        return 0.0
    leaked = sum(1 for item in ranked if item.get("robot_id") not in (None, expected_robot))
    return leaked / len(ranked)


def stale_memory_rate(ranked: list[dict[str, Any]], relevant: dict[str, int]) -> float:
    """Fraction of top results that are stale (non-relevant, superseded-style)
    when a fresh relevant answer exists. Caller marks stale via ``stale=True``."""
    if not ranked or not any(g > 0 for g in relevant.values()):
        return 0.0
    stale = sum(
        1 for item in ranked if item.get("stale") and relevant.get(item["memory_id"], 0) <= 0
    )
    return stale / len(ranked)


def precision_at_k(ranked_ids: list[str], relevant: dict[str, int], k: int) -> float:
    if not ranked_ids[:k]:
        return float(not any(g > 0 for g in relevant.values()))
    hits = sum(relevant.get(rid, 0) > 0 for rid in set(ranked_ids[:k]))
    return hits / len(ranked_ids[:k])


def evidence_at_k(
    ranked: list[dict[str, Any]], required: set[str], query: dict[str, Any], k: int
) -> dict[str, Any]:
    """Score an explicit conjunction of current records. Relevance labels can be alternatives."""
    if not required or k < 1:
        raise ValueError("positive cutoff and explicit required evidence needed")
    found: set[str] = set()
    wrong = stale = 0
    first = None
    for rank, item in enumerate(ranked[:k], 1):
        mismatch = not _in_scope(item, query)
        wrong += mismatch
        expired = bool(item.get("stale"))
        stale += expired
        if mismatch or expired or item["memory_id"] not in required:
            continue
        found.add(item["memory_id"])
        if first is None:
            first = rank
    return {
        "all_required": int(found == required),
        "coverage": len(found) / len(required),
        "first_valid_rank": first,
        "wrong_object_count": wrong,
        "stale_count": stale,
        "returned": len(ranked[:k]),
        "missing": sorted(required - found),
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return ordered[rank]


def aggregate(per_query: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-query metric dicts into the benchmark summary."""
    n = len(per_query) or 1
    latencies = [q["latency_ms"] for q in per_query]
    leakages = [q["leakage"] for q in per_query if q["expected_robot"]]
    positive = [q for q in per_query if q["answerable"]]
    negative = [q for q in per_query if not q["answerable"]]
    coverage = [q["label_recall@5"] for q in positive if q.get("label_recall@5") is not None]
    return {
        "queries": len(per_query),
        "answerable_queries": len(positive),
        "answerable_hit@5": (
            round(sum(q["recall@5"] for q in positive) / len(positive), 4) if positive else None
        ),
        "answerable_label_recall@5": (
            round(sum(coverage) / len(positive), 4) if positive and len(coverage) == len(positive) else None
        ),
        "decoy_queries": len(negative),
        "decoy_empty_rate": (
            round(sum(q["recall@5"] for q in negative) / len(negative), 4) if negative else None
        ),
        "recall@1": round(sum(q["recall@1"] for q in per_query) / n, 4),
        "recall@5": round(sum(q["recall@5"] for q in per_query) / n, 4),
        "recall@10": round(sum(q["recall@10"] for q in per_query) / n, 4),
        "mrr": round(sum(q["rr"] for q in per_query) / n, 4),
        "ndcg@5": round(sum(q["ndcg@5"] for q in per_query) / n, 4),
        "context_precision@5": round(sum(q["precision@5"] for q in per_query) / n, 4),
        "cross_robot_leakage": round(sum(leakages) / max(len(leakages), 1), 4),
        "stale_memory_rate": round(sum(q["stale"] for q in per_query) / n, 4),
        "latency_ms": {
            "p50": round(percentile(latencies, 50), 2),
            "p95": round(percentile(latencies, 95), 2),
            "p99": round(percentile(latencies, 99), 2),
        },
    }
