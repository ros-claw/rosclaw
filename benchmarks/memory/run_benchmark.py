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

from evaluate import (  # noqa: E402  # noqa: E402
    aggregate,  # noqa: E402
    cross_robot_leakage,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

from rosclaw.memory.models import MemoryItem  # noqa: E402
from rosclaw.memory.repository import MemoryRepository  # noqa: E402
from rosclaw.memory.retrieval import MemoryQuery  # noqa: E402
from rosclaw.memory.runtime_retrieval import build_retrieval_facade  # noqa: E402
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
        robot_id=row["robot_id"],
        body_id=row.get("body_id"),
        task_id=row.get("task_id"),
        title=row["title"],
        document=row["document"],
        outcome=row.get("outcome"),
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
    *, require_hybrid: bool, require_term_match: bool = False,
) -> list[dict]:
    per_query: list[dict] = []
    for query in queries:
        memory_query = MemoryQuery(
            text=query["text"],
            memory_types=query.get("memory_types") or [],
            robot_id=query.get("robot_id"),
            body_id=query.get("body_id"),
            task_id=query.get("task_id"),
            limit=10,
            require_term_match=require_term_match,
        )
        start = time.perf_counter()
        response = retriever.retrieve(memory_query)
        _check_mode(response, require_hybrid)
        results = response.candidates
        latency_ms = (time.perf_counter() - start) * 1000.0
        relevant = labels[query["query_id"]]
        ranked_ids = [r.memory_id for r in results]
        ranked_dicts = [
            {
                "memory_id": r.memory_id,
                "robot_id": r.item.robot_id,
                "age_days": (1784208000.0 - r.item.event_time) / 86400.0,
                "stale": "已被新证据取代" in r.item.document,
            }
            for r in results
        ]
        per_query.append(
            {
                "query_id": query["query_id"],
                "answerable": bool(relevant),
                "expected_robot": query.get("robot_id"),
                "recall@1": recall_at_k(ranked_ids, relevant, 1),
                "recall@5": recall_at_k(ranked_ids, relevant, 5),
                "recall@10": recall_at_k(ranked_ids, relevant, 10),
                "rr": reciprocal_rank(ranked_ids, relevant),
                "ndcg@5": ndcg_at_k(ranked_ids, relevant, 5),
                "precision@5": precision_at_k(ranked_ids, relevant, 5),
                "leakage": cross_robot_leakage(ranked_dicts, query.get("robot_id")),
                "stale": (
                    sum(1 for d in ranked_dicts if d["stale"] and d["memory_id"] not in relevant)
                    / max(len(ranked_dicts), 1)
                ),
                "latency_ms": latency_ms,
            }
        )
    return per_query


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
            result = retriever.retrieve(MemoryQuery(
                text=f"{device} {code}", robot_id="rh56_rps_robot", require_term_match=True,
            ))
            _check_mode(result, require_hybrid)
            ids = [item.memory_id for item in result.candidates]
            if code == present:
                hits += target in ids
                clean += ids == [target]
            else:
                empty += not ids
    return {"pairs": len(pairs), "positive_hits": hits, "positive_exact": clean, "negative_empty": empty}


def main() -> int:
    if importlib.util.find_spec("pyseekdb") is None:
        print("Install rosclaw[seekdb] to run the memory benchmark.", file=sys.stderr)
        return 2
    dataset = _load_jsonl(HERE / "dataset.jsonl")
    queries = _load_jsonl(HERE / "queries.jsonl")
    labels = {
        row["query_id"]: row["relevance"] for row in _load_jsonl(HERE / "relevance_labels.jsonl")
    }
    results: dict[str, object] = {"dataset_size": len(dataset), "query_count": len(queries)}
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
                facade = build_retrieval_facade(native_store=index, source_store=source)
                results[f"{mode}_fault_pairs"] = _fault_pairs(facade, require_hybrid=index is not None)
                for strict in (False, True):
                    name = f"{mode}_term_match" if strict else mode
                    results[name] = aggregate(
                        _run_queries(
                            facade, queries, labels, require_hybrid=index is not None,
                            require_term_match=strict,
                        )
                    )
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
