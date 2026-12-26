"""Replay the historical regime benchmark and separate synthetic stress tests.

Measure the original prompts first. Test an explicitly injected RH56 fault
in a separate paired arm. Never infer a failure type from a relevance label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import evaluate_regime as ev
from fake_native_stack import (
    BENCH_PROFILE,
    BenchNativeStore,
    BenchReranker,
    bench_provider_resolver,
)
from fixture_corpus import (
    FIXTURE_TIME,
    REGIME_CONTEXTS,
    TEST_SESSIONS,
    corpus,
    queries,
    transfer_queries,
)

from rosclaw.how.selective import SelectiveInterventionPipeline
from rosclaw.memory.regime import (
    ApplicabilityEnvelope,
    ApplicabilityStore,
    RegimeMatcher,
    empty_regime,
)
from rosclaw.memory.runtime_retrieval import build_retrieval_facade
from rosclaw.memory.seekdb_client import InMemoryKnowledgeStore
from rosclaw.utils.files import parse_json_object

REPO_ROOT = Path(__file__).resolve().parents[3]


# Independently frozen from 275e68c0. Changes to the historical prompts or
# their labels require a new reviewed baseline, never a fresh hash at runtime.
HISTORICAL_SHA256 = "dc51d88b88b94d4c828f6c1efa25468a5299bc949b32792cdca0d104ba0fe86b"


def _digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def tokenizer_profile() -> dict[str, str]:
    """Record the segmenter actually used by the lexical reranker."""
    from rosclaw.memory import tokenizer

    if tokenizer._HAS_JIEBA:
        return {"name": "jieba", "version": getattr(tokenizer.jieba, "__version__", "unknown")}
    return {"name": "cjk_bigram", "version": "1"}


def historical_digest(rows: list[dict[str, Any]]) -> str:
    """Bind every field, independent of JSON formatting and query order."""
    return _digest(sorted(rows, key=lambda row: row["query_id"]))


def _identity(rows: list[dict[str, Any]], results: list[dict[str, Any]], k: int) -> dict[str, Any]:
    digest = historical_digest(rows)
    expected = {row["query_id"]: _digest([row, k, None]) for row in rows}
    actual = {r["query_id"]: r.get("input_sha256") for r in results}
    return {
        "sha256": digest,
        "fixed_corpus": digest == HISTORICAL_SHA256,
        "results_match": (
            len(rows) == len(expected) == len(results)
            and expected == actual
            and all(r["observed_fault"] is None for r in results)
        ),
    }


def regime_for_query(row: dict[str, Any]):
    """Build a fresh regime from observed fields only, without consulting labels."""
    context = REGIME_CONTEXTS[row["regime"]].copy()
    for key in ("temperature_c", "session_elapsed_sec"):
        if key in row:
            context[key] = row[key]
    regime = empty_regime(
        robot_id="rh56_rps_robot",
        body_id=row.get("body_id") or "unknown",
        now=FIXTURE_TIME,
        task_id="rh56_rps",
    )
    for key, value in context.items():
        setattr(regime, key, value)
    regime.joint_name = row.get("joint_name")
    regime.confidence = 0.85
    return regime


def _rows_for_native(memories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Corpus memories as ACTIVE physical-collection rows (flat metadata)."""
    rows = []
    for record in memories:
        rows.append(
            {
                "id": record["memory_id"],
                "memory_type": record["memory_type"],
                "robot_id": record["robot_id"],
                "session_id": record["session_id"],
                "body_id": record["body_id"],
                "joint_name": record["joint_name"],
                "failure_type": record["failure_type"],
                "gesture_name": record.get("gesture_name"),
                "title": record["title"],
                "document": record["document"],
                "status": "active",
                "outcome": record["outcome"],
                "event_time": FIXTURE_TIME,
                "updated_at": FIXTURE_TIME,
                "evidence_refs": record["evidence_refs"],
                "tags": [],
                "metadata": record["metadata"],
            }
        )
    return rows


def build_stack() -> tuple[Any, ApplicabilityStore, list[dict[str, Any]]]:
    """Deterministic ACTIVE collection double and applicability store."""
    client = InMemoryKnowledgeStore()
    client.connect()
    memories, envelopes = corpus()
    store = ApplicabilityStore(client)
    for raw in envelopes:
        store.upsert(ApplicabilityEnvelope.from_record(raw))
    native = BenchNativeStore(_rows_for_native(memories))
    return native, store, memories


def benchmark_facade(native: Any, logical: str = "memory_items"):
    """Keep the historical benchmark and the five-lane hurt gate comparable."""
    return build_retrieval_facade(
        logical_name=logical,
        native_store=native,
        provider_resolver=bench_provider_resolver(),
        reranker=BenchReranker(),
        recency_reference=FIXTURE_TIME,
    )


def run_queries(
    query_rows: list[dict[str, Any]],
    *,
    k: int = 5,
    observed_fault: str | None = None,
) -> list[dict[str, Any]]:
    if k < 1:
        raise ValueError("k must be positive")
    native, applicability_store, _ = build_stack()
    facade = benchmark_facade(native)
    matcher = RegimeMatcher()
    choreography = None
    contract_path = REPO_ROOT / "configs" / "choreography" / "rh56_rps_v1.yaml"
    if contract_path.is_file():
        from rosclaw.how.choreography import ChoreographyValidator, load_contract

        choreography = ChoreographyValidator(load_contract(str(contract_path)))
    pipeline = SelectiveInterventionPipeline(
        facade, applicability_store, choreography_validator=choreography
    )
    from rosclaw.memory.retrieval import MemoryQuery
    from rosclaw.memory.runtime_retrieval import RetrievalPurpose

    records: list[dict[str, Any]] = []
    for row in query_rows:
        regime = regime_for_query(row)
        response = facade.retrieve(
            MemoryQuery(text=row["text"], outcome="failure", limit=k),
            purpose=RetrievalPurpose.HUMAN_SEARCH,
        )
        ranked_ids = [c.memory_id for c in response.candidates]

        judged_applicable: set[str] = set()
        for candidate in response.candidates:
            envelopes = applicability_store.for_memory(candidate.memory_id)
            result = matcher.match(candidate.memory_id, envelopes, regime)
            if result.applicable:
                judged_applicable.add(candidate.memory_id)

        # Paired stress test. Inject the same independent synthetic event
        # for BOTH hands and ALL thermal regimes, including negative cases.
        # Keep the human search, labels and missing joint unchanged.
        signature = row["text"]
        if row.get("body_id") in {"rh56_right_01", "rh56_left_01"} and observed_fault:
            regime.failure_type = observed_fault
            signature = f"{signature} {observed_fault}"
        decision = pipeline.decide(
            signature,
            regime,
            body_id=row.get("body_id"),
            joint_name=row.get("joint_name"),
            limit=k,
        )

        records.append(
            {
                "input_sha256": _digest([row, k, observed_fault]),
                **ev.selection_record(row, decision.action.value, decision.selected_memory_id),
                "regime": row["regime"],
                "session": row.get("session"),
                "observed_fault": regime.failure_type,
                "ranked_ids": ranked_ids,
                "retrieval_mode": response.retrieval_mode,
                "fallback_reason": response.fallback_reason,
                "reranked": response.reranker_applied,
                "reason_codes": decision.reason_codes,
                "all_relevant": float(set(row["relevant"]) <= set(ranked_ids[:k]))
                if row["relevant"]
                else float(not ranked_ids),
                "retrieval_recall": ev.retrieval_recall_at_k(ranked_ids, row["relevant"], k),
                "applicable_recall": ev.applicable_recall_at_k(
                    ranked_ids, row["applicable"], judged_applicable, k
                ),
                "inapplicable_top1": ev.inapplicable_top1(
                    ranked_ids, row["semantically_related_but_inapplicable"]
                ),
                "contraindicated_top1": ev.contraindicated_top1(ranked_ids, row["contraindicated"]),
                "abstention_correct": 1.0
                if ev.abstention_correct(decision.action.value, bool(row["applicable_validated"]))
                else 0.0,
                "apply_correct": ev.apply_correct(
                    decision.action.value,
                    decision.selected_memory_id,
                    row["applicable_validated"],
                ),
                "regime_confusion": ev.regime_confusion(
                    judged_applicable, row["semantically_related_but_inapplicable"]
                ),
            }
        )
    return records


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [
        parse_json_object(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"empty query file: {path}")
    return rows


def _validate(rows: list[dict[str, Any]], known: set[str]) -> None:
    ids: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("expected a query object")
        for key in ("query_id", "text", "regime"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"missing or invalid {key}")
        name = row["query_id"]
        if name in ids or row["regime"] not in REGIME_CONTEXTS:
            raise ValueError(f"duplicate query or invalid regime: {name}")
        ids.add(name)
        for key in ("body_id", "joint_name", "session"):
            if row.get(key) is not None and (not isinstance(row[key], str) or not row[key].strip()):
                raise ValueError(f"invalid {key} for {name}")
        for key in ("temperature_c", "session_elapsed_sec"):
            if key in row and (type(row[key]) not in (int, float) or not math.isfinite(row[key])):
                raise ValueError(f"invalid {key} for {name}")
        for key in (
            "relevant",
            "applicable",
            "applicable_validated",
            "semantically_related_but_inapplicable",
            "contraindicated",
        ):
            labels = row.get(key)
            if not isinstance(labels, list) or any(
                not isinstance(label, str) or label not in known for label in labels
            ):
                raise ValueError(f"invalid {key} for {name}")
        relevant = set(row["relevant"])
        applicable = set(row["applicable"])
        rejected = set(row["semantically_related_but_inapplicable"])
        if (
            not set(row["applicable_validated"]) <= applicable <= relevant
            or applicable & rejected
            or not set(row["contraindicated"]) <= rejected
        ):
            raise ValueError(f"inconsistent applicability labels for {name}")


def historical_queries(human: Path, machine: Path | None = None) -> list[dict[str, Any]]:
    rows = (queries() if machine is None else _load_jsonl(machine)) + _load_jsonl(human)
    _validate(rows, {m["memory_id"] for m in corpus()[0]})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, help="replace the five built-in machine queries")
    parser.add_argument(
        "--human", type=Path, default=Path(__file__).with_name("human_queries.jsonl")
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--require-gate",
        action="store_true",
        help="require Gate C and correctly sourced suggestions on the original prompts",
    )
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    memories, _ = corpus()
    sessions = {m["session_id"] for m in memories}
    probes = transfer_queries()
    try:
        historical = historical_queries(args.human, args.queries)
        if {q["query_id"] for q in historical} & {q["query_id"] for q in probes}:
            raise ValueError("transfer query ID reused")
        tagged = {q["session"] for q in historical if q.get("session")}
        if any(q["session"] in sessions | tagged for q in probes):
            raise ValueError("transfer sessions must be independent")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    historical_results = run_queries(historical, k=args.k)
    identity = _identity(historical, historical_results, args.k)
    dev = [r for r in historical_results if r["session"] not in TEST_SESSIONS]
    test = [r for r in historical_results if r["session"] in TEST_SESSIONS]
    groups = {
        "dev": dev,
        "test": test,
        "synthetic_joint_failure": run_queries(
            historical, k=args.k, observed_fault="joint_not_reached"
        ),
        "transfer": run_queries(probes, k=args.k),
    }
    summary = {
        "benchmark": "regime_applicability_v2",
        "historical_identity": identity,
        "stack": {
            "store": "in_memory_double",
            "provider": BENCH_PROFILE.profile_id,
            "ranking": "word_bigram_overlap",
            "reranker": "document_lexical_overlap",
            "tokenizer": tokenizer_profile(),
            "recency_reference": FIXTURE_TIME,
        },
        "k": args.k,
        "all": ev.aggregate(historical_results, k=args.k),
        **{key: ev.aggregate(rows, k=args.k) for key, rows in groups.items()},
        "session_split": {
            "shared_with_corpus": sorted(tagged & sessions),
            "untagged": sum(not q.get("session") for q in historical),
            "transfer_sessions": sorted({q["session"] for q in probes}),
        },
    }
    overall = summary["all"]
    summary["historical_gate_passed"] = bool(
        identity["fixed_corpus"]
        and identity["results_match"]
        and overall.get("original_gate_passed")
        and not overall["suggest_misses"]
    )
    out_dir = args.out or Path(f"/tmp/regime_bench_{int(time.time())}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, rows in groups.items():
        (out_dir / f"per_query_{key}.json").write_text(
            json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    report = json.dumps(summary, indent=2, ensure_ascii=False)
    (out_dir / "metrics.json").write_text(report, encoding="utf-8")
    print(report)
    return int(args.require_gate and not summary["historical_gate_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
