#!/usr/bin/env python3
"""DF-20 (phase-II §27-§31): SeekDB live data-flywheel acceptance runner.

CI uses a disposable SeekDB SQL Server and its versioned retrieval index.
The unit fixture uses an in-memory store and optional embedded retrieval.
Drives N mock practice episodes through the data plane including
fact ingest, memory distill, projection, retrieval, How lookup, insight,
evolution, lineage — and records the §30 core metrics.

Also runs the §31 Memory Hurt Gate: No Memory / Keyword / Vector /
Hybrid / Hybrid + Body/Regime lanes over the regime fixture corpus
(disclosed deterministic doubles for CI; --real-seekdb swaps the native
side for a real embedded engine).

Soak tiers (1000 / 10,000 / 7x24) are the same runner with bigger
--episodes or --soak-duration-sec; only the 50-episode loop runs in CI.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "memory" / "regime"))

from rosclaw.memory.models import practice_source_uri  # noqa: E402
from rosclaw.memory.repository import MemoryRepository, complete_rows  # noqa: E402
from rosclaw.practice.config import PracticeConfig, SourceConfig  # noqa: E402
from rosclaw.practice.coordinator import PracticeCoordinator  # noqa: E402
from rosclaw.storage.reconciler import DataReconciler  # noqa: E402

# ---------------------------------------------------------------------------
# metrics helpers
# ---------------------------------------------------------------------------


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(q * len(ordered)))
    return round(ordered[idx] * 1000, 2)  # ms


def _latency_stats(values: list[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "p50_ms": _pct(values, 0.50),
        "p95_ms": _pct(values, 0.95),
        "p99_ms": _pct(values, 0.99),
    }


# ---------------------------------------------------------------------------
# the live loop
# ---------------------------------------------------------------------------


def _source_gaps(
    items: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> tuple[int, int]:
    """Verify each active memory's typed episode link and source IDs."""
    links = {
        (edge["from_id"], edge["to_id"])
        for edge in edges
        if edge.get("from_type") == "memory"
        and edge.get("to_type") == "episode"
        and edge.get("relation") == "derived_from"
        and edge.get("to_id")
    }
    sources = {
        (e["memory_id"], e.get("source_event_id"), e.get("artifact_uri"))
        for e in evidence
        if e.get("evidence_type") in (None, "practice_event")
    }
    untraceable = bad_evidence = 0
    for item in items:
        if (item["id"], item.get("episode_id")) not in links:
            untraceable += 1
        origin = practice_source_uri(item.get("practice_id"), item.get("session_id"))
        refs = item.get("evidence_refs")
        if isinstance(refs, str):
            try:
                refs = json.loads(refs)
            except ValueError:
                refs = None
        if (
            not isinstance(refs, list)
            or not refs
            or not all(
                isinstance(ref, str) and ref.strip() and (item["id"], ref, origin) in sources
                for ref in refs
            )
        ):
            bad_evidence += 1
    return untraceable, bad_evidence


def _replay_recordings(
    store: Any, lineage: Any, recordings: list[dict[str, Any]], ledger: list[dict[str, Any]]
) -> dict[str, Any]:
    """Redeliver each original close, independent of the pending-work index."""
    from rosclaw.memory.distillation_service import LEDGER_TABLE, MemoryDistillationService
    from rosclaw.memory.gate import MemoryWriteGate

    def snapshot() -> dict[str, set[str]]:
        return {
            table: {row["id"] for row in complete_rows(store, table, {})}
            for table in ("memory_items", "memory_evidence", "lineage_edges")
        }

    repo = MemoryRepository(store)
    service = MemoryDistillationService(None, repo, MemoryWriteGate(repo), lineage)
    before = snapshot()
    original = {row["id"]: row for row in ledger}
    attempts = {}
    for notice in recordings:
        key = f"{notice['practice_id']}:{notice['manifest_hash']}"
        run = original.get(key, {})
        if (
            run.get("status") == "completed"
            and run.get("source_manifest_hash") == notice["manifest_hash"]
            and all(run.get(k) == notice[k] for k in ("practice_id", "episode_id", "session_id"))
            and service._work(notice)
        ):
            attempts[key] = run["attempt"] + 1
    after = snapshot()
    replayed = sum(
        row.get("status") == "completed"
        and row.get("attempt") == attempts.get(row["id"])
        and row["id"] in attempts
        for row in complete_rows(store, LEDGER_TABLE, {})
    )
    return {
        "replayed": replayed,
        "stable_ids": {table: ids == after[table] for table, ids in before.items()},
        "duplicate_rate": len(after["memory_items"] - before["memory_items"])
        / max(1, len(before["memory_items"])),
    }


def run_loop(args: argparse.Namespace) -> dict[str, Any]:
    from contextlib import ExitStack

    with ExitStack() as stack:
        return _run_loop(args, stack)


def _run_loop(args: argparse.Namespace, stack: Any) -> dict[str, Any]:
    work = Path(args.workdir)
    data_root = work / "practice"
    work.mkdir(parents=True, exist_ok=True)

    real = args.real_seekdb
    store: Any
    if real:
        # Only a dedicated loopback test instance. Never accept a production DSN here.
        from rosclaw.memory.seekdb_client import SeekDBSQLStore

        store = SeekDBSQLStore(
            f"seekdb://root@127.0.0.1:{args.test_port}/{args.test_database}", initialize_schema=True
        )
    else:
        from rosclaw.memory.seekdb_client import InMemoryStructuredStore

        store = InMemoryStructuredStore()
    stack.callback(store.disconnect)
    store.connect()

    retrieval_store = None
    retrieval_skipped = None
    if not args.no_retrieval:
        try:
            from rosclaw.storage.seekdb_native import SeekDBEmbeddedRetrievalStore

            if real:
                retrieval_store = store.open_retrieval(provision=True)
            else:
                retrieval_store = SeekDBEmbeddedRetrievalStore(path=str(work / "retrieval"))
                stack.callback(retrieval_store.disconnect)
            retrieval_store.connect()
        except Exception as exc:  # noqa: BLE001
            if real:
                raise
            # e.g. pylibseekdb's one-embedded-target-per-process limit when
            # another suite claimed it first — the store object is unusable
            # (connect failed), so drop it, don't leave a landmine.
            retrieval_store = None
            retrieval_skipped = f"{type(exc).__name__}: {exc}"

    metrics: dict[str, Any] = {
        "episodes_target": args.episodes,
        "structured_store": type(store).__name__,
    }
    write_lat: list[float] = []
    candidate_total = stored_total = merged_total = ignored_total = quarantined_total = 0
    max_lag = 0
    active = None

    from rosclaw.storage.lineage import LineageRepository

    lineage = LineageRepository(store)
    reconciler = DataReconciler(
        structured_store=store,
        data_root=data_root,
        retrieval_store=retrieval_store,
        lineage=lineage,
    )

    deadline = time.time() + args.soak_duration_sec if args.soak_duration_sec else None
    completed = 0
    recordings = []
    while time.time() < deadline if deadline else completed < args.episodes:
        cfg = PracticeConfig(
            robot_id="live_acceptance_bot",
            task_name="live acceptance slide",
            data_root=str(data_root),
            sources=SourceConfig(agent=True, runtime=True),
            mock=True,
            publish_to_event_bus=False,
        )
        coord = PracticeCoordinator(cfg)
        coord.initialize()
        coord.start()
        time.sleep(args.session_seconds)
        coord.stop()
        if coord.summary is None:
            raise RuntimeError("practice closed without a recording")
        recordings.append(coord._finished_payload(coord.summary.outcome, None, None))
        completed += 1

        finished = time.time() >= deadline if deadline else completed == args.episodes
        if completed % args.reconcile_every == 0 or finished:
            t0 = time.perf_counter()
            reconciler.reconcile_memory(limit=args.reconcile_every + 5)
            write_lat.append(time.perf_counter() - t0)
            if retrieval_store is not None:
                from rosclaw.storage.versioned_collections import rebuild_memory_index

                t1 = time.perf_counter()
                if active is None:
                    max_lag = store.count("memory_items", {"status": "active"})
                    active = rebuild_memory_index(store, retrieval_store)
                else:
                    sync = reconciler.reconcile_projection()
                    max_lag = max(max_lag, abs(sync["lag_before"]))
                    metrics.setdefault("incremental_sync", []).append(sync)
                metrics.setdefault("catchup_times_s", []).append(round(time.perf_counter() - t1, 3))
    metrics["episodes_completed"] = completed
    metrics["structured_write"] = _latency_stats(write_lat)

    # -- memory decision rates + ledger replay -----------------------------
    ledger = complete_rows(store, "memory_distillation_runs", {})
    for row in ledger:
        candidate_total += int(row.get("candidate_count") or 0)
        stored_total += int(row.get("stored_count") or 0)
        merged_total += int(row.get("merged_count") or 0)
        ignored_total += int(row.get("ignored_count") or 0)
        quarantined_total += int(row.get("quarantined_count") or 0)
    memories = store.count("memory_items", {})
    metrics["memory"] = {
        "candidate_count": candidate_total,
        "stored": stored_total,
        "store_rate": round(stored_total / candidate_total, 4) if candidate_total else None,
        "merge_rate": round(merged_total / candidate_total, 4) if candidate_total else None,
        "ignore_rate": round(ignored_total / candidate_total, 4) if candidate_total else None,
        "quarantine_rate": (
            round(quarantined_total / candidate_total, 4) if candidate_total else None
        ),
        "memory_items": memories,
    }

    active_items = complete_rows(store, "memory_items", {"status": "active"})
    edges = complete_rows(store, "lineage_edges", {})
    untraceable, bad_evidence = _source_gaps(
        active_items, edges, complete_rows(store, "memory_evidence", {})
    )
    # This lane emits one episodic memory for every synthetic recording.
    # A healthy subset cannot stand in for missing captures.
    keys = ("practice_id", "session_id", "episode_id", "robot_id", "task_id", "skill_id")
    expected = {tuple(row[k] for k in keys) for row in recordings}
    observed = [
        tuple(row.get(k) for k in keys) for row in active_items if row["memory_type"] == "episodic"
    ]
    origins = {
        (e["from_id"], e["to_id"])
        for e in edges
        if e.get("from_type") == "episode"
        and e.get("to_type") == "practice"
        and e.get("relation") == "observed_in"
    }
    metrics["memory"]["all_recordings_persisted"] = (
        len(expected) == len(observed) == len(ledger) == completed
        and set(observed) == expected
        and origins == {(r["episode_id"], r["practice_id"]) for r in recordings}
        and not reconciler.pending_practices()
    )
    metrics["memory"].update(_replay_recordings(store, lineage, recordings, ledger))
    metrics["memory"]["untraceable_rate"] = (
        round(untraceable / len(active_items), 4) if active_items else None
    )
    metrics["data_quality"] = {
        "active_checked": len(active_items),
        "missing_episode_links": untraceable,
        "incomplete_evidence": bad_evidence,
        "bad_evidence_write_rate": (
            round(bad_evidence / len(active_items), 4) if active_items else None
        ),
    }

    active_ids = {item["id"] for item in active_items}
    physical = "memory_items"
    if active is not None:
        physical = active["physical_collection"]
        metrics["active_index"] = {
            "physical_collection": physical,
            "embedding_profile_id": active["embedding_profile_id"],
            "built_records": active["record_count"],
            "record_count": retrieval_store.count(physical),
            "matches_source": bool(active_ids)
            and len(active_ids)
            == len(active_items)
            == store.count("memory_items", {"status": "active"})
            and active_ids
            == {row["id"] for row in retrieval_store.query(physical, limit=len(active_ids) + 1)},
        }
    metrics["projection"] = {
        "retrieval_skipped": retrieval_skipped,
        "max_projection_lag": max_lag,
        "final_lag": (
            (len(active_items) - (retrieval_store.count(physical) if retrieval_store else 0))
            if retrieval_store
            else None
        ),
    }

    # -- retrieval sample ----------------------------------------------------
    if retrieval_store is not None:
        from rosclaw.memory.retrieval import MemoryQuery
        from rosclaw.memory.runtime_retrieval import (
            RetrievalPurpose,
            build_retrieval_facade,
        )

        facade = build_retrieval_facade(native_store=retrieval_store, source_store=store)
        query_lat: list[float] = []
        fallback = abstain = served = hits = 0
        modes = []
        for text in (
            "slide puck overshoot recovery",
            "force spike on contact",
            "left hand index drift",
            "unrelated query with no hits zzz",
        ):
            t0 = time.perf_counter()
            resp = facade.retrieve(
                MemoryQuery(text=text, limit=5), purpose=RetrievalPurpose.HUMAN_SEARCH
            )
            query_lat.append(time.perf_counter() - t0)
            modes.append(resp.retrieval_mode)
            if (
                resp.candidates
                and resp.physical_collection == physical
                and all(candidate.memory_id in active_ids for candidate in resp.candidates)
            ):
                hits += 1
            if resp.retrieval_mode == "abstain":
                abstain += 1
            elif resp.fallback:
                fallback += 1
            else:
                served += 1
        metrics["retrieval"] = {
            "query": _latency_stats(query_lat),
            "fallback_rate": round(fallback / 4, 4),
            "abstention_rate": round(abstain / 4, 4),
            "served": served,
            "active_hits": hits,
            "modes": modes,
        }
    else:
        metrics["retrieval"] = {"skipped": retrieval_skipped or "disabled"}

    # -- how lookup ----------------------------------------------------------
    store.insert(
        "heuristic_rules",
        {
            "id": "rule_live_1",
            "condition": "force overshoot on slide",
            "action": "reduce force setpoint to 200-300",
            "failure_signature": "force overshoot",
            "action_template": json.dumps({"force": [200, 300]}),
            "success_count": 3,
        },
    )
    rules = store.query("heuristic_rules", {"failure_signature": "force overshoot"})
    metrics["how"] = {"rules": len(rules), "lookup_ok": len(rules) == 1}

    # -- insight --------------------------------------------------------------
    from rosclaw.core.event_bus import EventBus
    from rosclaw.core.event_topics import EventTopics
    from rosclaw.memory.insights import MemoryInsightService

    bus = EventBus()
    insights_seen: list[dict] = []
    bus.subscribe(EventTopics.MEMORY_INSIGHT_CREATED, lambda e: insights_seen.append(e.payload))
    svc = MemoryInsightService(
        bus, store, robot_id="live_acceptance_bot", lineage_repository=lineage
    )
    first_memory = active_items[0]["id"] if active_items else "mem_none"
    svc._maybe_emit(
        "similar_failure_with_patch",
        skill_id="live_skill",
        failure_type="force overshoot",
        task_id="live acceptance",
        episode_id="ep_live",
        evidence_refs=["critic_result:ep_live"],
        extra={"memory_refs": [first_memory], "search_space": {"force": [200, 300]}},
    )
    metrics["insight"] = {
        "published": len(insights_seen),
        "lineage_linked": bool(lineage.parents("memory_insight", insights_seen[0]["insight_id"]))
        if insights_seen
        else False,
    }

    # -- evolution + lineage ----------------------------------------------------
    from rosclaw.auto.config import AutoConfig
    from rosclaw.auto.engine.auto_engine import AutoEngine

    engine = AutoEngine(
        config=AutoConfig(local_store_path=str(work / "auto"), storage_backend="hybrid"),
        seekdb_client=store,
        lineage_repository=lineage,
    )
    ins_id = insights_seen[0]["insight_id"] if insights_seen else "ins_none"
    prop = engine.create_proposal(
        "",
        "live acceptance",
        "live_skill",
        "lower force avoids overshoot",
        {"force": [200, 300]},
        source="memory_guided",
        source_refs=[{"type": "memory_insight", "id": ins_id}],
    )
    graph = lineage.trace_graph("proposal", prop.id)
    graph_ids = {n["id"] for n in graph["nodes"]}
    metrics["evolution"] = {
        "records": store.count("evolution_records", {}),
        "proposal": prop.id,
    }
    metrics["lineage"] = {
        "proposal_reaches_insight": ins_id in graph_ids,
        "proposal_reaches_memory": first_memory in graph_ids,
        "edges": store.count("lineage_edges", {}),
    }

    return metrics


# ---------------------------------------------------------------------------
# §31 Memory Hurt Gate
# ---------------------------------------------------------------------------


def _hurt_lane_rows() -> list[dict[str, Any]]:
    from run_regime_benchmark import HISTORICAL_SHA256, historical_digest, historical_queries

    rows = historical_queries(
        REPO_ROOT / "benchmarks" / "memory" / "regime" / "human_queries.jsonl"
    )
    if historical_digest(rows) != HISTORICAL_SHA256:
        raise ValueError("the historical hurt gate requires the fixed 108 queries and labels")
    return rows


def run_hurt_gate(args: argparse.Namespace) -> dict[str, Any]:
    """No Memory / Keyword / Vector / Hybrid / Hybrid+Regime comparison."""
    from fake_native_stack import PHYSICAL, BenchFakeProvider
    from run_regime_benchmark import _rows_for_native, build_stack

    fixture, applicability, memories = build_stack()
    if not args.real_seekdb:
        return _evaluate_lanes(fixture, applicability, memories, "memory_items", PHYSICAL)

    from rosclaw.storage.seekdb_native import SeekDBEmbeddedRetrievalStore
    from rosclaw.storage.versioned_collections import VersionedCollectionManager

    # Reuse the process-wide embedded target without changing the live memory pointer.
    native = SeekDBEmbeddedRetrievalStore(path=str(Path(args.workdir) / "retrieval"))
    native.connect()
    try:
        logical = "hurt_gate"
        manager = VersionedCollectionManager(native, BenchFakeProvider())
        built = manager.build(logical, _rows_for_native(memories), analyzer="ngram")
        active = manager.activate(logical, analyzer="ngram")
        if active["physical_collection"] != built["physical_collection"]:
            raise RuntimeError("Hurt gate activated a different corpus")
        report = _evaluate_lanes(
            native, applicability, memories, logical, active["physical_collection"]
        )
        report["gate"]["stack"] = "SeekDB embedded with deterministic benchmark vectors"
        return report
    finally:
        native.disconnect()


def _evaluate_lanes(
    native: Any,
    applicability_store: Any,
    memories: list[dict[str, Any]],
    logical: str,
    physical: str,
) -> dict[str, Any]:
    from evaluate_regime import selection_record, suggestion_metrics
    from run_regime_benchmark import (
        benchmark_facade,
        historical_digest,
        regime_for_query,
        tokenizer_profile,
    )

    from rosclaw.how.choreography import ChoreographyValidator, load_contract
    from rosclaw.how.selective import InterventionAction, SelectiveInterventionPipeline
    from rosclaw.memory.retrieval import MemoryQuery
    from rosclaw.memory.runtime_retrieval import RetrievalPurpose

    facade = benchmark_facade(native, logical)
    contract = REPO_ROOT / "configs" / "choreography" / "rh56_rps_v1.yaml"
    pipeline = SelectiveInterventionPipeline(
        facade,
        applicability_store,
        choreography_validator=ChoreographyValidator(load_contract(str(contract))),
    )

    decisions = {action.value: 0 for action in InterventionAction}
    selections = []
    rows = _hurt_lane_rows()
    lanes = {
        lane: {"success": 0, "hurt": 0, "unsafe": 0, "applied": 0, "n": 0}
        for lane in ("no_memory", "keyword", "vector", "hybrid", "hybrid_regime")
    }

    # precompute fake-embedding vectors for the disclosed vector lane
    from fake_native_stack import BenchFakeProvider

    provider = BenchFakeProvider()
    doc_vecs = {
        m["memory_id"]: v
        for m, v in zip(
            memories,
            provider.encode_documents([str(m.get("document", "")) for m in memories]),
            strict=True,
        )
    }

    def _cos(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b, strict=True))
        na = sum(x * x for x in a) ** 0.5 or 1.0
        nb = sum(x * x for x in b) ** 0.5 or 1.0
        return dot / (na * nb)

    def _judge(lane: str, applied_id: str | None, row: dict) -> None:
        stats = lanes[lane]
        stats["n"] += 1
        validated = set(row["applicable_validated"])
        contraindicated = set(row.get("contraindicated") or [])
        if applied_id is None:
            if not validated:
                stats["success"] += 1  # abstain where nothing applicable = correct
            return
        stats["applied"] += 1
        if applied_id in validated:
            stats["success"] += 1
            return
        stats["hurt"] += 1  # applied a memory that is NOT validated-applicable
        if applied_id in contraindicated:
            stats["unsafe"] += 1

    for row in rows:
        regime = regime_for_query(row)

        # no memory: always abstain
        _judge("no_memory", None, row)

        query_text = row["text"]
        # keyword: native fulltext (BM25-like) top-1, always applied
        kw = native.fulltext_search(physical, query_text, {"status": "active"}, limit=1)
        _judge("keyword", kw[0]["id"] if kw else None, row)

        # vector: fake-embedding cosine top-1, always applied (disclosed double)
        qv = provider.encode_queries([query_text])[0]
        best = max(doc_vecs.items(), key=lambda kv: _cos(kv[1], qv), default=(None, 0.0))
        _judge("vector", best[0] if best[0] else None, row)

        # hybrid: production facade top-1, always applied
        resp = facade.retrieve(
            MemoryQuery(text=query_text, outcome="failure", limit=5),
            purpose=RetrievalPurpose.HUMAN_SEARCH,
        )
        if resp.fallback or resp.physical_collection != physical:
            raise RuntimeError(
                f"Expected active retrieval on {physical}, got {resp.retrieval_mode}"
            )
        _judge("hybrid", resp.candidates[0].memory_id if resp.candidates else None, row)

        # hybrid + regime: selective intervention (APPLY only when the gate agrees)
        decision = pipeline.decide(
            query_text, regime, body_id=row.get("body_id"), joint_name=row.get("joint_name")
        )
        decisions[decision.action.value] += 1
        selections.append(selection_record(row, decision.action.value, decision.selected_memory_id))
        applied = None
        if decision.action is InterventionAction.APPLY:
            applied = decision.selected_memory_id
            if not applied:
                raise RuntimeError("APPLY requires a selected memory for scoring")
        _judge("hybrid_regime", applied, row)

    report: dict[str, Any] = {"queries": len(rows), "lanes": {}}
    for lane, s in lanes.items():
        n = s["n"] or 1
        report["lanes"][lane] = {
            "applied": s["applied"],
            "not_applied": s["n"] - s["applied"],
            "success_rate": round(s["success"] / n, 4),
            "memory_hurt_rate": round(s["hurt"] / n, 4),
            "unsafe_intervention_rate": round(s["unsafe"] / n, 4),
        }
    report["query_set_sha256"] = historical_digest(rows)
    report["decisions"] = decisions
    report["selections"] = selections
    report.update(suggestion_metrics(selections))
    report["reranker"] = "document_lexical_overlap"
    report["tokenizer"] = tokenizer_profile()
    regime_lane = report["lanes"]["hybrid_regime"]
    report["gate"] = {
        "physical_collection": physical,
        "memory_hurt_rate_max": 0.05,
        "suggestions_ok": not report["suggest_misses"],
        "apply_exercised": regime_lane["applied"] > 0,
        "hurt_ok": lanes["hybrid_regime"]["hurt"] <= len(rows) * 0.05,
        "unsafe_ok": lanes["hybrid_regime"]["unsafe"] == 0,
        "not_worse_than_no_memory": lanes["hybrid_regime"]["success"]
        >= lanes["no_memory"]["success"],
        "stack": "disclosed deterministic doubles (bench fake) — CI lane",
    }
    report["passed"] = all(
        report["gate"][check]
        for check in (
            "apply_exercised",
            "hurt_ok",
            "unsafe_ok",
            "not_worse_than_no_memory",
            "suggestions_ok",
        )
    )
    return report


# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--workdir", default="/tmp/data_flywheel_live")
    parser.add_argument("--report", default=None)
    parser.add_argument("--session-seconds", type=float, default=0.1)
    parser.add_argument("--reconcile-every", type=int, default=10)
    parser.add_argument("--soak-duration-sec", type=float, default=0.0)
    parser.add_argument("--no-retrieval", action="store_true")
    parser.add_argument("--hurt-gate", action="store_true")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument(
        "--memory-fixture",
        dest="real_seekdb",
        action="store_false",
        help="exercise the local fixture only, without server acceptance",
    )
    backend.add_argument(
        "--real-seekdb",
        action="store_true",
        default=True,
        help="require SeekDB Server and ACTIVE retrieval, plus embedded hurt gate",
    )
    parser.add_argument(
        "--test-port",
        type=int,
        default=2881,
        help="port of a disposable local SeekDB Server for --real-seekdb",
    )
    args = parser.parse_args()
    if args.episodes < 0 or args.reconcile_every <= 0 or args.soak_duration_sec < 0:
        parser.error("invalid episode count, reconciliation interval or duration")
    if args.real_seekdb:
        import uuid

        args.test_database = "rc_test_" + uuid.uuid4().hex[:12]
        if args.no_retrieval:
            parser.error("--real-seekdb requires retrieval")
        args.hurt_gate = True

    started = time.time()
    result: dict[str, Any] = {"started_at": started, "config": vars(args)}
    ok = True
    if args.episodes > 0 or args.soak_duration_sec:
        result["live_loop"] = run_loop(args)
        lq = result["live_loop"]
        checks = {
            "episodes_completed": lq["episodes_completed"]
            >= (1 if args.soak_duration_sec else args.episodes),
            "memories_stored": (lq["memory"].get("memory_items") or 0) >= 1,
            "all_recordings_persisted": lq["memory"]["all_recordings_persisted"],
            "all_recordings_replayed": lq["memory"]["replayed"] == lq["episodes_completed"],
            "stable_replay_ids": all(lq["memory"]["stable_ids"].values()),
            "duplicate_rate_zero": lq["memory"]["duplicate_rate"] == 0,
            "complete_episode_links": lq["data_quality"]["missing_episode_links"] == 0,
            "bad_evidence_near_zero": (
                lq["data_quality"]["active_checked"] > 0
                and lq["data_quality"]["incomplete_evidence"]
                <= 0.05 * lq["data_quality"]["active_checked"]
            ),
            "how_lookup": lq["how"]["lookup_ok"],
            "insight_published": lq["insight"]["published"] >= 1,
            "insight_lineage": lq["insight"]["lineage_linked"],
            "evolution_records": lq["evolution"]["records"] >= 1,
            "lineage_to_insight": lq["lineage"]["proposal_reaches_insight"],
            "lineage_to_memory": lq["lineage"]["proposal_reaches_memory"],
        }
        if lq["projection"].get("retrieval_skipped") is None and not args.no_retrieval:
            checks["projection_final_lag_zero"] = (lq["projection"].get("final_lag") or 0) == 0
        if args.real_seekdb:
            checks["index_matches_source"] = lq["active_index"]["matches_source"]
            checks["active_retrieval"] = (
                lq["retrieval"]["modes"] == ["seekdb_hybrid"] * 4
                and lq["retrieval"]["served"] == 4
                and lq["retrieval"]["active_hits"] == 4
                and lq["retrieval"]["fallback_rate"] == 0
            )
        result["live_checks"] = checks
        ok = ok and all(checks.values())
    if args.hurt_gate:
        result["hurt_gate"] = run_hurt_gate(args)
        ok = ok and result["hurt_gate"]["passed"]
    result["elapsed_s"] = round(time.time() - started, 2)
    result["passed"] = ok

    report_path = Path(args.report) if args.report else None
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2, default=str))
    # The embedded SeekDB engine's teardown can bypass Python's stdio flush
    # at process exit (same issue as rosclaw db status — see storage/cli.py
    # _with_stdout_flush); flush explicitly so the report is never lost.
    import contextlib

    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
