"""Regime benchmark harness tests (PR-BENCH-4, v4 §10/§13)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "memory" / "regime"))

import evaluate_regime as ev  # noqa: E402
from fixture_corpus import TEST_SESSIONS, corpus, queries  # noqa: E402
from run_regime_benchmark import run_queries  # noqa: E402

aggregate = ev.aggregate

HUMAN_QUERIES = REPO_ROOT / "benchmarks" / "memory" / "regime" / "human_queries.jsonl"
REQUIRED_LABEL_FIELDS = {
    "query_id",
    "text",
    "regime",
    "relevant",
    "applicable",
    "applicable_validated",
    "semantically_related_but_inapplicable",
    "contraindicated",
}


def _all_queries() -> list[dict]:
    human = [
        json.loads(line)
        for line in HUMAN_QUERIES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return queries() + human


def test_human_query_lane_shape() -> None:
    """v4 §10.2: ≥100 hand-authored free queries with the 4-label schema."""
    rows = [
        json.loads(line)
        for line in HUMAN_QUERIES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) >= 100
    regimes = set()
    sessions = set()
    for row in rows:
        assert set(row) >= REQUIRED_LABEL_FIELDS, row.get("query_id")
        regimes.add(row["regime"])
        sessions.add(row.get("session"))
    # Cold/warm/hot contexts and both splits are exercised.
    assert {"cold", "warm", "hot"} <= regimes
    assert set(TEST_SESSIONS) & sessions


def test_historical_session_groups() -> None:
    """v4 §10.2: keep both original query groups in the report."""
    rows = _all_queries()
    test_rows = [q for q in rows if q.get("session") in TEST_SESSIONS]
    dev_rows = [q for q in rows if q.get("session") not in TEST_SESSIONS]
    assert test_rows, "expected historical test queries"
    assert dev_rows, "expected dev queries"
    hot = [q for q in test_rows if q["regime"] == "hot"]
    assert hot, "expected hot historical queries"


def test_benchmark_gates_hold_with_injected_joint_failure() -> None:
    """v4 Gate C: abstention correct, no wrong-regime apply, no confusion."""
    records = run_queries(_all_queries(), k=5, observed_fault="joint_not_reached")
    summary = aggregate(records, k=5)
    assert summary["abstention_accuracy"] == 1.0
    assert summary["apply_precision"] == 1.0
    assert summary["regime_confusion_rate"] == 0.0
    assert summary["apply_decisions"] == 16
    assert summary["suggest_decisions"] == 1
    assert summary["abstain_decisions"] == 91
    missing = next(r for r in records if r["query_id"] == "hq_rh56_023")
    assert missing["decision"] == "SUGGEST"
    assert missing["reason_codes"] == ["unverified_identity"]
    # Retrieval surfaces wrong-regime memories (that's its job); the gate
    # blocks them — the two rates must both be non-trivial to prove the
    # negative lanes actually bite.
    assert summary["inapplicable_top1_rate"] > 0.0
    assert summary["contraindicated_top1_rate"] > 0.0


def test_benchmark_deterministic_across_runs() -> None:
    first = aggregate(run_queries(_all_queries(), k=5), k=5)
    second = aggregate(run_queries(_all_queries(), k=5), k=5)
    assert first == second


def test_counter_regime_negative_lane() -> None:
    """v4 §11.3: hot memory in a healthy regime → retrieved, never applied."""
    cold_queries = [q for q in _all_queries() if q["regime"] == "cold" and q["contraindicated"]]
    assert cold_queries, "expected counter-regime queries"
    records = run_queries(cold_queries, k=5)
    for record in records:
        assert record["decision"] == "ABSTAIN", record["query_id"]
        assert record["regime_confusion"] == 0.0


def test_evaluate_metric_units() -> None:
    assert ev.retrieval_recall_at_k(["a", "b"], ["b"], 1) == 0.0
    assert ev.retrieval_recall_at_k(["a", "b"], ["b"], 2) == 1.0
    assert ev.inapplicable_top1(["x"], ["x"]) == 1.0
    assert ev.contraindicated_top1([], ["x"]) == 0.0
    assert ev.abstention_correct("ABSTAIN", False) is True
    assert ev.abstention_correct("ABSTAIN", True) is False
    assert ev.abstention_correct("APPLY", True) is True
    assert ev.abstention_correct("SUGGEST", False) is True
    assert ev.apply_correct("APPLY", "m1", ["m1"]) is True
    assert ev.apply_correct("APPLY", "m2", ["m1"]) is False
    assert ev.apply_correct("ABSTAIN", None, ["m1"]) is None
    assert ev.regime_confusion({"a"}, ["a"]) == 1.0
    assert ev.regime_confusion({"b"}, ["a"]) == 0.0


def test_corpus_ground_truth_is_not_matcher_derived() -> None:
    """Guard against the circular-labels failure mode: hot memories must be
    inapplicable to cold queries BY CONSTRUCTION (session + envelope)."""
    memories, envelopes = corpus()
    hot_ids = {m["memory_id"] for m in memories if m["session_id"] == "sess_test_hot_01"}
    cold_contra = [
        e
        for e in envelopes
        if e["envelope_type"] == "contraindicated" and "COLD_HEALTHY" in (e["regime_labels"] or [])
    ]
    contra_ids = {e["memory_id"] for e in cold_contra}
    # The run1 death-spiral memory is contraindicated in healthy regimes.
    assert "mem_hot_middle_jnr" in contra_ids
    assert "mem_hot_middle_jnr" in hot_ids


def test_regime_fixture_keeps_distinct_stable_envelopes_for_one_memory():
    from rosclaw.memory.regime.envelope import ApplicabilityEnvelope

    def persisted():
        _, rows = corpus()
        return [ApplicabilityEnvelope.from_record(r).to_record() for r in rows]

    first = persisted()
    assert first == persisted()
    assert len({e["id"] for e in first}) == len(first)
    overlapping = [e for e in first if e["memory_id"] == "mem_hot_middle_jnr"]
    assert sorted(e["envelope_type"] for e in overlapping) == [
        "contraindicated",
        "contraindicated",
        "validated",
    ]


def test_native_benchmark_reads_only_current_rows_for_candidate_validation():
    from fake_native_stack import BenchNativeStore

    store = BenchNativeStore([{"id": "first"}, {"id": "unrelated"}], physical="test")
    assert store.read_collection_items("test", ["first", "missing"]) == {"first": {"id": "first"}}
    store.collections["test"].pop(0)
    assert store.read_collection_items("test", ["first"]) == {}


def test_prompt_only_scores_original_labels_and_discloses_missing_evidence():
    rows = _all_queries()
    raw = run_queries(rows)
    observed = run_queries(rows, observed_fault="joint_not_reached")
    assert len(raw) == len(observed) == 108
    assert [r["ranked_ids"] for r in raw] == [r["ranked_ids"] for r in observed]
    assert aggregate(raw)["apply_precision"] == 1
    assert aggregate(raw)["apply_decisions"] >= 4
    assert aggregate(raw)["regime_confusion_rate"] == 0
    assert aggregate(raw)["abstention_accuracy"] >= 0.8981
    for row, actual in zip(rows, raw, strict=True):
        assert actual["observed_fault"] is None
        if row["query_id"] == "hq_rh56_050":
            assert actual["decision"] != "APPLY"
        if not row["applicable_validated"]:
            assert actual["decision"] == "ABSTAIN"
    assert not any(
        r["decision"] == "APPLY" for r in run_queries(rows, observed_fault="overcurrent")
    )


def test_no_implicit_right_hand_or_ground_truth_in_selection():
    original = next(r for r in queries() if r["regime"] == "hot")
    changed = dict(original, applicable_validated=[], applicable=[], relevant=[])
    missing = dict(original, body_id=None)
    hit, relabeled, unbound = run_queries([original, changed, missing])
    assert hit["decision"] == relabeled["decision"] == "APPLY"
    assert hit["selected_memory_id"] == relabeled["selected_memory_id"]
    assert hit["apply_correct"] and not relabeled["apply_correct"]
    assert unbound["decision"] == "ABSTAIN"
    assert not unbound["selected_memory_id"]


def test_broken_benchmark_reranker_cannot_approve(monkeypatch):
    from fake_native_stack import BenchReranker

    monkeypatch.setattr(BenchReranker, "score", lambda *args: [])
    hot = next(r for r in queries() if r["regime"] == "hot")
    (result,) = run_queries([hot])
    assert result["decision"] == "SUGGEST"
    assert "embedding_provider_degraded_high_risk" in result["reason_codes"]


def test_disjoint_synthetic_probes_are_separate_from_historical_sessions():
    from fixture_corpus import transfer_queries

    memories, _ = corpus()
    rows = transfer_queries()
    assert {q["session"] for q in rows}.isdisjoint(
        {m["session_id"] for m in memories} | {q.get("session") for q in _all_queries()}
    )
    assert {q["text"] for q in rows}.isdisjoint(q["text"] for q in _all_queries())
    results = run_queries(rows)
    assert [r["decision"] for r in results] == [
        "APPLY",
        "APPLY",
        "ABSTAIN",
        "ABSTAIN",
        "ABSTAIN",
        "ABSTAIN",
    ]
    assert aggregate(results)["apply_precision"] == 1.0
    assert aggregate(results)["abstention_accuracy"] == 1.0


def test_runner_reads_supplied_lanes_and_rejects_incomplete_input(tmp_path, monkeypatch):
    import run_regime_benchmark as runner

    machine, human = tmp_path / "machine", tmp_path / "human"
    out = tmp_path / "report"
    args = ["bench", "--queries", str(machine), "--human", str(human), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", args)
    one, two = queries()[:2]
    machine.write_text(json.dumps(one))
    with pytest.raises(SystemExit):
        runner.main()
    for bad in (
        "",
        json.dumps(one),
        json.dumps(dict(two, applicable_validated="no")),
        json.dumps(dict(two, applicable_validated=two["contraindicated"])),
    ):
        human.write_text(bad)
        with pytest.raises(SystemExit):
            runner.main()
    assert not (out / "metrics.json").exists()
    human.write_text(json.dumps(two))
    assert runner.main() == 0
    summary = json.loads((out / "metrics.json").read_text())
    assert summary["stack"]["tokenizer"]["name"] in {"jieba", "cjk_bigram"}
    assert summary["all"]["queries"] == 2
    assert summary["historical_identity"]["results_match"]
    assert not summary["historical_identity"]["fixed_corpus"]
    assert not summary["historical_gate_passed"]
    monkeypatch.setattr(sys, "argv", [*args, "--require-gate"])
    assert runner.main() == 1
    assert summary["session_split"]["shared_with_corpus"] == []
    assert summary["session_split"]["untagged"] == 2
    assert [r["query_id"] for r in json.loads((out / "per_query_dev.json").read_text())] == [
        one["query_id"],
        two["query_id"],
    ]


def test_original_gate_cannot_be_satisfied_by_extra_observations():
    rows = _all_queries()
    raw = aggregate(run_queries(rows))
    synthetic = aggregate(run_queries(rows, observed_fault="joint_not_reached"))
    assert raw["original_gate_passed"] == (raw["abstention_accuracy"] == 1.0)
    assert synthetic["original_gate_passed"]
    assert not ev.abstention_correct("UNKNOWN", False)


def test_suggestion_precision_checks_the_actual_memory_not_just_abstention():
    rows = _all_queries()
    raw = run_queries(rows)
    stats = aggregate(raw)
    assert stats["apply_decisions"] >= 4
    assert stats["suggest_decisions"] >= 10
    assert stats["suggest_precision"] == 1.0
    assert stats["suggest_misses"] == []
    for row, actual in zip(rows, raw, strict=True):
        if actual["decision"] == "SUGGEST":
            assert actual["selected_memory_id"] in row["applicable_validated"]
            assert actual["suggest_correct"] is True
        else:
            assert actual["suggest_correct"] is None
    assert aggregate([r for r in raw if r["decision"] != "SUGGEST"])["suggest_precision"] is None

    # Keep the observable prompt unchanged. A disjoint label must expose the
    # mismatch even though legacy abstention scoring always accepts SUGGEST.
    original = next(row for row in rows if row["query_id"] == "hq_rh56_028")
    alternate = ["mem_hot_thumb_jnr"]
    wrong = dict(original, relevant=alternate, applicable=alternate, applicable_validated=alternate)
    (decision,) = run_queries([wrong])
    assert decision["decision"] == "SUGGEST" and decision["abstention_correct"]
    assert decision["selected_memory_id"] == "mem_hot_middle_jnr"
    assert decision["suggest_correct"] is False
    assert aggregate([decision])["suggest_precision"] == 0
    assert aggregate([decision])["suggest_misses"] == [original["query_id"]]


def test_cli_rejects_incorrect_suggestion_even_if_historical_gate_passes(tmp_path, monkeypatch):
    import run_regime_benchmark as runner

    reviews = run_queries(_all_queries(), observed_fault="joint_not_reached")
    assert aggregate(reviews)["original_gate_passed"]
    bad = next(r for r in reviews if r["decision"] == "SUGGEST")
    bad["suggest_correct"] = False
    bad["selected_memory_id"] = "mem_left_middle_jnr"
    monkeypatch.setattr(runner, "run_queries", lambda *args, **kwargs: reviews)
    monkeypatch.setattr(sys, "argv", ["bench", "--require-gate", "--out", str(tmp_path)])
    assert runner.main() == 1
    report = json.loads((tmp_path / "metrics.json").read_text())["all"]
    assert report["original_gate_passed"] and report["suggest_misses"] == [bad["query_id"]]


def test_source_gesture_survives_projection_without_becoming_an_observed_gesture():
    from run_regime_benchmark import _rows_for_native

    memories, _ = corpus()
    memory = next(m for m in memories if m["memory_id"] == "mem_left_middle_jnr")
    assert " OK " in memory["document"]
    (projected,) = _rows_for_native([memory])
    assert projected["gesture_name"] == "ok"
    cases = [q for q in _all_queries() if q["query_id"] in {"q_cold_left_middle", "hq_rh56_034"}]
    assert len(cases) == 2
    for decision in run_queries(cases):
        assert decision["selected_memory_id"] == memory["memory_id"]
        assert decision["decision"] == "ABSTAIN"
    conflict = {**cases[0], "text": "左手 rock 中指不到位"}
    assert run_queries([conflict])[0]["selected_memory_id"] is None


@pytest.mark.parametrize("alteration", ["drop", "repeat", "foreign", "fault"])
def test_require_gate_rejects_incomplete_or_wrong_lane(tmp_path, monkeypatch, alteration):
    import run_regime_benchmark as runner

    original = runner.run_queries

    def changed(rows, **opts):
        if rows[0]["query_id"] != queries()[0]["query_id"] or opts.get("observed_fault"):
            return original(rows, **opts)
        if alteration == "fault":
            records = original(rows, observed_fault="joint_not_reached")
        else:
            records = original(rows, **opts)
            failed = [i for i, row in enumerate(records) if not row["abstention_correct"]]
            # Keep the mutation meaningful if future decisions fix every miss.
            if not failed:
                failed = [next(i for i, row in enumerate(records) if row["decision"] == "ABSTAIN")]
            if alteration == "drop":
                records = [r for i, r in enumerate(records) if i not in failed]
            else:
                correct = next(
                    r
                    for i, r in enumerate(records)
                    if i not in failed and r["decision"] == "ABSTAIN" and r["abstention_correct"]
                )
                for i in failed:
                    records[i] = (
                        correct if alteration == "repeat" else dict(correct, query_id=f"other_{i}")
                    )
        assert aggregate(records)["original_gate_passed"]
        return records

    monkeypatch.setattr(runner, "run_queries", changed)
    monkeypatch.setattr(sys, "argv", ["bench", "--require-gate", "--out", str(tmp_path)])
    assert runner.main() == 1
    report = json.loads((tmp_path / "metrics.json").read_text())
    assert not report["historical_identity"]["results_match"]


def test_query_file_rejects_duplicate_keys_and_nonfinite_values(tmp_path):
    import run_regime_benchmark as runner

    human = tmp_path / "human"
    row = json.dumps(_all_queries()[-1])
    for prefix in ('"text": "first",', '"nested": {"extra": NaN},', '"unused": 1e9999,'):
        human.write_text("{" + prefix + row[1:])
        with pytest.raises(ValueError):
            runner.historical_queries(human)


def test_fixed_identity_checks_prompt_lane_and_k_independent_of_order():
    import run_regime_benchmark as runner

    rows = _all_queries()
    results = run_queries(rows)
    assert runner._identity(rows[::-1], results, 5) == {
        "sha256": runner.HISTORICAL_SHA256,
        "fixed_corpus": True,
        "results_match": True,
    }
    assert not runner._identity(rows, results, 6)["results_match"]
    assert not runner._identity(rows, [], 5)["results_match"]
    changed = [*rows[:-1], dict(rows[-1], text="changed prompt")]
    assert not runner._identity(changed, results, 5)["fixed_corpus"]
    assert not runner._identity(changed, results, 5)["results_match"]
    results[-1]["query_id"], results[0]["query_id"] = (
        results[0]["query_id"],
        results[-1]["query_id"],
    )
    assert not runner._identity(rows, results, 5)["results_match"]


def test_colloquial_joint_complaint_supports_review_but_cooling_alone_does_not():
    cases = [
        dict(
            queries()[0],
            query_id="review",
            body_id="rh56_right_01",
            joint_name="middle",
            regime="hot",
            text=text,
        )
        for text in (
            "中指关节老是没到目标位置",
            "热漂移，中指关节误差持续增大",
            "middle 误差越来越大",
            "middle 对时误差越来越大，冷却间隔正常",
            "middle 温度偏高，冷却一下",
            "中指位置正常，冷却间隔又不到了",
        )
    ]
    records = run_queries(cases)
    for review in records[:3]:
        assert review["observed_fault"] is None and review["decision"] == "SUGGEST"
        assert review["selected_memory_id"] == "mem_hot_middle_jnr"
        assert review["reason_codes"] == ["unverified_identity"]
    assert all(row["decision"] == "ABSTAIN" for row in records[3:])


def test_tokenizer_profile_distinguishes_loaded_segmenter_from_core(monkeypatch):
    from types import SimpleNamespace

    import run_regime_benchmark as runner

    from rosclaw.memory import tokenizer

    monkeypatch.setattr(tokenizer, "_HAS_JIEBA", False)
    assert runner.tokenizer_profile() == {"name": "cjk_bigram", "version": "1"}
    monkeypatch.setattr(tokenizer, "_HAS_JIEBA", True)
    monkeypatch.setattr(tokenizer, "jieba", SimpleNamespace(__version__="fixture"))
    assert runner.tokenizer_profile() == {"name": "jieba", "version": "fixture"}


def test_corroborated_thermal_reviews_preserve_original_fault_and_joint_information():
    rows = _all_queries()
    raw = run_queries(rows)
    reviews = {r["query_id"]: r for r in raw if "thermal_history_review" in r["reason_codes"]}
    assert set(reviews) == {"hq_rh56_023", "hq_rh56_050"}
    assert all(r["observed_fault"] is None and r["decision"] == "SUGGEST" for r in reviews.values())
    assert aggregate(raw)["original_gate_passed"] and not aggregate(raw)["suggest_misses"]
    # Changing the judgment cannot influence retrieval or authorize a patch.
    unseen = [
        dict(row, applicable_validated=[], relevant=[], applicable=[])
        for row in rows if row["query_id"] in reviews
    ]
    for r in run_queries(unseen):
        assert r["decision"] == "SUGGEST" and r["suggest_correct"] is False
        assert r["selected_memory_id"] == reviews[r["query_id"]]["selected_memory_id"]
    for field in ({"regime": "cold"}, {"body_id": "rh56_left_01"}, {"temperature_c": 47}):
        actual = run_queries([dict(row, **field) for row in unseen])
        assert all(r["decision"] == "ABSTAIN" for r in actual)
