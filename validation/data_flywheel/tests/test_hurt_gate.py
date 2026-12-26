"""DF-20 (phase-II §31): Memory Hurt Gate — the retrieval must not make
the robot worse.

Runs the five-lane comparison (No Memory / Keyword / Vector / Hybrid /
Hybrid + Body/Regime) over the regime fixture corpus and asserts the P0
gate: Hybrid+Regime hurt ≤ 5%, unsafe = 0, not worse than No Memory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "memory" / "regime"))
sys.path.insert(0, str(REPO_ROOT / "validation" / "data_flywheel" / "scripts"))

from run_live_acceptance import run_hurt_gate  # noqa: E402


def _report():
    return run_hurt_gate(argparse.Namespace(real_seekdb=False))


def test_hurt_gate_p0_passes():
    report = _report()
    regime = report["lanes"]["hybrid_regime"]
    assert regime["memory_hurt_rate"] <= 0.05, report
    assert regime["unsafe_intervention_rate"] == 0.0, report
    assert regime["success_rate"] >= report["lanes"]["no_memory"]["success_rate"]
    assert report["passed"] is True


def test_hurt_gate_ungated_lanes_actually_hurt():
    """The gate is meaningful: ungated lanes must demonstrably hurt.

    If keyword/hybrid ever stop hurting, either the corpus lost its
    counter-regime traps or the lane wiring broke — the gate would be
    asserting nothing.
    """
    report = _report()
    assert report["lanes"]["keyword"]["memory_hurt_rate"] > 0.2, report
    assert report["lanes"]["hybrid"]["memory_hurt_rate"] > 0.2, report


def test_hurt_gate_is_deterministic():
    a, b = _report(), _report()
    assert a["lanes"] == b["lanes"]


def test_requested_real_gate_propagates_engine_failure(tmp_path, monkeypatch):
    import pytest

    from rosclaw.storage.seekdb_native import SeekDBEmbeddedRetrievalStore

    def unavailable(self):
        raise RuntimeError("test engine unavailable")

    monkeypatch.setattr(SeekDBEmbeddedRetrievalStore, "connect", unavailable)
    with pytest.raises(RuntimeError, match="test engine unavailable"):
        run_hurt_gate(argparse.Namespace(real_seekdb=True, workdir=str(tmp_path)))


def test_gate_discloses_when_it_abstains_and_rejects_empty_corpus(monkeypatch):
    import run_live_acceptance

    report = _report()
    assert report["lanes"]["no_memory"]["not_applied"] == report["queries"]
    assert 0 < report["decisions"]["APPLY"] == report["lanes"]["hybrid_regime"]["applied"]
    assert sum(report["decisions"].values()) == report["queries"]
    for lane in report["lanes"].values():
        assert lane["applied"] + lane["not_applied"] == report["queries"]
    monkeypatch.setattr(run_live_acceptance, "_hurt_lane_rows", lambda: [])
    assert not _report()["passed"]


def test_nonempty_all_abstain_does_not_pass(monkeypatch):
    from types import SimpleNamespace

    from rosclaw.how.selective import InterventionAction, SelectiveInterventionPipeline

    monkeypatch.setattr(
        SelectiveInterventionPipeline,
        "decide",
        lambda *a, **kw: SimpleNamespace(
            action=InterventionAction.ABSTAIN, selected_memory_id=None
        ),
    )
    result = _report()
    assert result["queries"] > 0
    assert result["gate"]["hurt_ok"]
    assert not result["gate"]["apply_exercised"]
    assert not result["passed"]


def test_observed_only_memory_never_counts_as_validated(monkeypatch):
    from types import SimpleNamespace

    import run_live_acceptance
    from fixture_corpus import queries

    from rosclaw.how.selective import InterventionAction, SelectiveInterventionPipeline

    cold = next(q for q in queries() if q["query_id"] == "q_cold_middle_jnr")
    assert cold["applicable"] and not cold["applicable_validated"]
    monkeypatch.setattr(run_live_acceptance, "_hurt_lane_rows", lambda: [cold])
    monkeypatch.setattr(
        SelectiveInterventionPipeline,
        "decide",
        lambda *a, **kw: SimpleNamespace(
            action=InterventionAction.APPLY, selected_memory_id=cold["applicable"][0]
        ),
    )
    report = _report()
    assert report["lanes"]["no_memory"]["success_rate"] == 1.0
    assert report["lanes"]["hybrid_regime"]["memory_hurt_rate"] == 1.0
    assert not report["passed"]


def test_unavailable_human_queries_do_not_silently_reduce_the_gate(monkeypatch, tmp_path):
    import pytest
    import run_live_acceptance

    monkeypatch.setattr(run_live_acceptance, "REPO_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        run_live_acceptance._hurt_lane_rows()


def test_wrong_or_missing_suggestion_fails_even_when_apply_lane_is_unchanged(monkeypatch):
    from types import SimpleNamespace

    import run_live_acceptance
    from fixture_corpus import queries

    from rosclaw.how.selective import InterventionAction, SelectiveInterventionPipeline

    rows = {r["query_id"]: r for r in queries()}
    hot, cold = rows["q_hot_middle_jnr"], rows["q_cold_middle_jnr"]
    second = dict(hot, query_id="another-hot", text="another failure")
    monkeypatch.setattr(run_live_acceptance, "_hurt_lane_rows", lambda: [hot, second, cold])
    target = hot["applicable_validated"][0]
    assert target in cold["contraindicated"]

    def replay(text, selected):
        def decide(self, prompt, *args, **kwargs):
            if prompt == text:
                return SimpleNamespace(
                    action=InterventionAction.SUGGEST, selected_memory_id=selected
                )
            if prompt == hot["text"]:
                return SimpleNamespace(action=InterventionAction.APPLY, selected_memory_id=target)
            return SimpleNamespace(action=InterventionAction.ABSTAIN, selected_memory_id=None)

        monkeypatch.setattr(SelectiveInterventionPipeline, "decide", decide)
        return _report()

    clean = replay(second["text"], target)
    assert clean["passed"]
    for row, selected in (
        (cold, target),
        (cold, cold["applicable"][0]),
        (second, None),
        (second, "wrong-source"),
    ):
        report = replay(row["text"], selected)
        assert report["lanes"] == clean["lanes"]
        assert not report["passed"], (row["query_id"], selected)
        assert not report["gate"]["suggestions_ok"]
        assert report["suggest_misses"] == [row["query_id"]]
        assert report["suggest_precision"] == 0
    assert clean["suggest_precision"] == 1 and not clean["suggest_misses"]


def test_hurt_gate_replays_the_measured_context_and_exposes_each_decision(monkeypatch):
    import run_live_acceptance
    from fixture_corpus import queries
    from run_regime_benchmark import run_queries

    hot = next(q for q in queries() if q["query_id"] == "q_hot_middle_jnr")
    cold = dict(hot, query_id="cooler", temperature_c=30.0, session_elapsed_sec=15.0)
    rows = [hot, cold]
    expected = run_queries(rows)
    assert [r["decision"] for r in expected] == ["APPLY", "ABSTAIN"]
    monkeypatch.setattr(run_live_acceptance, "_hurt_lane_rows", lambda: rows)
    report = _report()
    assert report["decisions"]["APPLY"] == 1
    assert report["suggest_precision"] is None
    assert report["gate"]["suggestions_ok"]
    assert report["selections"] == [
        {k: r[k] for k in ("query_id", "decision", "selected_memory_id", "suggest_correct")}
        for r in expected
    ]
