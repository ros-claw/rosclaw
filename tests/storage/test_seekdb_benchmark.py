"""Regression tests for release-gate measurements, independent of the SDK."""

from types import SimpleNamespace

import pytest

from validation.seekdb.benchmarks import seekdb_benchmark as bench


@pytest.mark.parametrize("wrong", [[], [{"id": "previous"}], [{}]])
def test_other_results_are_not_visible(wrong):
    ticks = iter([0, 0, 0.01, 2])
    assert bench.visibility_ms("current", lambda: wrong, 1, 0, clock=ticks.__next__) is None


def test_deadline_includes_query_and_requires_exact_id():
    rows = [{"id": "previous"}, {"id": "current"}]
    for elapsed, expected in [(0.005, 5), (1, None), (1.01, None)]:
        ticks = iter([0, 0, elapsed])
        assert bench.visibility_ms("current", lambda: rows, 1, 0, clock=ticks.__next__) == expected


def test_missing_index_result_fails_cli_even_if_fraction_rounds_to_one(monkeypatch):
    monkeypatch.setattr(
        bench.sys, "argv", ["bench", "--seekdb-path", "db", "--engine-label", "test"]
    )
    report = {"w2r": {"vector": {"n": 9999, "attempts": 10000, "visible_fraction": 1.0}}}
    monkeypatch.setattr(bench, "run_benchmark", lambda args: report)
    assert bench.main() == 1


def test_recall_counts_missing_and_duplicate_neighbors():
    collection = SimpleNamespace(
        distance="cosine",
        count=lambda: 3,
        get=lambda **kw: {"ids": ["a", "b", "c"], "embeddings": [[1, 0], [0, 1], [-1, 0]]},
        query=lambda **kw: {"ids": [["b", "b", "wrong"]] * len(kw["query_embeddings"])},
    )
    result = bench.vector_recall(collection, 3)
    assert result["recall_at_5"] == pytest.approx(1 / 3)


def test_boundary_ties_cannot_replace_a_closer_neighbor():
    collection = SimpleNamespace(
        distance="cosine",
        count=lambda: 6,
        get=lambda **kw: {"ids": list("abcdef"), "embeddings": [[1, 0]] + [[0, 1]] * 5},
        query=lambda **kw: {"ids": [list("bcdef")]},
    )
    assert bench.vector_recall(collection, 6)["recall_at_5"] == pytest.approx(29 / 30)


@pytest.mark.parametrize(
    "report", [{"restart_persistence": {"ok": False}}, {"recall": {"recall_at_5": 0}}]
)
def test_empty_recall_or_lost_restart_fails_cli(monkeypatch, report):
    monkeypatch.setattr(
        bench.sys, "argv", ["bench", "--seekdb-path", "db", "--engine-label", "test"]
    )
    monkeypatch.setattr(bench, "run_benchmark", lambda args: report)
    assert bench.main() == 1
