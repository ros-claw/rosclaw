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


def test_loading_benchmark_preserves_caller_import_order():
    import runpy
    import sys

    before = sys.path.copy()
    try:
        runpy.run_path(bench.__file__)
        assert sys.path == before
    finally:
        sys.path[:] = before


def test_source_cannot_claim_stamped_wheel(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        bench.sys,
        "argv",
        [
            "bench",
            "--seekdb-path",
            str(tmp_path / "database"),
            "--workdir",
            str(tmp_path / "report"),
            "--engine-label",
            "test",
            "--require-wheel-commit",
            "a" * 40,
        ],
    )
    with pytest.raises(SystemExit) as err:
        bench.main()
    assert err.value.code == 2
    assert "wheel provenance" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--sample-s", "0"),
        ("--settle-s", "nan"),
        ("--sample-s", "inf"),
        ("--corpus", "1"),
        ("--require-wheel-commit", "main"),
    ],
)
def test_invalid_measurements_rejected_before_connect(monkeypatch, flag, value):
    monkeypatch.setattr(
        bench.sys, "argv", ["bench", "--seekdb-path", "db", "--engine-label", "test", flag, value]
    )
    monkeypatch.setattr(bench, "run_benchmark", lambda args: pytest.fail("connected"))
    with pytest.raises(SystemExit) as err:
        bench.main()
    assert err.value.code == 2


@pytest.fixture
def measured(monkeypatch):
    monkeypatch.setattr(
        bench.sys, "argv", ["bench", "--seekdb-path", "db", "--engine-label", "test"]
    )
    report = {
        "query": {
            k: {"n": 50, "valid": 50} for k in ("metadata_filter", "bm25", "vector", "hybrid_rrf")
        },
        "recall": {"vectors": 2000, "queries": 50, "recall_at_5": 1.0, "k": 5},
        "w2r": {
            k: {"attempts": 20, "n": 20, "visible_fraction": 1.0, "missed_ids": []}
            for k in ("metadata", "bm25", "vector", "hybrid")
        },
        "restart_persistence": {"ok": True},
    }
    monkeypatch.setattr(bench, "run_benchmark", lambda args: report)
    return report


def test_complete_measurements_pass(measured):
    assert bench.main() == 0


@pytest.mark.parametrize("section", ["w2r", "query", "restart_persistence", "recall"])
def test_missing_section_fails(measured, section):
    del measured[section]
    assert bench.main() == 1


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("w2r", "metadata", {"n": 1, "attempts": 1, "visible_fraction": 1.0, "missed_ids": []}),
        ("w2r", "vector", {"n": 20, "attempts": 20, "visible_fraction": 1.0, "missed_ids": ["id"]}),
        ("query", "bm25", {"n": 50, "valid": 0}),
        ("query", "vector", {"n": 49, "valid": 49}),
        ("recall", "recall_at_5", True),
        ("recall", "recall_at_5", float("nan")),
        ("recall", "vectors", 2001),
        ("recall", "queries", 0),
        ("recall", "k", 1),
        ("restart_persistence", "ok", 1),
    ],
)
def test_inconsistent_measurements_fail(measured, section, key, value):
    measured[section][key] = value
    assert bench.main() == 1


@pytest.mark.parametrize(
    "kind,ids,ok",
    [
        ("metadata_filter", [1], True),
        ("metadata_filter", [0], False),
        ("bm25", [], False),
        ("vector", [99], False),
        ("vector", [0, 0], False),
        ("hybrid_rrf", [1, 3], False),
        ("hybrid_rrf", [1, 2], True),
    ],
)
def test_observed_hits_are_checked_against_original_inputs(kind, ids, ok):
    corpus = {row["id"]: row for row in bench.make_corpus(10)}
    # Returned metadata may itself be corrupt. Check the original corpus too.
    rows = [{"id": f"mem_{i:06d}", "outcome": "failure", "robot_id": "rh56_01"} for i in ids]
    assert bench.valid_hits(kind, rows, corpus) is ok


def test_wheel_check_requires_recorded_bytes_and_import_paths(tmp_path, monkeypatch):
    import base64
    import hashlib
    from pathlib import Path

    import rosclaw
    from rosclaw import version_diag
    from rosclaw.storage import seekdb_native

    root = tmp_path / "rosclaw"
    (root / "storage").mkdir(parents=True)
    stamp = root / "_build_stamp.json"
    stamp.write_text('{"commit":"' + "a" * 40 + '"}')
    for module, name in (
        (rosclaw, "__init__.py"),
        (version_diag, "version_diag.py"),
        (seekdb_native, "storage/seekdb_native.py"),
    ):
        path = root / name
        path.write_text(name)
        monkeypatch.setattr(module, "__file__", str(path))
    files = []
    for path in root.rglob("*"):
        if path.is_file():
            file = bench.importlib.metadata.PackagePath(path.relative_to(tmp_path))
            file.dist = SimpleNamespace(locate_file=lambda item: tmp_path / item)
            digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest())
            file.hash = SimpleNamespace(mode="sha256", value=digest.decode().rstrip("="))
            files.append(file)
    monkeypatch.setattr(
        bench.importlib.metadata, "distribution", lambda name: SimpleNamespace(files=files)
    )
    assert bench.runtime_provenance("a" * 40)["mode"] == "wheel"
    with pytest.raises(ValueError, match="stamp"):
        bench.runtime_provenance("b" * 40)
    shadow = tmp_path / "elsewhere.py"
    original = Path(seekdb_native.__file__)
    shadow.write_bytes(original.read_bytes())
    monkeypatch.setattr(seekdb_native, "__file__", str(shadow))
    with pytest.raises(ValueError, match="distribution"):
        bench.runtime_provenance("a" * 40)
    monkeypatch.setattr(seekdb_native, "__file__", str(original))
    original.write_text("changed")
    with pytest.raises(ValueError, match="RECORD"):
        bench.runtime_provenance("a" * 40)
