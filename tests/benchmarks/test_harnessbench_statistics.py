"""Offline controls for host benchmark reporting. No model or hardware."""

import json
import sys

import pytest

from benchmarks.harnessbench.runner import aggregate, error_record, wilson_interval
from scripts import harnessbench_run as cli


@pytest.mark.parametrize("n", [1, 10, 20])
def test_two_sided_wilson_boundaries(n):
    for z in (1.96, 1.0):
        lower = n / (n + z * z)
        assert wilson_interval(n, n, z) == pytest.approx((lower, 1))
        assert wilson_interval(0, n, z) == pytest.approx((0, 1 - lower))


def record(i):
    r = error_record(RuntimeError("fixture"), "A", "U01", i)
    for key in (
        "wall_time_s",
        "tool_calls",
        "glue_bytes",
        "bash_python_loc",
        "python_loc",
        "xml_loc",
    ):
        r[key] = i
    return r


def test_even_medians_and_nearest_rank_p95():
    result = aggregate([record(i) for i in range(1, 21)])["A"]
    assert result["wall_time_s_p95"] == 19
    assert [v for k, v in result.items() if k.endswith("_median")] == [10.5] * 6


@pytest.mark.parametrize(
    "change",
    [
        {"leg": "other"},
        {"wall_time_s": float("nan")},
        {"oracle": {"verified_success": "false"}},
        {"oracle": {"task_success": True, "verified_success": True}},
        {"run": 1},
    ],
)
def test_invalid_or_replayed_observations_cannot_inflate_result(change):
    with pytest.raises(ValueError):
        aggregate([record(1), record(2) | change])


@pytest.mark.parametrize(
    "args",
    [
        ["--legs", "A,a"],
        ["--legs", "Z"],
        ["--tasks", "R02,r02"],
        ["--tasks", ""],
        ["--runs", "0"],
        ["--settle-timeout", "nan"],
    ],
)
def test_reject_invalid_plan_before_host_or_workspace(monkeypatch, tmp_path, args):
    monkeypatch.setattr(sys, "argv", ["bench", "--out", str(tmp_path), *args])
    monkeypatch.setattr(cli, "has_model_key", lambda *_: True)
    monkeypatch.setattr(cli, "run_leg", lambda *_a, **_kw: pytest.fail("unexpected model run"))
    assert cli.main() == 2
    assert not list(tmp_path.iterdir())


def test_interrupted_run_keeps_registration_and_missing_slots(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        ["bench", "--out", str(tmp_path), "--legs", "A", "--tasks", "U01", "--runs", "3"],
    )
    monkeypatch.setattr(cli, "has_model_key", lambda *_: True)

    def interrupt(*args, **kwargs):
        if args[3] == 1:
            return record(1)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_leg", interrupt)
    with pytest.raises(KeyboardInterrupt):
        cli.main()
    [p] = tmp_path.glob("*/results.json")
    data = json.loads(p.read_bytes())
    assert data["complete"] is False and data["runs_per_task"] == 3
    assert data["tasks"] == ["U01"] and data["legs"] == ["A"]
    assert len(data["records"]) == 1 and "summary" not in data
    assert data["started"] == {"task_id": "U01", "leg": "A", "run": 2}


def test_completed_run_keeps_failures_and_never_reuses_prior_report(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        ["bench", "--out", str(tmp_path), "--legs", "A", "--tasks", "U01", "--runs", "2"],
    )
    monkeypatch.setattr(cli, "has_model_key", lambda *_: True)

    def run(leg, key, root, i, **kwargs):
        if i == 1:
            raise RuntimeError("host unavailable")
        return record(i) | {
            "oracle": {"task_success": True, "verified_success": True},
            "verdict": "VERIFIED",
        }

    monkeypatch.setattr(cli, "run_leg", run)
    assert cli.main() == cli.main() == 0
    reports = list(tmp_path.glob("*/results.json"))
    assert len(reports) == 2
    for path in reports:
        report = json.loads(path.read_bytes())
        assert report["complete"] and "started" not in report
        assert report["summary"]["A"]["verified_success_rate"] == 0.5


def test_judge_failure_preserves_host_costs(monkeypatch, tmp_path):
    from unittest.mock import Mock

    from benchmarks.harnessbench import runner

    monkeypatch.setenv("ROSCLAW_PI_CLI", "fixture")
    monkeypatch.setattr(runner, "_prepare_pi_env", lambda *a, **kw: {})
    monkeypatch.setattr(runner, "PtySession", Mock())
    monkeypatch.setattr(runner, "_wait_settled", lambda *a, **kw: 2)
    monkeypatch.setattr(runner, "_count_session_stats", lambda *a: (7, 21, 5))
    monkeypatch.setattr(runner.oracle, "judge", Mock(side_effect=ValueError("unreadable")))
    with pytest.raises(runner.RunInfraError, match="unreadable") as error:
        runner.run_leg("B", "U01", tmp_path, 1, model="deepseekv4")
    partial = error_record(error.value, "B", "U01", 1)
    assert (partial["tool_calls"], partial["glue_bytes"], partial["infra_retries"]) == (7, 21, 2)
    assert not partial["oracle"]["verified_success"]
