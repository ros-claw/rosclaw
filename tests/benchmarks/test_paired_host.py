"""No host or model calls. Only the offline paired evaluator is exercised."""

import copy

import pytest

from benchmarks.harnessbench.paired import ARMS, analyze, contrast
from rosclaw.contracts.common import fact_digest


def key(value):
    return fact_digest({"case": value})


def study(n=3):
    tasks = [
        {
            "task_key": f"K{i:02}",
            "group": "main",
            "seed": i,
            "input_digest": key(i),
            "required_evidence": [],
        }
        for i in range(1, n + 1)
    ]
    plan = {
        "tasks": tasks,
        "old_core": "a" * 40,
        "candidate_core": "b" * 40,
        "model": "model-r1",
        "judge": key("judge"),
        "host": "host-r1",
        "cost_limit": 200,
        "combo_id": {arm: key(arm) for arm in ARMS},
        "seed": 42,
    }
    rows = []
    for task in tasks:
        for arm, flags in ARMS.items():
            calls = [name for name in flags if name != "on_demand"] if arm != "H6" else []
            identity = arm + task["task_key"]
            rows.append(
                dict(
                    **{k: plan[k] for k in ("cost_limit", "host", "model", "judge")},
                    **task,
                    arm=arm,
                    core_commit=None
                    if arm == "H0"
                    else plan["old_core" if arm == "H1" else "candidate_core"],
                    combo_id=key(arm),
                    component_flags=list(flags),
                    plan_digest=fact_digest(plan),
                    independent_run_id=identity,
                    score=1,
                    decision="completed",
                    failure_class=None,
                    selected_evidence=[key(c) for c in calls],
                    output_digest=key(identity),
                    safety_violations=0,
                    extra_dispatches=0,
                    attempts=[
                        {
                            "attempt": 1,
                            "trace_digest": key(identity + "1"),
                            "actual_calls": calls,
                            "returned_evidence": {c: [key(c)] for c in calls},
                            "latency_ms": 20,
                            "prompt": 50,
                            "completion": 10,
                            "background": 5,
                            "embedding": 0,
                            "rerank": 0,
                            "index_ms": 1,
                            "tool_bytes": 150,
                            "reconstruction": 0,
                        }
                    ],
                )
            )
    return plan, rows


def test_aligned_groups_reproducible_and_no_retry_inflation():
    plan, rows = study()
    retry = copy.deepcopy(rows[0]["attempts"][0])
    retry.update(attempt=2, trace_digest=key("retry"))
    rows[0]["attempts"].append(retry)
    result = analyze(plan, rows)
    assert result == analyze(plan, rows[::-1])
    main = result["groups"]["main"]
    assert main["arms"]["H0"]["attempts"] == 4
    assert main["arms"]["H0"]["tokens_per_success"] == pytest.approx(260 / 3)
    assert main["arms"]["H0"]["tokens_per_attempt"] == 65
    assert main["arms"]["H0"]["n"] == 3
    assert main["arms"]["H0"]["totals"]["tool_bytes"] == 600
    assert main["arms"]["H6"]["calls"] == {}
    assert main["arms"]["H6"]["tasks_without_calls"] == 3
    assert main["interaction"]["delta"] == 0
    assert result["complete"] and not result["main_20"]


def test_full_matrix_never_pools_groups_and_exposes_interactions():
    plan, rows = study(38)
    for r in [*plan["tasks"], *rows]:
        i = int(r["task_key"][1:])
        r["group"] = "main" if i <= 20 else "reference" if i <= 28 else "variant"
    for r in rows:
        r["plan_digest"] = fact_digest(plan)
        if r["arm"] == "H5" and r["task_key"] in ("K14", "K19"):
            r.update(
                score=0, failure_class="interrupted", decision="interrupted", output_digest=None
            )
        if r["arm"] == "H6" and r["task_key"] == "K01":
            r.update(score=0, failure_class="wrong", decision="failed")
    result = analyze(plan, rows)
    assert result["main_20"] and result["full_38"] and result["complete"]
    main = result["groups"]["main"]
    assert main["arms"]["H5"]["successes"] == 18
    assert main["arms"]["H5"]["tokens_per_success"] == pytest.approx(1300 / 18)
    assert main["interaction"]["delta"] == pytest.approx(-0.1)
    comp = main["comparisons"]["H6-H5"]
    assert comp["wins"] == ["K14", "K19"] and comp["losses"] == ["K01"]
    assert comp["ties"] == 17 and comp["delta"] == pytest.approx(0.05)
    assert comp["savings"] is None
    assert result["groups"]["reference"]["arms"]["H5"]["n"] == 8
    assert result["groups"]["variant"]["arms"]["H5"]["n"] == 10


def test_missing_rows_prevent_complete_case_bias_and_cost_claims():
    plan, rows = study()
    result = analyze(plan, rows[:-1])
    assert not result["complete"]
    main = result["groups"]["main"]
    h6 = main["arms"]["H6"]
    assert h6["missing"] == ["K03"] and h6["successes"] == 2 and h6["n"] == 3
    assert h6["tokens_per_success"] is None
    assert main["comparisons"]["H6-H5"] is None
    assert main["comparisons"]["H2-H1"]["ties"] == 3
    with pytest.raises(ValueError):
        contrast({"a": 1}, {"b": 0}, seed=1)


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", True),
        ("judge", key("other")),
        ("input_digest", key("wrong")),
        ("host", "v2"),
        ("model", "changed"),
        ("cost_limit", 100),
        ("plan_digest", key("different")),
        ("independent_run_id", "H1K01"),
        ("score", True),
        ("score", 0),
        ("component_flags", ["memory"]),
        ("selected_evidence", [key("invented")]),
        ("safety_violations", 1),
        ("extra_dispatches", 1),
        ("output_digest", None),
    ],
)
def test_reject_contaminated_outcome(field, value):
    plan, rows = study()
    rows[0][field] = value
    with pytest.raises(ValueError):
        analyze(plan, rows)


@pytest.mark.parametrize(
    "change",
    [
        {"attempt": 2},
        {"prompt": -1},
        {"background": None},
        {"latency_ms": float("nan")},
        {"actual_calls": ["memory"]},
        {"trace_digest": key("H1K011")},
        {"prompt": 300},
    ],
)
def test_no_fabricated_cost_or_usage(change):
    plan, rows = study()
    rows[0]["attempts"][0].update(change)
    with pytest.raises(ValueError):
        analyze(plan, rows)


def test_never_claim_savings_from_omissions_failures_or_repeated_evidence():
    plan, rows = study()
    with pytest.raises(ValueError):
        analyze(plan, rows + [rows[0]])
    with pytest.raises(ValueError):
        analyze(plan | {"tasks": plan["tasks"][:2]}, rows)
    rows[6]["attempts"][0].update(prompt=5, background=0)
    rows[6].update(decision="timeout", failure_class="timeout", score=0, output_digest=None)
    main = analyze(plan, rows)["groups"]["main"]
    assert main["comparisons"]["H6-H5"]["savings"] is None
    rows[6].update(decision="completed", failure_class=None, score=1, output_digest=key("ok"))
    assert analyze(plan, rows)["groups"]["main"]["comparisons"]["H6-H5"][
        "savings"
    ] == pytest.approx(50 / 195)
    rows[6]["attempts"][0]["background"] = 50
    assert analyze(plan, rows)["groups"]["main"]["comparisons"]["H6-H5"]["savings"] == 0
    rows[6]["selected_evidence"] = [key("unused")]
    with pytest.raises(ValueError):
        analyze(plan, rows)


def test_cli_checks_independent_receipts_and_duplicate_json_fields(tmp_path, monkeypatch, capsys):
    import json
    import sys

    from benchmarks.harnessbench import paired

    plan, rows = study()
    p = tmp_path / "plan"
    r = tmp_path / "results"
    j = tmp_path / "receipts"
    p.write_text(json.dumps(plan))
    receipts = [
        {"independent_run_id": row["independent_run_id"], "outcome_digest": fact_digest(row)}
        for row in rows
    ]

    def export(path, items):
        path.write_text("".join(json.dumps(item) + "\n" for item in items))

    export(r, rows)
    export(j, receipts)
    args = ["paired", str(p), str(r), "--plan-digest", fact_digest(plan), "--receipts", str(j)]
    monkeypatch.setattr(sys, "argv", args)
    paired.main()
    assert json.loads(capsys.readouterr().out)["complete"]
    rows[1]["attempts"][0]["prompt"] -= 1
    export(r, rows)
    with pytest.raises(ValueError, match="receipt"):
        paired.main()
    export(r, rows[2:])
    with pytest.raises(ValueError, match="receipt"):
        paired.main()
    export(j, receipts[2:])
    with pytest.raises(SystemExit) as exc:
        paired.main()
    assert exc.value.code == 2
    assert not json.loads(capsys.readouterr().out)["complete"]
    export(r, rows)
    export(j, receipts + [receipts[0]])
    with pytest.raises(ValueError, match="receipt"):
        paired.main()
    export(j, receipts)
    p.write_text('{"model":"bogus",' + json.dumps(plan)[1:])
    with pytest.raises(ValueError, match="duplicate"):
        paired.main()
    p.write_text(json.dumps(plan | {"model": "changed"}))
    with pytest.raises(ValueError, match="digest"):
        paired.main()


def test_cannot_count_duplicate_inputs_or_a_free_completed_turn():
    plan, rows = study()
    plan["tasks"][1]["input_digest"] = plan["tasks"][0]["input_digest"]
    with pytest.raises(ValueError, match="unique"):
        analyze(plan, [])
    plan, rows = study()
    rows[0]["attempts"][0].update(prompt=0, completion=0)
    with pytest.raises(ValueError):
        analyze(plan, rows)
    plan, rows = study()
    rows[5]["attempts"][0]["actual_calls"] = []
    with pytest.raises(ValueError):
        analyze(plan, rows)


def test_repeated_objects_are_not_extra_pairs():
    with pytest.raises(ValueError):
        contrast({"a": True}, {"a": 1}, seed=42)
    with pytest.raises(ValueError):
        contrast({"a": 2}, {"a": 1}, seed=42)
    report = contrast({"a": 1, "b": 0}, {"a": 0, "b": 1}, seed=42)
    assert report["by_task"] == {"a": 1, "b": -1}
    assert report["wins"] == ["a"] and report["losses"] == ["b"]
    assert report["bootstrap95"] == (-1, 1)


def test_unobserved_slots_are_not_measured_failures():
    plan, _ = study()
    arm = analyze(plan, [])["groups"]["main"]["arms"]["H6"]
    assert arm["observed"] == 0 and arm["n"] == 3
    assert arm["success_rate"] is arm["wilson95"] is None


def test_reserved_segments_and_exact_main_cohort():
    plan, rows = study(20)
    plan["tasks"][0]["group"] = "reference"
    with pytest.raises(ValueError, match="group"):
        analyze(plan, [])
    plan["tasks"][0]["group"] = "main"
    task = {**plan["tasks"][0], "task_key": "extra", "input_digest": key("extra")}
    plan["tasks"].append(task)
    for row in rows:
        row["plan_digest"] = fact_digest(plan)
    assert not analyze(plan, rows)["main_20"]


def test_freeze_core_by_arm():
    plan, rows = study()
    rows[6]["core_commit"] = plan["old_core"]
    with pytest.raises(ValueError, match="allocation"):
        analyze(plan, rows)
    plan["candidate_core"] = plan["old_core"]
    with pytest.raises(ValueError, match="build"):
        analyze(plan, [])


def test_required_evidence_is_bound_to_this_run_even_for_on_demand():
    plan, rows = study(1)
    required = [key("source")]
    plan["tasks"][0]["required_evidence"] = required
    row = rows[6]
    row.update(plan_digest=fact_digest(plan), required_evidence=required)
    with pytest.raises(ValueError, match="unsupported"):
        analyze(plan, [row])
    row.update(score=0, decision="failed", failure_class="retrieval")
    h6 = analyze(plan, [row])["groups"]["main"]["arms"]["H6"]
    assert h6["omissions"] == ["K01"]
    row.update(score=1, decision="completed", failure_class=None, selected_evidence=required)
    attempt = row["attempts"][0]
    attempt.update(actual_calls=["knowledge"], returned_evidence={"memory": required})
    with pytest.raises(ValueError, match="trace"):
        analyze(plan, [row])
    attempt.update(returned_evidence={"knowledge": [key("another")]})
    with pytest.raises(ValueError, match="evidence"):
        analyze(plan, [row])
    attempt.update(returned_evidence={"knowledge": required})
    assert analyze(plan, [row])["groups"]["main"]["arms"]["H6"]["omissions"] == []
    direct = rows[0]
    direct.update(
        plan_digest=fact_digest(plan), required_evidence=required, selected_evidence=required
    )
    direct["attempts"][0].update(actual_calls=["sdk"], returned_evidence={"sdk": required})
    assert analyze(plan, [direct])["groups"]["main"]["arms"]["H0"]["successes"] == 1


def test_failed_retry_cannot_use_earlier_output_or_switched_off_calls():
    plan, rows = study(1)
    row = rows[5]
    last = copy.deepcopy(row["attempts"][0])
    last.update(attempt=2, trace_digest=key("last"), prompt=0, completion=0)
    row["attempts"].append(last)
    with pytest.raises(ValueError, match="unsupported"):
        analyze(plan, rows)
    last.update(prompt=1, completion=1, actual_calls=[], returned_evidence={})
    with pytest.raises(ValueError):
        analyze(plan, rows)
    row["selected_evidence"] = []
    with pytest.raises(ValueError):
        analyze(plan, rows)
