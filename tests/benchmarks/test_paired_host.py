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

    plan, rows, cases = with_steps()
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
    step = cases["H6K01"]["attempts"][0]["timeline"][-1]
    step["on_demand_before"] = "action"
    export(r, rows)
    with pytest.raises(ValueError, match="receipt"):
        paired.main()
    step["on_demand_before"] = "advice"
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
    with pytest.raises(ValueError, match="(?i)duplicate"):
        paired.main()
    p.write_text('{"unused":1e999,' + json.dumps(plan)[1:])
    with pytest.raises(ValueError, match="number"):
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


def with_steps(n=3):
    plan, rows = study(n)
    plan["require_timelines"] = True
    cases = {}
    for row in rows:
        row["plan_digest"] = fact_digest(plan)
        if row["arm"] not in ("H5", "H6"):
            continue
        attempt = row["attempts"][0]
        attempt["timeline"] = [
            {
                "step": i,
                "state_digest": key(f"state-{i}"),
                "advice_digest": key(f"advice-{i}"),
                "action_digest": key(f"act-{i}"),
                "calls": [],
                "on_demand_before": None,
            }
            for i in (1, 2)
        ]
        last = attempt["timeline"][-1]
        last["calls"] = attempt["actual_calls"].copy()
        if row["arm"] == "H6":
            last["on_demand_before"] = "advice"
            last["advice_digest"] = None
        cases[row["independent_run_id"]] = row
    return plan, rows, cases


def test_prior_differences_do_not_explain_a_policy_change_or_filter_full_results():
    plan, rows, cases = with_steps(6)
    for name in ("H5K01", "H5K02", "H6K03", "H5K04", "H5K05", "H5K06"):
        cases[name].update(score=0, decision="failed", failure_class="wrong")
    traces = {k: v["attempts"][0]["timeline"] for k, v in cases.items()}
    traces["H6K01"][0]["action_digest"] = key("earlier-action")
    traces["H6K02"][1]["state_digest"] = key("changed-before-policy")
    traces["H6K04"][1]["on_demand_before"] = "action"
    traces["H6K05"][1]["on_demand_before"] = None
    traces["H5K06"].pop()
    traces["H5K06"][0]["calls"] = ["knowledge", "memory"]
    # Preserve the first shared action when the baseline has already ended.
    traces["H6K06"][0]["calls"] = ["knowledge", "memory"]
    cases["H6K06"]["attempts"][0]["actual_calls"] = ["knowledge", "memory"]
    result = analyze(plan, rows)
    group = result["groups"]["main"]
    comparison = group["comparisons"]["H6-H5"]
    assert comparison["wins"] == ["K01", "K02", "K04", "K05", "K06"]
    assert comparison["losses"] == ["K03"]
    assert comparison["savings"] is None
    diag = group["on_demand_timing"]
    assert diag["counts"] == {
        "earlier_difference": {"n": 3, "wins": 3, "losses": 0, "ties": 0},
        "matched_prefix": {"n": 1, "wins": 0, "losses": 1, "ties": 0},
        "not_applied": {"n": 1, "wins": 1, "losses": 0, "ties": 0},
        "unmatched_step": {"n": 1, "wins": 1, "losses": 0, "ties": 0},
    }
    by_task = diag["by_task"]
    assert by_task["K01"]["first_action"] == 1
    assert by_task["K02"]["first_state"] == 2
    assert by_task["K03"]["first_advice"] == by_task["K03"]["first_action"] == 2
    assert by_task["K03"]["applied_step"] == 2
    assert by_task["K03"]["status"] == "matched_prefix"
    assert by_task["K04"]["status"] == "earlier_difference"
    assert by_task["K06"]["first_unpaired"] == 2
    assert not result["release_authorized"]
    assert analyze(plan, list(reversed(rows))) == result


def test_policy_timing_exposes_unmeasured_pairs_and_retries():
    plan, rows = study()
    group = analyze(plan, rows[:-1])["groups"]["main"]
    assert group["comparisons"]["H6-H5"] is None
    timing = group["on_demand_timing"]
    assert timing["counts"]["untraced"]["n"] == 2
    assert timing["counts"]["missing"] == {"n": 1, "wins": 0, "losses": 0, "ties": 0}
    assert timing["by_task"]["K03"]["delta"] is None
    plan, rows, cases = with_steps(1)
    retry = copy.deepcopy(cases["H6K01"]["attempts"][0])
    retry.update(attempt=2, trace_digest=key("retry"))
    cases["H6K01"]["attempts"].append(retry)
    group = analyze(plan, rows)["groups"]["main"]
    assert group["on_demand_timing"]["by_task"]["K01"]["status"] == "retried"
    assert group["arms"]["H6"]["attempts"] == 2


@pytest.mark.parametrize(
    "change",
    [
        lambda c: c["H5K01"]["attempts"][0].pop("timeline"),
        lambda c: c["H5K01"]["attempts"][0]["timeline"][0].update(on_demand_before="advice"),
        lambda c: c["H6K01"]["attempts"][0]["timeline"][1].update(step=1),
        lambda c: c["H6K01"]["attempts"][0]["timeline"][0].update(calls=["memory"]),
        lambda c: c["H6K01"]["attempts"][0]["timeline"][0].update(state_digest="unbound"),
        lambda c: c["H6K01"]["attempts"][0]["timeline"][1].update(on_demand_before=True),
        lambda c: c["H5K01"]["attempts"][0]["timeline"][1].update(action_digest=None),
    ],
)
def test_freeze_and_verify_attested_decision_steps(change):
    plan, rows, cases = with_steps(1)
    assert analyze(plan, rows)["complete"]
    change(cases)
    with pytest.raises(ValueError, match="timeline"):
        analyze(plan, rows)


def test_same_advice_keeps_timeouts_costs_and_unchanged_outputs_separate():
    plan, rows, cases = with_steps(7)
    for case, advice in (
        (1, "advice-2"),
        (2, "new"),
        (3, "new"),
        (4, None),
        (5, None),
        (6, "advice-2"),
        (7, "advice-2"),
    ):
        candidate = cases[f"H6K{case:02}"]
        baseline = cases[f"H5K{case:02}"]
        attempt = candidate["attempts"][0]
        last = attempt["timeline"][-1]
        last["advice_digest"] = key(advice) if advice else None
        if case in (3, 5):
            baseline["attempts"][0]["timeline"][-1]["advice_digest"] = None
        if case == 1:
            candidate.update(
                score=0, decision="timeout", failure_class="budget", output_digest=None
            )
            attempt.update(background=45, latency_ms=100, actual_calls=["memory"] * 3)
            last.update(calls=["memory"] * 3, action_digest=key("different-action"))
        if case == 6:
            candidate["output_digest"] = baseline["output_digest"]
        if case == 7:
            attempt["timeline"][0]["state_digest"] = key("different-history")
    group = analyze(plan, rows)["groups"]["main"]
    timing = group["on_demand_timing"]
    same = timing["matched_advice"]["same"]
    assert same == {
        "n": 2,
        "wins": 0,
        "losses": 1,
        "ties": 1,
        "outputs_changed": 0,
        "outputs_unpaired": 1,
        "token_delta": 40,
        "latency_delta_ms": 80,
        "component_call_delta": -1,
    }
    assert {k: v["n"] for k, v in timing["matched_advice"].items()} == {
        "same": 2,
        "changed": 1,
        "introduced": 1,
        "withheld": 1,
        "neither": 1,
    }
    assert timing["matched_advice"]["changed"]["outputs_changed"] == 1
    assert timing["by_task"]["K01"]["output_changed"] is None
    assert timing["by_task"]["K06"]["output_changed"] is False
    assert timing["by_task"]["K07"]["status"] == "earlier_difference"
    assert group["comparisons"]["H6-H5"]["losses"] == ["K01"]


def test_lower_total_cost_does_not_hide_a_slower_task_or_more_tokens():
    plan, rows = study(2)
    for row in rows:
        if row["arm"] == "H2":
            cost = (21, 30) if row["task_key"] == "K01" else (1, 55)
            row["attempts"][0].update(latency_ms=cost[0], prompt=cost[1])
    report = analyze(plan, rows)
    main = report["groups"]["main"]["comparisons"]["H2-H1"]
    assert main["savings"] > 0 and main["latency_delta_ms"] == -18
    costs = main["task_costs"]
    assert costs["by_task"] == {
        "K01": {"latency_delta_ms": 1, "token_delta": -20},
        "K02": {"latency_delta_ms": -19, "token_delta": 5},
    }
    assert costs["slower"] == ["K01"]
    assert costs["more_tokens"] == ["K02"]
    assert not costs["no_increase"]
    assert not report["release_authorized"]


def test_task_costs_include_retries_and_withhold_no_increase_on_failure():
    plan, rows = study(2)
    trial = next(r for r in rows if r["arm"] == "H6" and r["task_key"] == "K01")
    first = trial["attempts"][0]
    retry = copy.deepcopy(first)
    retry.update(attempt=2, trace_digest=key("retry"), background=3, reconstruction=8)
    trial["attempts"].append(retry)
    trial.update(score=0, failure_class="timeout", decision="timeout", output_digest=None)
    main = analyze(plan, rows[::-1])["groups"]["main"]["comparisons"]
    pair = main["H6-H5"]
    assert pair["task_costs"]["by_task"]["K01"] == {"latency_delta_ms": 20, "token_delta": 71}
    assert pair["task_costs"]["no_increase"] is None
    assert pair["savings"] is None
    assert main["H2-H1"]["task_costs"]["no_increase"] is True
    for comparison in main.values():
        for name in ("latency_delta_ms", "token_delta"):
            assert (
                sum(c[name] for c in comparison["task_costs"]["by_task"].values())
                == comparison[name]
            )
