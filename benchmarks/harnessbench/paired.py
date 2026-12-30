"""Offline paired host analysis. Accept only records from the trusted study coordinator."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from rosclaw.contracts.common import fact_digest
from rosclaw.how.rule_efficacy import wilson_interval
from rosclaw.simforge.evaluation import paired_bootstrap_ci
from rosclaw.utils.files import parse_json_object

ARMS = {
    "H0": (),
    "H1": (),
    "H2": (),
    "H3": ("knowledge",),
    "H4": ("memory",),
    "H5": ("knowledge", "memory"),
    "H6": ("knowledge", "memory", "on_demand"),
}
PAIRS = (
    ("H2", "H0"),
    ("H2", "H1"),
    ("H3", "H2"),
    ("H4", "H2"),
    ("H5", "H2"),
    ("H6", "H5"),
    ("H6", "H2"),
)
TOKENS = ("prompt", "completion", "background", "embedding", "rerank", "reconstruction")
COUNTERS = (*TOKENS, "latency_ms", "index_ms", "tool_bytes")
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Name = Annotated[str, StringConstraints(pattern=r"^\S+$", max_length=256)]
Count = Annotated[int, Field(ge=0)]
Positive = Annotated[int, Field(gt=0)]
Component = Literal["knowledge", "memory", "sdk"]
Commit = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
COHORTS = {
    f"K{i:02}": "main" if i <= 20 else "reference" if i <= 28 else "variant" for i in range(1, 39)
}


class Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, hide_input_in_errors=True
    )


class Task(Record):
    task_key: Name
    group: Literal["main", "reference", "variant", "holdout"]
    seed: int
    input_digest: Digest
    required_evidence: list[Digest]


class Plan(Record):
    old_core: Commit
    candidate_core: Commit
    tasks: list[Task] = Field(min_length=1, max_length=10000)
    model: Name
    host: Name
    judge: Digest
    cost_limit: Positive
    combo_id: dict[Name, Digest]
    seed: int
    require_timelines: bool = False


class DecisionStep(Record):
    """Scorer observation in order: state, advice, action (including tool calls)."""

    step: Positive
    state_digest: Digest
    advice_digest: Digest | None
    action_digest: Digest | None
    calls: list[Component]
    on_demand_before: Literal["advice", "action"] | None


class Attempt(Record):
    attempt: Positive
    trace_digest: Digest
    actual_calls: list[Component]
    returned_evidence: dict[Component, list[Digest]]
    prompt: Count
    completion: Count
    background: Count
    embedding: Count
    rerank: Count
    reconstruction: Count
    latency_ms: Count
    index_ms: Count
    tool_bytes: Count
    timeline: list[DecisionStep] | None = None

    @property
    def tokens(self) -> int:
        return sum(getattr(self, k) for k in TOKENS)


class Outcome(Task):
    plan_digest: Digest
    arm: Name
    core_commit: Commit | None
    combo_id: Digest
    component_flags: list[str]
    model: Name
    host: Name
    judge: Digest
    cost_limit: Positive
    independent_run_id: Name
    attempts: list[Attempt] = Field(min_length=1)
    decision: Literal[
        "completed", "failed", "timeout", "interrupted", "invalid", "budget_exhausted"
    ]
    selected_evidence: list[Digest]
    output_digest: Digest | None
    score: Count = Field(le=1)
    failure_class: Name | None
    safety_violations: Count
    extra_dispatches: Count

    @property
    def omitted(self) -> bool:
        return not set(self.required_evidence).issubset(self.selected_evidence)

    def check(self, plan: Plan, task: Task, digest: str) -> None:
        core = {"H0": None, "H1": plan.old_core}.get(self.arm, plan.candidate_core)
        if (
            self.core_commit != core
            or self.plan_digest != digest
            or self.arm not in ARMS
            or self.combo_id != plan.combo_id[self.arm]
            or tuple(self.component_flags) != ARMS[self.arm]
            or any(
                getattr(self, k) != getattr(plan, k)
                for k in ("model", "host", "judge", "cost_limit")
            )
            or self.model_dump(include=set(Task.model_fields)) != task.model_dump()
        ):
            raise ValueError("trial differs from frozen allocation")
        if any(row.attempt != i for i, row in enumerate(self.attempts, 1)):
            raise ValueError("non-contiguous attempt history")
        for attempt in self.attempts:
            steps = attempt.timeline
            if (steps is not None) != (plan.require_timelines and self.arm in {"H5", "H6"}):
                raise ValueError("timeline differs from frozen allocation")
            if steps is None:
                continue
            if [call for step in steps for call in step.calls] != attempt.actual_calls:
                raise ValueError("timeline contradicts ordered calls")
            for i, step in enumerate(steps, 1):
                if step.step != i or (step.on_demand_before and self.arm != "H6"):
                    raise ValueError("invalid timeline order or intervention")
                if step.action_digest is None and (step.calls or i != len(steps)):
                    raise ValueError("incomplete action inside timeline")
            if (
                attempt is self.attempts[-1]
                and self.output_digest is not None
                and (not steps or steps[-1].action_digest is None)
            ):
                raise ValueError("output requires a final action in timeline")
        calls = {c for row in self.attempts for c in row.actual_calls}
        calls.discard("sdk")
        if not calls.issubset(self.component_flags) or any(
            not row.returned_evidence.keys() <= set(row.actual_calls) for row in self.attempts
        ):
            raise ValueError("component use contradicts trace")
        final = self.attempts[-1]
        returned = {d for ids in final.returned_evidence.values() for d in ids}
        if not returned.issuperset(self.selected_evidence):
            raise ValueError("selected evidence missing from trace")
        if len(set(self.selected_evidence)) != len(self.selected_evidence):
            raise ValueError("duplicate evidence")
        if bool(self.score) != (self.decision == "completed") or bool(self.score) == bool(
            self.failure_class
        ):
            raise ValueError("outcome contradicts score")
        if self.score and (
            self.omitted
            or self.output_digest is None
            or not (final.prompt and final.completion)
            or self.safety_violations
            or self.extra_dispatches
            or sum(row.tokens for row in self.attempts) > self.cost_limit
            or (self.arm != "H6" and set(final.actual_calls) - {"sdk"} != set(self.component_flags))
        ):
            raise ValueError("unsupported success")


def _difference(values: dict[str, int], seed: int) -> dict[str, Any]:
    deltas = [values[k] for k in sorted(values)]
    return {
        "delta": mean(deltas),
        "bootstrap95": paired_bootstrap_ci(deltas, seed=seed),
        "by_task": values,
    }


def contrast(candidate: dict[str, int], baseline: dict[str, int], *, seed: int) -> dict[str, Any]:
    """One delta per registered task, irrespective of retries or object counts."""
    if (
        not candidate
        or candidate.keys() != baseline.keys()
        or any(
            type(score) is not int or score not in (0, 1)
            for scores in (candidate, baseline)
            for score in scores.values()
        )
    ):
        raise ValueError("paired tasks and binary scores required")
    values = {k: candidate[k] - baseline[k] for k in sorted(candidate)}
    return _difference(values, seed) | {
        "wins": [k for k, v in values.items() if v == 1],
        "losses": [k for k, v in values.items() if v == -1],
        "ties": sum(v == 0 for v in values.values()),
    }


def _arm(tasks: list[str], cells: dict[str, Outcome]) -> dict[str, Any]:
    rows = [cells[k] for k in tasks if k in cells]
    missing = [k for k in tasks if k not in cells]
    n = len(tasks)
    wins = sum(r.score for r in rows)
    attempts = [a for r in rows for a in r.attempts]
    totals = {k: sum(getattr(a, k) for a in attempts) for k in COUNTERS}
    tokens = sum(a.tokens for a in attempts)
    return {
        "n": n,
        "observed": len(rows),
        "omissions": [r.task_key for r in rows if r.omitted],
        "successes": wins,
        "missing": missing,
        "decisions": dict(Counter(r.decision for r in rows)),
        "evidence_tasks": sum(bool(r.selected_evidence) for r in rows),
        "over_budget": sum(sum(a.tokens for a in r.attempts) > r.cost_limit for r in rows),
        "attempts": len(attempts),
        "success_rate": None if missing else wins / n,
        "wilson95": None if missing else wilson_interval(wins, n),
        "failures": {r.task_key: r.failure_class for r in rows if not r.score},
        "safety_violations": sum(r.safety_violations for r in rows),
        "extra_dispatches": sum(r.extra_dispatches for r in rows),
        "calls": dict(Counter(c for a in attempts for c in a.actual_calls)),
        "tasks_without_calls": sum(
            not any(c != "sdk" for a in r.attempts for c in a.actual_calls) for r in rows
        ),
        "totals": totals,
        "observed_tokens": tokens,
        "tokens_per_success": tokens / wins if wins and not missing else None,
        "tokens_per_attempt": tokens / len(attempts) if not missing else None,
        "tokens_per_task": tokens / n if not missing else None,
    }


def _timing(candidate: Outcome | None, baseline: Outcome | None) -> dict[str, Any]:
    """Compare the observable prefix only. Never credit the policy with a win."""
    if candidate is None or baseline is None:
        return {"status": "missing", "delta": None}
    delta = candidate.score - baseline.score
    if len(candidate.attempts) != 1 or len(baseline.attempts) != 1:
        return {"status": "retried", "delta": delta}
    new, old = candidate.attempts[0].timeline, baseline.attempts[0].timeline
    if new is None or old is None:
        return {"status": "untraced", "delta": delta}
    applied = next((step for step in new if step.on_demand_before), None)
    first_state = first_advice = first_action = None
    for a, b in zip(new, old, strict=False):
        if a.state_digest != b.state_digest and first_state is None:
            first_state = a.step
        if a.advice_digest != b.advice_digest and first_advice is None:
            first_advice = a.step
        if (a.action_digest, a.calls) != (b.action_digest, b.calls) and first_action is None:
            first_action = a.step
    unpaired = min(len(old), len(new)) + 1 if len(old) != len(new) else None
    if applied is None:
        status = "not_applied"
    elif (
        (first_state is not None and first_state <= applied.step)
        or (first_advice is not None and first_advice < applied.step)
        or (first_advice == applied.step and applied.on_demand_before == "action")
        or (first_action is not None and first_action < applied.step)
    ):
        status = "earlier_difference"
    elif unpaired is not None and unpaired <= applied.step:
        status = "unmatched_step"
    else:
        status = "matched_prefix"
    advice = None
    if applied is not None and status == "matched_prefix":
        prior = old[applied.step - 1].advice_digest
        current = applied.advice_digest
        if prior is None:
            advice = "neither" if current is None else "introduced"
        elif current is None:
            advice = "withheld"
        else:
            advice = "same" if prior == current else "changed"
    return {
        "status": status,
        "delta": delta,
        "advice_at_application": advice,
        "output_changed": (
            candidate.output_digest != baseline.output_digest
            if candidate.output_digest and baseline.output_digest
            else None
        ),
        "applied_step": applied.step if applied else None,
        "applied_before": applied.on_demand_before if applied else None,
        "first_state": first_state,
        "first_advice": first_advice,
        "first_action": first_action,
        "first_unpaired": unpaired,
    }


def _timings(tasks: list[str], cells: dict[str, dict[str, Outcome]]) -> dict[str, Any]:
    by_task = {k: _timing(cells["H6"].get(k), cells["H5"].get(k)) for k in tasks}
    counts: dict[str, dict[str, int]] = {}
    matched: dict[str, dict[str, int]] = {}
    for key, row in by_task.items():
        initial = {"n": 0, "wins": 0, "losses": 0, "ties": 0}
        bucket = counts.setdefault(row["status"], initial.copy())
        bucket["n"] += 1
        if row["delta"] is None:
            continue
        outcome = {-1: "losses", 0: "ties", 1: "wins"}[row["delta"]]
        bucket[outcome] += 1
        if row["status"] != "matched_prefix":
            continue
        current = cells["H6"][key].attempts[0]
        prior = cells["H5"][key].attempts[0]
        item = matched.setdefault(
            row["advice_at_application"],
            initial
            | {
                "outputs_changed": 0,
                "outputs_unpaired": 0,
                "token_delta": 0,
                "latency_delta_ms": 0,
                "component_call_delta": 0,
            },
        )
        item["n"] += 1
        item[outcome] += 1
        item["outputs_changed"] += row["output_changed"] is True
        item["outputs_unpaired"] += row["output_changed"] is None
        item["token_delta"] += current.tokens - prior.tokens
        item["latency_delta_ms"] += current.latency_ms - prior.latency_ms
        item["component_call_delta"] += len(current.actual_calls) - len(prior.actual_calls)
    return {"by_task": by_task, "counts": counts, "matched_advice": matched}


def _task_costs(
    tasks: list[str], candidate: dict[str, Outcome], baseline: dict[str, Outcome], clean: bool
) -> dict[str, Any]:
    """Count retries on both sides. A cheaper failure is not an improvement."""
    by_task = {}
    for key in tasks:
        new, old = candidate[key].attempts, baseline[key].attempts
        by_task[key] = {
            "token_delta": sum(a.tokens for a in new) - sum(a.tokens for a in old),
            "latency_delta_ms": sum(a.latency_ms for a in new) - sum(a.latency_ms for a in old),
        }
    slower = [k for k in tasks if by_task[k]["latency_delta_ms"] > 0]
    more_tokens = [k for k in tasks if by_task[k]["token_delta"] > 0]
    return {
        "by_task": by_task,
        "slower": slower,
        "more_tokens": more_tokens,
        "no_increase": not (slower or more_tokens) if clean else None,
    }


def _group(tasks: list[str], cells: dict[str, dict[str, Outcome]], seed: int) -> dict[str, Any]:
    stats = {arm: _arm(tasks, rows) for arm, rows in cells.items()}
    scores = {a: {k: cells[a][k].score for k in tasks} for a in ARMS if not stats[a]["missing"]}
    comparisons: dict[str, Any] = {}
    for a, b in PAIRS:
        pair = a + "-" + b
        if a not in scores or b not in scores:
            comparisons[pair] = None
            continue
        delta = contrast(scores[a], scores[b], seed=seed)
        before = stats[b]["observed_tokens"]
        # Never call an interrupted, early-exit or lower-quality run a saving.
        clean = stats[a]["successes"] == stats[b]["successes"] == len(tasks)
        comparisons[pair] = delta | {
            "task_costs": _task_costs(tasks, cells[a], cells[b], clean),
            "savings": 1 - stats[a]["observed_tokens"] / before if clean and before else None,
            "token_delta": stats[a]["observed_tokens"] - before,
            "latency_delta_ms": stats[a]["totals"]["latency_ms"] - stats[b]["totals"]["latency_ms"],
        }
    interaction = None
    if {"H2", "H3", "H4", "H5"} <= scores.keys():
        interaction = _difference(
            {
                k: scores["H5"][k] - scores["H3"][k] - scores["H4"][k] + scores["H2"][k]
                for k in tasks
            },
            seed,
        )
    return {
        "arms": stats,
        "comparisons": comparisons,
        "interaction": interaction,
        "on_demand_timing": _timings(tasks, cells),
    }


def analyze(plan: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    registration = Plan.model_validate(plan)
    tasks = {t.task_key: t for t in registration.tasks}
    if (
        len(tasks) != len(registration.tasks)
        or len({t.input_digest for t in tasks.values()}) != len(tasks)
        or registration.combo_id.keys() != ARMS.keys()
        or len(set(registration.combo_id.values())) != len(ARMS)
    ):
        raise ValueError("register unique tasks and all seven arms")
    if registration.old_core == registration.candidate_core:
        raise ValueError("old and candidate builds must differ")
    for k, t in tasks.items():
        if k in COHORTS and COHORTS[k] != t.group:
            raise ValueError("reserved task in wrong group")
        if len(t.required_evidence) != len(set(t.required_evidence)):
            raise ValueError("duplicate required evidence")
    digest = fact_digest(plan)
    cells: dict[str, dict[str, Outcome]] = {a: {} for a in ARMS}
    seen: set[str] = set()
    traces: set[str] = set()
    for raw in records:
        row = Outcome.model_validate(raw)
        if row.task_key not in tasks:
            raise ValueError("unregistered task")
        row.check(registration, tasks[row.task_key], digest)
        if row.independent_run_id in seen or row.task_key in cells[row.arm]:
            raise ValueError("reused run or duplicate task arm")
        seen.add(row.independent_run_id)
        for attempt in row.attempts:
            if attempt.trace_digest in traces:
                raise ValueError("reused attempt trace")
            traces.add(attempt.trace_digest)
        cells[row.arm][row.task_key] = row
    groups = {
        g: _group(sorted(k for k, t in tasks.items() if t.group == g), cells, registration.seed)
        for g in sorted({t.group for t in tasks.values()})
    }
    primary = {k for k, t in tasks.items() if t.group == "main"}
    required = {k for k, group in COHORTS.items() if group == "main"}
    standard = {k for k, t in tasks.items() if t.group != "holdout"}
    return {
        "plan_digest": digest,
        "complete": len(seen) == len(tasks) * len(ARMS),
        "full_38": standard == COHORTS.keys() and all(standard <= c.keys() for c in cells.values()),
        "main_20": required == primary and all(required <= c.keys() for c in cells.values()),
        "groups": groups,
        "release_authorized": False,
    }


class Receipt(Record):
    independent_run_id: Name
    outcome_digest: Digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("--plan-digest", required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    data = args.records.read_bytes()
    plan = parse_json_object(raw)
    if fact_digest(plan) != args.plan_digest:
        raise ValueError("registration digest mismatch")
    records = [parse_json_object(line) for line in data.splitlines()]
    receipt_bytes = args.receipts.read_bytes()
    expected: dict[str, str] = {}
    for line in receipt_bytes.splitlines():
        receipt = Receipt.model_validate(parse_json_object(line))
        if receipt.independent_run_id in expected:
            raise ValueError("duplicate scorer receipt")
        expected[receipt.independent_run_id] = receipt.outcome_digest
    result = analyze(plan, records)
    observed = {row["independent_run_id"]: fact_digest(row) for row in records}
    if expected != observed:
        raise ValueError("scorer receipt mismatch")
    result["receipts_sha256"] = hashlib.sha256(receipt_bytes).hexdigest()
    result["records_sha256"] = hashlib.sha256(data).hexdigest()
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
    if not result["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
