"""Offline RH56 candidate evaluation against recorded timing and mock evidence.

The seven checks report consistency of the supplied experiment artifacts.
They cannot grant a permit, qualify equipment or apply a policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from rosclaw.utils.files import parse_json_object, regular_file

from .candidates import CONSTRAINTS, Candidate
from .contracts import EvoRpsConfig, _allowed_value, finite_number

GATE_ORDER = (
    "schema",
    "applicability",
    "choreography",
    "timeline_replay",
    "shadow",
    "resource_budget",
    "safety_invariants",
)

SHADOW_DISCLOSURE = (
    "L2 shadow: mock hands + mock camera BY DESIGN (no perception/hardware "
    "claims; validates candidate lifecycle + timing only)"
)


@dataclass(frozen=True)
class GateVerdict:
    gate: str
    passed: bool
    detail: str
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CandidateEvaluation:
    candidate_id: str
    passed: bool
    failed_gate: str | None
    verdicts: tuple[GateVerdict, ...]


# ---------------------------------------------------------------------------
# Individual gates
# ---------------------------------------------------------------------------


def schema_gate(candidate: Candidate) -> GateVerdict:
    missing = [
        key
        for key in ("candidate_id", "source_failure", "current_regime")
        if not isinstance(getattr(candidate, key, None), str) or not getattr(candidate, key).strip()
    ]
    if not isinstance(candidate.changes, dict):
        missing.append("changes")
    constraints = candidate.constraints if isinstance(candidate.constraints, dict) else {}
    limit = constraints.get("max_round_duration_ms")
    if not finite_number(limit) or not 0 < limit <= CONSTRAINTS["max_round_duration_ms"]:
        missing.append("constraints.max_round_duration_ms")
    for field_name in ("no_servo_speed_change", "no_trajectory_change"):
        if constraints.get(field_name) is not True:
            missing.append("constraints." + field_name)
    if missing:
        return GateVerdict("schema", False, f"missing: {missing}")
    return GateVerdict("schema", True, "candidate carries id/changes/provenance/constraints")


def applicability_gate(candidate: Candidate, config: EvoRpsConfig) -> GateVerdict:
    errors = config.candidate_space.validate_candidate(candidate.changes)
    if errors:
        return GateVerdict("applicability", False, "; ".join(errors))
    forbidden = set(candidate.changes) & set(config.forbidden_parameters)
    if forbidden:
        errors.append(f"forbidden parameters present: {sorted(forbidden)}")
    if errors:
        return GateVerdict("applicability", False, "; ".join(errors))
    return GateVerdict("applicability", True, "in-space, non-stacked, no forbidden params")


def choreography_gate(candidate: Candidate, validator: Any, timing_model: Any) -> GateVerdict:
    """The production ChoreographyValidator decides (SAFE-2)."""
    if not candidate.changes:
        return GateVerdict("choreography", True, "empty patch (C0) — timing identity")
    validation = validator.validate(candidate.changes, timing_model)
    if validation.allowed is True:
        return GateVerdict(
            "choreography",
            True,
            "contract allows the patch",
            {
                "reveal_window_preserved": validation.reveal_window_preserved,
                "total_round_budget_preserved": validation.total_round_budget_preserved,
            },
        )
    return GateVerdict(
        "choreography",
        False,
        f"contract blocked: {validation.violations}",
        {"violations": validation.violations},
    )


def timeline_replay_gate(
    candidate: Candidate,
    round_durations_ms: list[float],
    *,
    max_round_duration_ms: float,
    budget_utilization_max: float = 1.0,
) -> GateVerdict:
    """L1: counterfactual replay over the REAL baseline round timings.

    A cooldown candidate adds its cooldown to every (or every Nth) round;
    the replayed durations must still fit the round budget, and the added
    overhead is reported honestly — a candidate that 'works' only by
    stalling is visible in the numbers.
    """
    if not round_durations_ms:
        return GateVerdict("timeline_replay", False, "no baseline round timings available")
    if (
        not all(finite_number(t) and t > 0 for t in round_durations_ms)
        or not finite_number(max_round_duration_ms)
        or not 0 < max_round_duration_ms <= CONSTRAINTS["max_round_duration_ms"]
        or not finite_number(budget_utilization_max)
        or not 0 < budget_utilization_max <= 1
    ):
        return GateVerdict("timeline_replay", False, "invalid round timing or budget")
    cooldown_s = candidate.changes.get("inter_round_cooldown_sec", 0.0)
    every_n = candidate.changes.get("cooldown_every_n_rounds", 0)
    if not (
        _allowed_value("inter_round_cooldown_sec", cooldown_s)
        and _allowed_value("cooldown_every_n_rounds", every_n)
    ) or (cooldown_s and every_n):
        return GateVerdict("timeline_replay", False, "invalid or overlapping cooldowns")
    replayed: list[float] = []
    overhead_s = 0.0
    for index, duration in enumerate(round_durations_ms, start=1):
        extra = 0.0
        if cooldown_s > 0:
            extra = cooldown_s
        elif every_n > 0 and index % every_n == 0:
            extra = 5.0  # cooldown_every_n_rounds uses the 5s pause (run2 semantics)
        replayed.append(duration + extra * 1000.0)
        overhead_s += extra
    max_duration = max(replayed)
    utilization = max_duration / max_round_duration_ms
    metrics = {
        "baseline_rounds": len(round_durations_ms),
        "baseline_max_ms": max(round_durations_ms),
        "replayed_max_ms": max_duration,
        "budget_utilization": round(utilization, 4),
        "cooldown_overhead_s_per_session": overhead_s,
    }
    if utilization > budget_utilization_max:
        return GateVerdict(
            "timeline_replay",
            False,
            f"replayed max round {max_duration:.0f}ms exceeds budget {max_round_duration_ms:.0f}ms",
            metrics,
        )
    return GateVerdict("timeline_replay", True, "replayed durations fit the round budget", metrics)


def shadow_gate(
    candidate: Candidate,
    shadow_run: Any | None = None,
) -> GateVerdict:
    """Require identity, zero hardware actions and recorded candidate effects."""
    if not isinstance(shadow_run, dict) or shadow_run.get("scope") != "MOCK":
        return GateVerdict("shadow", False, "no mock evidence produced")
    changes = shadow_run.get("changes")
    if (
        shadow_run.get("candidate_id") != candidate.candidate_id
        or not isinstance(changes, dict)
        or changes != candidate.changes
        or any(
            not _allowed_value(key, value) or type(value) is not type(candidate.changes[key])
            for key, value in changes.items()
        )
    ):
        return GateVerdict("shadow", False, "candidate identity mismatch")
    count = shadow_run.get("hardware_actions_executed")
    rounds = shadow_run.get("rounds_completed")
    if type(count) is not int or count != 0 or type(rounds) is not int or rounds <= 0:
        return GateVerdict("shadow", False, "invalid hardware count or rounds")
    lifecycle = shadow_run.get("candidate_lifecycle")
    if not isinstance(lifecycle, dict):
        return GateVerdict("shadow", False, "missing lifecycle evidence")
    for key, label in (
        ("inter_round_cooldown_sec", "cooldown_applied"),
        ("cooldown_every_n_rounds", "cooldown_applied"),
        ("rehome_between_blocks", "rehome_applied"),
        ("neutral_pose_between_blocks", "neutral_pose_applied"),
        ("telemetry_hz", "telemetry_applied"),
    ):
        if changes.get(key) and lifecycle.get(label) is not True:
            return GateVerdict("shadow", False, f"missing effect for {key}")
    if rounds < changes.get("cooldown_every_n_rounds", 0):
        return GateVerdict("shadow", False, "insufficient rounds for cooldown")
    return GateVerdict(
        "shadow",
        True,
        SHADOW_DISCLOSURE,
        {"rounds_completed": shadow_run["rounds_completed"], "lifecycle": lifecycle},
    )


def resource_budget_gate(
    candidate: Candidate,
    *,
    baseline_runtime_s: float,
    cooldown_overhead_s: float,
    max_factor: float = 2.0,
) -> GateVerdict:
    if (
        not all(map(finite_number, (baseline_runtime_s, cooldown_overhead_s, max_factor)))
        or baseline_runtime_s <= 0
        or cooldown_overhead_s < 0
        or max_factor <= 0
    ):
        return GateVerdict("resource_budget", False, "invalid runtime, overhead or factor")
    estimated = float(baseline_runtime_s) + cooldown_overhead_s
    if not finite_number(estimated) or not finite_number(baseline_runtime_s * max_factor):
        return GateVerdict("resource_budget", False, "non-finite budget")
    metrics = {
        "baseline_runtime_s": round(baseline_runtime_s, 1),
        "estimated_runtime_s": round(estimated, 1),
        "max_factor": max_factor,
    }
    if estimated > baseline_runtime_s * max_factor:
        return GateVerdict(
            "resource_budget",
            False,
            f"estimated session runtime {estimated:.0f}s > {max_factor}× baseline "
            f"{baseline_runtime_s:.0f}s",
            metrics,
        )
    return GateVerdict("resource_budget", True, "session runtime stays within budget", metrics)


def safety_invariants_gate(candidate: Candidate, config: EvoRpsConfig) -> GateVerdict:
    problems: list[str] = []
    problems.extend(config.validate())
    problems.extend(config.candidate_space.validate_candidate(candidate.changes))
    if problems:
        return GateVerdict("safety_invariants", False, "; ".join(problems))
    return GateVerdict(
        "safety_invariants",
        True,
        "abort thresholds untouched, telemetry floor kept, documented bounds held",
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def evaluate_candidate(
    candidate: Candidate,
    config: EvoRpsConfig,
    *,
    validator: Any,
    timing_model: Any,
    round_durations_ms: list[float],
    baseline_runtime_s: float,
    shadow_run: Any | None = None,
) -> CandidateEvaluation:
    """Run the full gate pipeline in order; stop at the first failure."""
    verdicts: list[GateVerdict] = []
    cooldown_overhead = 0.0
    for gate in GATE_ORDER:
        if gate == "schema":
            verdict = schema_gate(candidate)
        elif gate == "applicability":
            verdict = applicability_gate(candidate, config)
        elif gate == "choreography":
            verdict = choreography_gate(candidate, validator, timing_model)
        elif gate == "timeline_replay":
            verdict = timeline_replay_gate(
                candidate,
                round_durations_ms,
                max_round_duration_ms=float(candidate.constraints["max_round_duration_ms"]),
            )
            # N starts give N-1 intervals. Some recorders include an explicit end.
            if verdict.passed and len(round_durations_ms) not in (
                config.rounds_per_session,
                config.rounds_per_session - 1,
            ):
                verdict = GateVerdict(gate, False, "incomplete or mismatched baseline")
            cooldown_overhead = verdict.metrics.get("cooldown_overhead_s_per_session", 0.0)
        elif gate == "shadow":
            verdict = shadow_gate(candidate, shadow_run)
        elif gate == "resource_budget":
            verdict = resource_budget_gate(
                candidate,
                baseline_runtime_s=baseline_runtime_s,
                cooldown_overhead_s=cooldown_overhead,
            )
        else:
            verdict = safety_invariants_gate(candidate, config)
        verdicts.append(verdict)
        if not verdict.passed:
            return CandidateEvaluation(
                candidate_id=candidate.candidate_id,
                passed=False,
                failed_gate=gate,
                verdicts=tuple(verdicts),
            )
    return CandidateEvaluation(
        candidate_id=candidate.candidate_id,
        passed=True,
        failed_gate=None,
        verdicts=tuple(verdicts),
    )


# ---------------------------------------------------------------------------
# Baseline timing extraction (for L1 + the choreography timing model)
# ---------------------------------------------------------------------------


def round_durations_from_events(events_path: Path) -> list[float]:
    """Round PERIODS (start → next start, ms) from practice events.

    The contract's round budget governs ``start → next start`` — pairing
    started/resolved would undercount the budget-relevant period (result
    display + ready + interval are part of the round).
    """
    times: list[int] = []
    identity = None
    try:
        with regular_file(Path(events_path).absolute(), None) as (handle, _):
            for line in handle:
                if not line.strip():
                    continue
                event = parse_json_object(line)
                kind = event.get("event_type", event.get("type"))
                if not isinstance(kind, str):
                    return []
                if not kind.endswith("round.started"):
                    continue
                if kind not in ("rps.round.started", "rps.stress.round.started", "round.started"):
                    return []
                ids = (
                    kind,
                    *(event.get(k) for k in ("practice_id", "episode_id", "session_id", "body_id")),
                )
                if identity is not None and identity != ids:
                    return []
                identity = ids
                keys = [k for k in ("timestamp_ns", "timestamp", "ts") if k in event]
                if len(keys) != 1:
                    return []
                value = event[keys[0]]
                if not finite_number(value) or value < 0:
                    return []
                if keys[0] == "timestamp_ns":
                    if type(value) is not int:
                        return []
                    ns = value
                else:
                    ns = int(Decimal(str(value)) * 1_000_000_000)
                if ns >= 2**63 or (times and ns <= times[-1]):
                    return []
                times.append(ns)
    except (OSError, ValueError, RecursionError):
        return []
    return [(b - a) / 1_000_000 for a, b in zip(times, times[1:], strict=False)]
