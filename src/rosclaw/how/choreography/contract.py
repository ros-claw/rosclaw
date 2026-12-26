"""Control choreography contract schema (数据库优化v4 §8.2).

A contract binds one task's control phases, reveal window, round budget,
and the patch space (what may/may not be patched, stacking rules, when
patches may apply).  It is the machine-checkable form of the run1 lesson:
slow_down + delay broke the reveal window and invalid rate went from ~4%
to 21–52%.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rosclaw.memory.rh56_telemetry import finite_number


@dataclass(frozen=True)
class ControlPhase:
    name: str
    start_event: str
    end_event: str
    maximum_duration_ms: float
    minimum_duration_ms: float = 0.0
    interruptible: bool = False


@dataclass(frozen=True)
class ControlChoreographyContract:
    """v4 §8.2 contract schema."""

    contract_id: str
    task_id: str
    skill_id: str | None
    version: str

    phases: tuple[ControlPhase, ...]

    reveal_window_start_ms: float | None
    reveal_window_end_ms: float | None
    maximum_round_duration_ms: float

    patchable_parameters: dict[str, dict[str, Any]]
    forbidden_parameters: tuple[str, ...]
    non_stackable_parameters: tuple[str, ...]

    between_round_only: tuple[str, ...]
    before_session_only: tuple[str, ...]

    required_invariants: tuple[str, ...] = field(
        default=("reveal_window_preserved", "round_budget_preserved", "non_stackable_respected")
    )

    def parameter_rule(self, name: str) -> dict[str, Any] | None:
        return self.patchable_parameters.get(name)


def contract_from_dict(raw: dict[str, Any]) -> ControlChoreographyContract:
    section = raw.get("contract", raw)
    for name in ("contract_id", "task_id"):
        if not isinstance(section.get(name), str) or not section[name].strip():
            raise ValueError(f"missing {name}")
    budget = section["maximum_round_duration_ms"]
    if not finite_number(budget) or budget <= 0:
        raise ValueError("invalid round budget")
    start, end = section.get("reveal_window_start_ms"), section.get("reveal_window_end_ms")
    if (start is not None or end is not None) and not (
        finite_number(start) and finite_number(end) and 0 <= start <= end <= budget
    ):
        raise ValueError("invalid reveal window")
    names = set()
    for phase in section["phases"]:
        name = phase.get("name")
        lo, hi = phase.get("minimum_duration_ms", 0), phase["maximum_duration_ms"]
        if (
            not isinstance(name, str)
            or not name.strip()
            or name in names
            or not finite_number(lo)
            or not finite_number(hi)
            or not 0 <= lo <= hi
        ):
            raise ValueError("invalid or duplicate phase")
        names.add(name)
    for key, rule in section.get("patchable_parameters", {}).items():
        kind = rule.get("type", "number")
        if kind == "boolean":
            continue
        lo, hi = rule.get("min"), rule.get("max")
        if (
            kind not in ("integer", "number")
            or not finite_number(lo)
            or not finite_number(hi)
            or lo > hi
        ):
            raise ValueError(f"invalid parameter bounds for {key}")
    phases = tuple(
        ControlPhase(
            name=str(item["name"]),
            start_event=str(item["start_event"]),
            end_event=str(item["end_event"]),
            maximum_duration_ms=float(item["maximum_duration_ms"]),
            minimum_duration_ms=float(item.get("minimum_duration_ms") or 0.0),
            interruptible=bool(item.get("interruptible", False)),
        )
        for item in section["phases"]
    )
    return ControlChoreographyContract(
        contract_id=str(section["contract_id"]),
        task_id=str(section["task_id"]),
        skill_id=section.get("skill_id"),
        version=str(section.get("version", "1.0")),
        phases=phases,
        reveal_window_start_ms=section.get("reveal_window_start_ms"),
        reveal_window_end_ms=section.get("reveal_window_end_ms"),
        maximum_round_duration_ms=float(section["maximum_round_duration_ms"]),
        patchable_parameters=dict(section.get("patchable_parameters") or {}),
        forbidden_parameters=tuple(section.get("forbidden_parameters") or ()),
        non_stackable_parameters=tuple(section.get("non_stackable_parameters") or ()),
        between_round_only=tuple(section.get("between_round_only") or ()),
        before_session_only=tuple(section.get("before_session_only") or ()),
        required_invariants=tuple(section.get("required_invariants") or ()),
    )


def load_contract(path: str) -> ControlChoreographyContract:
    import yaml

    try:
        with open(path, encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        if not isinstance(raw, dict) or not isinstance(raw.get("contract", raw), dict):
            raise ValueError("expected choreography contract")
        contract = contract_from_dict(raw)
    except (yaml.YAMLError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("invalid choreography contract") from exc
    if not contract.phases or not contract.task_id or not contract.contract_id:
        raise ValueError("incomplete choreography contract")
    return contract


def load_replay_contract(path: str | None) -> ControlChoreographyContract:
    """Bundle names resolve identically in an installed wheel and a source tree."""
    if path in (None, "rh56_rps_v1"):
        from rosclaw.body.rh56.resources import rh56_config_path

        path = str(rh56_config_path("choreography/rh56_rps_v1.yaml"))
    return load_contract(path)
