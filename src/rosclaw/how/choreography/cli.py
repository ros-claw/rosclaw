"""``rosclaw how replay-patch`` — counterfactual patch replay (v4 §8.5/§15).

输出::

    原始 Timeline
    补丁后 Timeline
    违反的 Phase
    预计 Reveal Offset
    回放通过仅表示满足建模条件，不能授予真机实验权限

All timing patches must pass replay before any real-machine experiment.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rosclaw.memory.regime.cli import _DEFAULT_DATA_ROOT
from rosclaw.memory.regime.session_samples import (
    ROUND_RESOLVED,
    observed_rounds,
    resolve_session_dir,
)
from rosclaw.memory.rh56_telemetry import finite_number
from rosclaw.practice.storage.events import read_session

from .contract import load_replay_contract
from .timing import RoundTiming, build_timing_model
from .validator import ChoreographyValidator


def _emit(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    sys.stdout.flush()


def _rounds_from_events(events: list[dict[str, Any]]) -> list[RoundTiming]:
    rounds: list[RoundTiming] = []
    for _, info in observed_rounds(events):
        started = info["started_at"]
        end = info.get("ended_at")
        latency = info.get("latency_ms")
        if end is not None and (not finite_number(end) or end < started):
            raise ValueError("invalid recorded end time")
        if latency is not None and (not finite_number(latency) or latency < 0):
            raise ValueError("invalid recorded latency")
        rounds.append(
            RoundTiming(
                started_at=float(started),
                ended_at=end,
                reveal_at=float(started) + latency / 1000.0 if latency is not None else None,
            )
        )
    if len(rounds) != sum(e.get("event_type") == ROUND_RESOLVED for e in events):
        raise ValueError("missing or invalid recorded round start")
    if any(r.started_at < 0 for r in rounds) or any(
        a.started_at >= b.started_at for a, b in zip(rounds, rounds[1:], strict=False)
    ):
        raise ValueError("invalid recorded round sequence")
    if not rounds or len(rounds) < 2 and rounds[0].ended_at is None:
        raise ValueError("no measured round timing")
    return rounds


def _parameters(path: str) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or any(
        type(v) is not bool and not finite_number(v) for v in data.values()
    ):
        raise ValueError("expected an object of finite numeric or boolean parameters")
    return data


def cmd_how_replay_patch(args: argparse.Namespace) -> int:
    try:
        contract = load_replay_contract(getattr(args, "contract", None))
        patch = _parameters(args.patch)
        params = getattr(args, "current_params", None)
        current_parameters = _parameters(params) if params is not None else {}
        session_dir = resolve_session_dir(
            getattr(args, "data_root", None) or _DEFAULT_DATA_ROOT, args.practice_id
        )
        identity, events = read_session(session_dir)
        if identity["practice_id"] not in (None, args.practice_id):
            raise ValueError("recording practice_id mismatch")
        if identity["task_id"] not in (None, contract.task_id) or (
            contract.skill_id and identity["skill_id"] != contract.skill_id
        ):
            raise ValueError("recording does not match choreography contract")
        rounds = _rounds_from_events(events)
        model = build_timing_model(contract, rounds, current_parameters=current_parameters)
        validation = ChoreographyValidator(contract).validate(patch, model)
    except (ValueError, OSError) as exc:
        _emit(
            {
                "ok": False,
                "error": str(exc),
                "replay_only": True,
                "allowed_for_real_experiment": False,
            }
        )
        return 2

    output = {
        "contract_id": contract.contract_id,
        "session_dir": str(session_dir),
        "rounds_observed": len(rounds),
        "recording": {
            key: identity[key]
            for key in ("practice_id", "task_id", "skill_id", "robot_id", "session_id")
        },
        "replay_only": True,
        "patch": patch,
        "original_timeline_ms": validation.original_phase_durations,
        "patched_timeline_ms": validation.patched_phase_durations,
        "expected_reveal_offset_ms": validation.expected_reveal_offset_ms,
        "reveal_window_ms": [
            contract.reveal_window_start_ms,
            contract.reveal_window_end_ms,
        ],
        "violations": validation.violations,
        "typical_round_ms": model.round_interval_ms,
        "observed_max_round_ms": model.observed_max_round_ms,
        "phase_timing_source": "contract_midpoints_with_estimated_cooldown",
        "reveal_observations": sum(r.reveal_at is not None for r in rounds),
        "allowed_for_real_experiment": False,
        "validation": validation.to_dict(),
    }
    _emit(output)
    return 0 if validation.allowed else 1


def register_replay_patch_command(how_subparsers: Any) -> None:
    p = how_subparsers.add_parser(
        "replay-patch",
        help="Counterfactual patch replay against a contract (v4 §8.5, PR-SAFE-2)",
    )
    p.add_argument("--practice-id", required=True)
    p.add_argument("--patch", required=True, help="patch JSON file (parameter → value)")
    p.add_argument("--contract", default=None)
    p.add_argument("--current-params", default=None, help="current parameter JSON (optional)")
    p.add_argument("--data-root", default=None)
    p.set_defaults(how_handler=cmd_how_replay_patch)
