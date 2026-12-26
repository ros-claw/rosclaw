"""``rosclaw regime`` CLI handlers (数据库优化v4 §15).

rosclaw regime status      — current regime of the latest session
rosclaw regime explain     — why that label was assigned
rosclaw regime replay      — regime timeline + transitions over a session
rosclaw regime transitions — confirmed transitions only
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .builder import CurrentRegimeBuilder
from .detector import RegimeChangeDetector
from .explain import explain_regime
from .models import load_regime_config
from .session_samples import (
    builder_identity,
    latest_session_dir,
    recorded_regime_inputs,
    resolve_session_dir,
)

_DEFAULT_DATA_ROOT = "~/.rosclaw/practice/runs/rh56_rps"


def _emit(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    sys.stdout.flush()


def _load_builder(args: argparse.Namespace) -> CurrentRegimeBuilder:
    thresholds, _ = load_regime_config(getattr(args, "config", None))
    return CurrentRegimeBuilder(thresholds)


def _recording(args: argparse.Namespace):
    root = getattr(args, "data_root", None) or _DEFAULT_DATA_ROOT
    practice_id = getattr(args, "practice_id", None)
    directory = (
        resolve_session_dir(root, practice_id)
        if practice_id is not None
        else latest_session_dir(root)
    )
    scope, _, samples = recorded_regime_inputs(
        directory,
        hand=getattr(args, "hand", "right"),
        robot_id=getattr(args, "robot_id", None),
        body_id=getattr(args, "body_id", None),
        task_id=getattr(args, "task_id", None),
    )
    return directory, scope, samples


def _inspect(args: argparse.Namespace, *, explain: bool) -> int:
    try:
        directory, scope, samples = _recording(args)
        builder = _load_builder(args)
    except (OSError, ValueError) as exc:
        _emit({"ok": False, "error": str(exc)})
        return 2
    regime = builder.build(
        samples, now=samples[-1].available_at, **builder_identity(scope, samples)
    )
    result = {"explanation": explain_regime(regime)} if explain else {"regime": regime.to_dict()}
    _emit(
        {
            "session_dir": str(directory),
            "sample_count": len(samples),
            "recording": scope,
            "verification": samples[-1].verification,
            **result,
        }
    )
    return 0


def cmd_regime_status(args: argparse.Namespace) -> int:
    return _inspect(args, explain=False)


def cmd_regime_explain(args: argparse.Namespace) -> int:
    return _inspect(args, explain=True)


def cmd_regime_replay(args: argparse.Namespace) -> int:
    try:
        session_dir, scope, samples = _recording(args)
        builder = _load_builder(args)
    except (OSError, ValueError) as exc:
        _emit({"ok": False, "error": str(exc)})
        return 2
    identity = builder_identity(scope, samples)
    detector = RegimeChangeDetector()

    timeline: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []
    # Replay the regime as it would have been computed at each round —
    # the same windowed evidence the live system would have had then.
    for index in range(1, len(samples) + 1):
        regime = builder.build(
            samples[:index],
            rounds_completed=index,
            now=samples[index - 1].available_at,
            **identity,
        )
        transition = detector.observe(regime)
        timeline.append(
            {
                "round": index,
                "verification": samples[index - 1].verification,
                "timestamp": samples[index - 1].available_at,
                "regime_label": regime.regime_label,
                "confidence": regime.confidence,
                "temperature_c": regime.temperature_c,
                "position_error_p95": regime.position_error_p95,
            }
        )
        if transition is not None:
            transitions.append(transition.to_dict())
    output = {
        "session_dir": str(session_dir),
        "rounds": len(samples),
        "recording": scope,
        "transitions": transitions,
    }
    if not getattr(args, "transitions_only", False):
        output["timeline"] = timeline
    _emit(output)
    return 0


def cmd_regime_transitions(args: argparse.Namespace) -> int:
    args.transitions_only = True
    return cmd_regime_replay(args)


def cmd_regime_build_envelopes(args: argparse.Namespace) -> int:
    """Backfill OBSERVED applicability envelopes for the memories
    distilled from one practice session (v4 §5 — closes the
    distill → matcher link on real corpora)."""
    from rosclaw.storage.factory import open_memory_store

    from .session_envelopes import build_session_envelopes

    store, _ = open_memory_store(args)
    try:
        result = build_session_envelopes(
            args.session_dir,
            store,
            hand=getattr(args, "hand", "right"),
        )
    finally:
        store.disconnect()
    _emit(result)
    return 0 if result.get("ok") else 1


def _missing_command(args: argparse.Namespace) -> int:
    print("regime requires a subcommand: status|explain|replay|transitions|build-envelopes")
    return 1


def register_regime_commands(subparsers: Any) -> None:
    """Register the ``rosclaw regime`` command group."""
    parser = subparsers.add_parser("regime", help="Operating regime inspection (v4, PR-MEM-6)")
    parser.set_defaults(handler=_missing_command)
    regime_sub = parser.add_subparsers(dest="regime_command")

    def _common(p: Any) -> None:
        p.add_argument("--data-root", default=_DEFAULT_DATA_ROOT)
        p.add_argument("--config", default=None)
        p.add_argument("--hand", choices=["left", "right"], default="right")
        p.add_argument("--robot-id", default=None)
        p.add_argument("--body-id", default=None)
        p.add_argument("--task-id", default=None)

    p = regime_sub.add_parser("status", help="Regime at the last recorded round")
    _common(p)
    p.set_defaults(handler=cmd_regime_status)

    p = regime_sub.add_parser("explain", help="Why the last recorded label was assigned")
    _common(p)
    p.set_defaults(handler=cmd_regime_explain)

    p = regime_sub.add_parser("replay", help="Regime timeline + transitions over a session")
    _common(p)
    p.add_argument("--practice-id", default=None)
    p.set_defaults(handler=cmd_regime_replay)

    p = regime_sub.add_parser("transitions", help="Confirmed regime transitions only")
    _common(p)
    p.add_argument("--practice-id", default=None)
    p.set_defaults(handler=cmd_regime_transitions)

    p = regime_sub.add_parser(
        "build-envelopes",
        help="Backfill OBSERVED applicability envelopes from one session's telemetry",
    )
    p.add_argument("session_dir", help="Practice session directory (contains raw/events.jsonl)")
    p.add_argument("--hand", choices=["left", "right"], default="right")
    p.add_argument("--backend", default=None, help="Knowledge-store backend (default: SeekDB SQL)")
    p.add_argument("--seekdb-url", default=None, help="SeekDB server DSN (implies seekdb_server)")
    p.add_argument("--v2-path", default=None, help="Local SeekDB runtime directory")
    p.set_defaults(handler=cmd_regime_build_envelopes)
