"""Read-only archive commands for recorded RH56 experiments."""

from __future__ import annotations

import argparse
import json
from typing import Any

import yaml

from .orchestrator import orchestrator_for


def _emit(payload: dict[str, Any]) -> int:
    print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if payload.get("ok") is True else 1


def _read(args: argparse.Namespace, *, propose: bool = False) -> int:
    try:
        archive = orchestrator_for(args.config)
        return _emit(
            archive.propose(max_candidates=args.max_candidates)
            if propose
            else archive.report(include_sessions=getattr(args, "sessions", False))
        )
    except (
        ValueError,
        OSError,
        yaml.YAMLError,
        TypeError,
        AttributeError,
        OverflowError,
        RecursionError,
    ):
        return _emit(
            {"ok": False, "hardware_qualified": False, "blocked": "INVALID_OR_MISSING_ARCHIVE"}
        )


def cmd_acceptance_evo_rps_propose(args: argparse.Namespace) -> int:
    return _read(args, propose=True)


def add_acceptance_parser(subparsers: Any) -> None:
    group = subparsers.add_parser("acceptance", help="Inspect historical acceptance evidence")
    archive = group.add_subparsers(required=True).add_parser("evo-rps", help="Read RH56 archives")
    phases = archive.add_subparsers(required=True, dest="phase")
    for name, help_text in (
        ("report", "Inspect a recorded manifest without accessing hardware"),
        ("propose", "Preview changes for the last recorded failure without applying them"),
    ):
        phase = phases.add_parser(name, help=help_text)
        phase.add_argument("--config", type=str, required=True, help="Original experiment YAML")
        if name == "report":
            phase.add_argument("--sessions", action="store_true", help="Include archived sessions")
            phase.set_defaults(func=_read)
        else:
            phase.add_argument("--max-candidates", type=int, default=8)
            phase.set_defaults(func=cmd_acceptance_evo_rps_propose)


def dispatch_acceptance_argv(argv: list[str]) -> int:
    if (
        argv[1:2] == ["evo-rps"]
        and len(argv) > 2
        and argv[2]
        in {"prepare", "baseline", "canary", "validate", "distill", "promote", "recurrence"}
    ):
        return _emit(
            {
                "ok": False,
                "blocked": "DIRECT_HARDWARE_RUNNER_RETIRED",
                "message": "Use report or propose with --config for archives. Live actions require a supported Robot Pack and rosclawd.",
            }
        )
    parser = argparse.ArgumentParser(prog="rosclaw", allow_abbrev=False)
    add_acceptance_parser(parser.add_subparsers(required=True))
    args = parser.parse_args(argv)
    return args.func(args)
