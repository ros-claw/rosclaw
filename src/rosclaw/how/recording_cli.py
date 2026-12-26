"""Parser shared by the installed entrypoint and full CLI.

Keep SQL clients and the decision pipeline out of help and file-only replay.
"""

import argparse
from typing import Any


def register_recording_commands(subparsers: Any) -> None:
    from .choreography.cli import register_replay_patch_command

    register_selective_commands(subparsers)
    register_replay_patch_command(subparsers)


def _decide(args: argparse.Namespace) -> int:
    from .selective.cli import cmd_how_decide

    return cmd_how_decide(args)


def _metrics(args: argparse.Namespace) -> int:
    from .selective.cli import cmd_how_selective_metrics

    return cmd_how_selective_metrics(args)


def register_selective_commands(how_subparsers: Any) -> None:
    """Register selective-intervention subcommands into the how group."""
    from rosclaw_receipts.states import EvidenceDomain

    p = how_subparsers.add_parser(
        "decide", help="Selective APPLY/SUGGEST/ABSTAIN/ESCALATE for a failure (v4, PR-HOW-3)"
    )
    p.add_argument("--failure", required=True, help="Failure symptom, e.g. joint_not_reached")
    p.add_argument("--body", required=True, help="Body instance, e.g. rh56_right_01")
    p.add_argument("--joint", default=None, help="Joint name, e.g. middle")
    p.add_argument("--robot-id", default=None)
    p.add_argument("--task-id", default=None)
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--data-root", default=None, help="practice runs root for regime building")
    p.add_argument("--config", default=None, help="regime thresholds YAML")
    p.add_argument(
        "--choreography-contract",
        default=None,
        help="choreography contract YAML (enables the APPLY rung)",
    )
    p.add_argument("--v2-path", default=None, help="Local SeekDB runtime directory")
    p.add_argument(
        "--backend",
        choices=["seekdb_embedded", "seekdb_server", "mysql", "memory"],
        default=None,
    )
    p.add_argument("--seekdb-url", default=None)
    p.set_defaults(how_handler=_decide)

    p = how_subparsers.add_parser(
        "selective-metrics",
        help="Coverage / abstention / selective harm risk + gate report (v4 §7.5)",
    )
    p.add_argument("--v2-path", default=None)
    p.add_argument(
        "--backend",
        choices=["seekdb_embedded", "seekdb_server", "mysql", "memory"],
        default=None,
    )
    p.add_argument("--seekdb-url", default=None)
    p.add_argument("--domain", choices=[d.value for d in EvidenceDomain], default="HARDWARE")
    p.set_defaults(how_handler=_metrics)
