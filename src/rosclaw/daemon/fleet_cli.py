"""Workspace inventory and explicit local daemon stop fan-out."""

from __future__ import annotations

import argparse
import contextlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from rosclaw.daemon.client import (
    STOP_WARNING,
    DaemonClient,
    get_daemon_socket_path,
    request_stop,
    stop_failure,
)
from rosclaw.firstboot.workspace import get_rosclaw_home


def configure_fleet(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="fleet_command")
    status = commands.add_parser("status", help="Show fleet status")
    stop = commands.add_parser("stop", help="Stop local daemons and verify registry coverage")
    for command in (status, stop):
        command.add_argument("--workspace", help="ROSClaw workspace")
        command.add_argument("--json", action="store_true", help="Output JSON")
    stop.add_argument("--reason", default="fleet emergency stop")
    stop.add_argument(
        "--socket", action="append", help="Local rosclawd socket. Repeat once per daemon."
    )


def _workspace(args: argparse.Namespace) -> Path:
    return Path(args.workspace).expanduser() if args.workspace else get_rosclaw_home()


def cmd_fleet_status(args: argparse.Namespace) -> int:
    """Show fleet-wide body status and readiness summary."""
    from rosclaw.body.registry import BodyRegistryManager
    from rosclaw.body.resolver import BodyResolver

    workspace = _workspace(args)
    manager = BodyRegistryManager(workspace)
    bodies = manager.list_bodies()

    rows: list[dict[str, Any]] = []
    for entry in bodies:
        row: dict[str, Any] = {
            "body_id": entry.body_id,
            "nickname": entry.nickname,
            "profile_id": entry.profile_id,
            "current": entry.body_id == manager.get_current_body_id(),
            "linked": False,
            "readiness": "unknown",
        }
        with contextlib.suppress(Exception):
            resolver = BodyResolver(workspace, body_id=entry.body_id)
            row["linked"] = resolver.is_linked()
            if resolver.is_linked():
                effective = resolver.get_effective_body(recompile_if_stale=False)
                row["readiness"] = effective.readiness.get("overall", "unknown")
        rows.append(row)

    if args.json:
        print(
            json.dumps(
                {"current": manager.get_current_body_id(), "bodies": rows}, indent=2, default=str
            )
        )
        return 0

    print(f"Fleet status ({len(rows)} bodies, current: {manager.get_current_body_id()})")
    for row in rows:
        marker = "*" if row["current"] else " "
        print(
            f" {marker} {row['body_id']:<20} {row['profile_id']:<20} "
            f"linked={row['linked']:<5} readiness={row['readiness']}"
        )
    return 0


def _stop_one(path: Path, reason: str) -> dict[str, Any]:
    try:
        daemon = DaemonClient(socket_path=path, timeout_sec=2)
        return request_stop(daemon, reason, source="rosclaw.fleet.stop")
    except Exception as exc:
        return stop_failure(exc)


def cmd_fleet_stop(args: argparse.Namespace) -> int:
    # Never load an endpoint from a Body or query status before dispatch.
    if args.socket:
        paths = list(dict.fromkeys(Path(value).absolute() for value in args.socket))
    elif args.workspace:
        paths = [_workspace(args) / "run" / "rosclawd.sock"]
    else:
        paths = [get_daemon_socket_path()]
    with ThreadPoolExecutor(max_workers=min(len(paths), 32)) as pool:
        jobs = [pool.submit(_stop_one, path, args.reason) for path in paths]
        replies = [job.result() for job in jobs]

    from rosclaw.interaction.results import public_action_result

    registry_error = None
    expected: set[str] = set()
    try:
        from rosclaw.body.registry import BodyRegistryManager

        registry = BodyRegistryManager(_workspace(args))
        snapshot = registry.load()
        registry.active_id(snapshot)
        expected = set(snapshot.bodies)
        if not expected:
            registry_error = "EMPTY_REGISTRY"
    except Exception:
        registry_error = "REGISTRY_UNAVAILABLE"

    identities = Counter(
        r["robot_id"] for r in replies if isinstance(r.get("robot_id"), str) and r["robot_id"]
    )
    instances = Counter(
        r["daemon_instance_id"] for r in replies if isinstance(r.get("daemon_instance_id"), str)
    )
    duplicates = {name for name, count in identities.items() if count > 1}
    confirmed = {
        r["robot_id"]
        for r in replies
        if r.get("ok") is True
        and r["robot_id"] in expected
        and r["robot_id"] not in duplicates
        and instances[r["daemon_instance_id"]] == 1
    }
    ok = registry_error is None and expected == confirmed and len(confirmed) == len(replies)
    coverage = {
        "confirmed": sorted(confirmed),
        "unconfirmed": sorted(expected - confirmed),
        "unexpected": sorted(identities.keys() - expected),
        "duplicates": sorted(duplicates),
    }
    result = {
        "ok": ok,
        "physical_stop_observed": ok,
        "usable_for_real_execution": False,
        "registry_error": registry_error,
        **coverage,
        "results": [public_action_result(reply) for reply in replies],
        "message": "Stop observed for every registered body." if ok else STOP_WARNING,
    }
    if args.json:
        print(json.dumps(result))
    else:
        print(result["message"])
        if registry_error:
            print(registry_error)
        for field, bodies in coverage.items():
            if bodies:
                print(field, ", ".join(bodies))
        for path, reply in zip(paths, replies, strict=True):
            print(
                path, reply.get("robot_id", "?"), reply.get("error_code") or reply["final_status"]
            )
    return 0 if ok else 1


def run_fleet(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.fleet_command == "status":
        return cmd_fleet_status(args)
    if args.fleet_command == "stop":
        return cmd_fleet_stop(args)
    parser.print_help()
    return 1


def dispatch_fleet_argv(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="rosclaw fleet")
    configure_fleet(parser)
    return run_fleet(parser.parse_args(argv[1:]), parser)
