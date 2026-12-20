"""Separate operator terminal, public enrollment handoff and local compatibility service."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from rosclaw.operatord.enrollment import EnrollmentError


def _parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="rosclaw operatord", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in (
        "enroll",
        "export-public",
        "status",
        "review",
        "start",
        "register-daemon",
        "list-daemon",
        "revoke-daemon",
    ):
        sub = commands.add_parser(command, allow_abbrev=False)
        sub.add_argument(
            "--home",
            type=Path,
            default=Path(os.environ.get("ROSCLAW_HOME", Path.home() / ".rosclaw")),
        )
        if command == "register-daemon":
            sub.add_argument("--public-record", type=Path, required=True)
            sub.add_argument("--operator-uid", type=int, required=True)
            sub.add_argument("--record-sha256", required=True)
        if command == "revoke-daemon":
            sub.add_argument("enrollment_id")
        if command == "review":
            sub.add_argument("proposal_id")
    seen: set[str] = set()
    for item in argv:
        name = item.partition("=")[0]
        if name.startswith("--"):
            if name in seen:
                parser.error("duplicate option")
            seen.add(name)
    return parser.parse_args(argv)


def dispatch_operatord_argv(argv: list[str]) -> int | None:
    if argv[:1] != ["operatord"]:
        return None
    if "--help" in argv or "-h" in argv:
        print(
            "用法: rosclaw operatord <command> [--home DIR]\n"
            "Operator account: enroll | export-public | review PROPOSAL_ID | status\n"
            "Administrator: register-daemon --public-record FILE --operator-uid UID "
            "--record-sha256 DIGEST | list-daemon | revoke-daemon ENROLLMENT_ID\n"
            "review requires ROSCLAW_DAEMON_UID and an independent foreground terminal.\n"
            "start runs the trusted-host MCP compatibility service."
        )
        return 0
    from rosclaw.daemon.client import DaemonClientError

    try:
        args = _parse(argv[1:])
    except SystemExit:
        return 2
    try:
        result = _dispatch(args)
    except (OSError, ValueError, EnrollmentError, DaemonClientError) as exc:
        print(
            json.dumps(
                {"error": getattr(exc, "code", "OPERATOR_UNAVAILABLE"), "message": str(exc)}
            ),
            file=sys.stderr,
        )
        return 2
    except KeyboardInterrupt:
        return 0 if args.command == "start" else 130
    if result is not None:
        print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def _dispatch(args: argparse.Namespace) -> dict[str, Any] | None:
    from rosclaw.daemon.client import DaemonClient
    from rosclaw.operatord.enrollment import enroll, load_identity, read_public_record

    home: Path = args.home.expanduser().absolute()
    keys = home / "operatord"
    if args.command == "enroll":
        return enroll(keys).public_record()
    if args.command == "export-public":
        return load_identity(keys).public_record()
    if args.command == "status":
        try:
            identity = load_identity(keys)
        except EnrollmentError:
            identity = None
        sock = home / "run" / "operatord.sock"
        return {
            "enrolled": identity is not None,
            "enrollment_id": identity.enrollment_id if identity else None,
            "fingerprint": identity.fingerprint if identity else None,
            "socket": str(sock),
            "socket_present": sock.is_socket(),
        }
    if args.command == "start":
        asyncio.run(_serve(home))
        return None
    if args.command == "review":
        from rosclaw.operatord.review import review

        return review(DaemonClient(), load_identity(keys), args.proposal_id)

    admin = DaemonClient(expected_daemon_uid=os.geteuid())
    if args.command == "register-daemon":
        record = read_public_record(args.public_record, args.operator_uid, args.record_sha256)
        reply = admin.register_operator_enrollment(
            record["enrollment_id"],
            public_key_pem=record["public_key_pem"],
            operator_uid=args.operator_uid,
        )
        if (
            reply.get("registered") is not True
            or reply.get("status") != "active"
            or type(reply.get("operator_uid")) is not int
            or any(
                reply.get(key) != record[key]
                for key in ("enrollment_id", "operator_uid", "fingerprint")
            )
        ):
            raise EnrollmentError("Registration acknowledgement mismatch. Check list-daemon")
        return reply
    if args.command == "list-daemon":
        return admin.list_operator_enrollments()
    if args.command == "revoke-daemon":
        return admin.revoke_operator_enrollment(args.enrollment_id)
    raise ValueError("Unknown operator command")


async def _serve(home: Path) -> None:
    from rosclaw.daemon.client import get_daemon_socket_path
    from rosclaw.operatord.server import run_operatord

    daemon = await run_operatord(home=home, daemon_socket=get_daemon_socket_path())
    try:
        print(f"rosclaw-operatord listening on {daemon._path}")
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.Event().wait()
    finally:
        await daemon.stop()
