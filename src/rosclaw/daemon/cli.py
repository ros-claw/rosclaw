"""Command-line entry points for rosclawd and its northbound client."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import signal
import stat
import sys
from pathlib import Path
from typing import Any

from rosclaw.contracts.observation import OBSERVER_SOURCES
from rosclaw.daemon.client import (
    DEFAULT_FIRST_OBSERVATION_WAIT_SEC,
    SYSTEM_DAEMON_SOCKET_PATH,
    DaemonClient,
    DaemonClientError,
    get_daemon_socket_path,
)
from rosclaw.daemon.protocol import CAPABILITY_STATUS_FILTERS


def build_daemon_runtime(robot_id: str, *, observe_only: str | None = None) -> Any:
    """Build the control-plane Runtime without asynchronous knowledge services."""

    from rosclaw.core.runtime import Runtime, RuntimeConfig
    from rosclaw.runtime.eurdf_loader import RobotRegistry

    runtime = Runtime(
        RuntimeConfig(
            robot_id=robot_id,
            default_eurdf_robot=RobotRegistry().zoo_id(robot_id),
            enable_memory=False,
            enable_practice=False,
            enable_skill_manager=False,
            enable_knowledge=False,
            enable_how=False,
            enable_auto=False,
            enable_provider=False,
            enable_sense=False,
            enable_data_plane=False,
            enable_sandbox=False,
        )
    )
    runtime.initialize()
    from rosclaw.robot_pack.runtime_loader import load_daemon_robot_pack

    try:
        pack = load_daemon_robot_pack(runtime, robot_id=robot_id, observe_only=observe_only)
        if observe_only and (not pack or pack.get("observe_only") != observe_only):
            raise ValueError("Missing observation-only Robot Pack configuration")
        runtime.start()
    except BaseException:
        with contextlib.suppress(Exception):
            runtime.stop()
        runtime.resources.close()
        raise
    return runtime


def run_daemon(
    *,
    socket_path: str | Path | None,
    socket_mode: int,
    socket_group: str | None,
    robot_id: str,
    log_level: str,
    ledger_path: str | Path | None = None,
    ledger_key_path: str | Path | None = None,
    receipt_feed_dir: Path | None = None,
    receipt_feed_scope: str | None = None,
    observe_only: str | None = None,
) -> int:
    """Run rosclawd in the foreground for systemd or an operator terminal."""

    from rosclaw.daemon.ledger import (
        DaemonLedger,
        get_daemon_ledger_key_path,
        get_daemon_ledger_path,
    )
    from rosclaw.daemon.receipt_feed import ReceiptFeedPublisher
    from rosclaw.daemon.server import RosclawDaemon
    from rosclaw.daemon.service import DaemonControlPlane

    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )
    if (receipt_feed_dir is None) != (receipt_feed_scope is None):
        raise ValueError("receipt feed directory and scope must be supplied together")
    with contextlib.ExitStack() as stack:
        ledger = None
        publisher = None
        if observe_only is not None:
            if (
                observe_only not in OBSERVER_SOURCES
                or receipt_feed_dir is not None
                or ledger_path is not None
                or ledger_key_path is not None
            ):
                raise ValueError(
                    "Observation-only mode cannot use an action ledger or receipt feed"
                )
            normal = get_daemon_socket_path()
            if socket_path is None:
                socket_path = normal.with_name("observe.sock")
            if Path(socket_path).resolve() in (
                normal.resolve(),
                SYSTEM_DAEMON_SOCKET_PATH.resolve(),
            ):
                raise ValueError("Use a separate socket for observation-only mode")
            runtime = build_daemon_runtime(robot_id, observe_only=observe_only)
        else:
            ledger = stack.enter_context(
                DaemonLedger(
                    get_daemon_ledger_path(ledger_path),
                    key_path=get_daemon_ledger_key_path(ledger_key_path),
                )
            )
            if receipt_feed_dir is not None and receipt_feed_scope is not None:
                publisher = stack.enter_context(
                    ReceiptFeedPublisher(ledger, receipt_feed_dir, scope_id=receipt_feed_scope)
                )
            runtime = build_daemon_runtime(robot_id)
        service: DaemonControlPlane | None = None
        try:
            service = DaemonControlPlane(
                runtime=runtime, ledger=ledger, receipt_feed_scope=receipt_feed_scope
            )
            daemon = RosclawDaemon(
                service=service,
                socket_path=socket_path,
                socket_mode=socket_mode,
                socket_group=socket_group,
            )

            previous_handlers: dict[signal.Signals, Any] = {}

            def _request_shutdown(_signum: int, _frame: Any) -> None:
                daemon.mark_shutdown_signal()

            for signum in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, _request_shutdown)
            try:
                if publisher is not None:
                    publisher.start()
                daemon.serve_forever()
            finally:
                for signum, handler in previous_handlers.items():
                    signal.signal(signum, handler)
        finally:
            if service is not None:
                service.close()
            else:
                with contextlib.suppress(Exception):
                    runtime.request_emergency_stop(
                        "rosclawd startup failed after Runtime initialization",
                        source="rosclawd.startup_failure",
                        timeout_sec=1.0,
                    )
                with contextlib.suppress(Exception):
                    runtime.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    """Dedicated ``rosclawd`` foreground entry point."""

    parser = argparse.ArgumentParser(
        prog="rosclawd",
        description="ROSClaw least-privilege physical execution daemon",
    )
    _add_serve_arguments(parser)
    return _cmd_serve(parser.parse_args(argv))


def dispatch_daemon_argv(argv: list[str]) -> int | None:
    """Handle ``rosclaw daemon`` without importing the large legacy CLI."""

    if argv[:1] == ["restart"]:
        print(
            "Automatic restart was retired. Check the active daemon and its stop state. "
            "After shutdown, use rosclaw daemon serve with the original service configuration.",
            file=sys.stderr,
        )
        return 2
    if argv[:1] in (["run"], ["start"], ["stop"]):
        argv = ["daemon", "stop" if argv[0] == "stop" else "serve", *argv[1:]]
    elif len(argv) >= 2 and argv[0] == "runtime" and argv[1] in {"start", "status", "stop"}:
        argv = ["daemon", "serve" if argv[1] == "start" else argv[1], *argv[2:]]
    if not argv or argv[0] != "daemon":
        return None
    parser = _build_client_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "daemon_handler", None)
    if not callable(handler):
        parser.print_help()
        return 1
    try:
        return int(handler(args))
    except DaemonClientError as exc:
        payload = {
            "ok": False,
            "error": {
                "code": exc.code,
                "message": exc.message,
                "details": exc.details,
            },
        }
        if getattr(args, "json", False):
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(f"[ROSClaw] {exc.code}: {exc.message}", file=sys.stderr)
        return 2


def _build_client_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rosclaw")
    daemon_parser = parser.add_subparsers(dest="command").add_parser(
        "daemon",
        help="Inspect or call the local rosclawd control plane",
    )
    subparsers = daemon_parser.add_subparsers(dest="daemon_command")

    serve = subparsers.add_parser("serve", help="Run rosclawd in the foreground")
    _add_serve_arguments(serve)
    serve.set_defaults(daemon_handler=_cmd_serve)

    status = subparsers.add_parser("status", help="Show daemon and privilege-boundary status")
    _add_client_arguments(status)
    status.set_defaults(daemon_handler=_cmd_status)

    state = subparsers.add_parser("robot-state", help="Read the cached daemon observation")
    _add_client_arguments(state)
    state.add_argument(
        "--wait-for-first-sec",
        type=float,
        default=DEFAULT_FIRST_OBSERVATION_WAIT_SEC,
        help="First sensor sample wait in seconds (0–30, default %(default)s, zero for one read)",
    )
    state.set_defaults(daemon_handler=_cmd_robot_state)

    inventory = subparsers.add_parser("inventory", help="Read the daemon Body capability catalog")
    inventory.add_argument("--status", choices=CAPABILITY_STATUS_FILTERS, default="all")
    _add_client_arguments(inventory)
    inventory.set_defaults(daemon_handler=_cmd_inventory)

    acknowledge = subparsers.add_parser(
        "acknowledge-recovery",
        help="Persist daemon-UID review of interrupted REAL action evidence",
    )
    acknowledge.add_argument("--reason", required=True)
    _add_client_arguments(acknowledge)
    acknowledge.set_defaults(daemon_handler=_cmd_acknowledge_recovery)

    arm = subparsers.add_parser("arm", help="Arm this daemon generation for REAL actions")
    arm.add_argument("--reason", required=True)
    _add_client_arguments(arm)
    arm.set_defaults(daemon_handler=_cmd_arm)

    permit_issue = subparsers.add_parser(
        "permit-issue",
        help="Approve one exact REAL ActionEnvelope as the rosclawd service UID",
    )
    permit_issue.add_argument("action_file", help="Proposed ActionEnvelope JSON path, or -")
    permit_issue.add_argument("--principal-id", required=True)
    permit_issue.add_argument("--target-uid", required=True, type=int)
    permit_issue.add_argument("--expires-in", type=float, default=60.0, metavar="SECONDS")
    permit_issue.add_argument("--reason", required=True)
    _add_client_arguments(permit_issue)
    permit_issue.set_defaults(daemon_handler=_cmd_permit_issue)

    disarm = subparsers.add_parser("disarm", help="Disarm and request a safety stop")
    disarm.add_argument("--reason", required=True)
    _add_client_arguments(disarm)
    disarm.set_defaults(daemon_handler=_cmd_disarm)

    session_create = subparsers.add_parser("session-create", help="Create an Agent Session")
    session_create.add_argument("--session-id", required=True)
    session_create.add_argument("--actor-id", required=True)
    session_create.add_argument("--agent-framework", required=True)
    session_create.add_argument("--body", action="append", required=True, dest="body_scope")
    session_create.add_argument(
        "--capability",
        action="append",
        required=True,
        dest="capability_scope",
    )
    session_create.add_argument("--ttl-ms", type=int, default=10_000)
    _add_client_arguments(session_create)
    session_create.set_defaults(daemon_handler=_cmd_session_create)

    for command, help_text, handler in (
        ("session-heartbeat", "Renew an Agent Session heartbeat", _cmd_session_heartbeat),
        ("session-status", "Read an Agent Session", _cmd_session_status),
        ("session-close", "Close an Agent Session and apply orphan policy", _cmd_session_close),
    ):
        session_parser = subparsers.add_parser(command, help=help_text)
        session_parser.add_argument("session_id")
        if command == "session-close":
            session_parser.add_argument("--reason", default="client_closed")
        _add_client_arguments(session_parser)
        session_parser.set_defaults(daemon_handler=handler)

    request = subparsers.add_parser(
        "request-action",
        help="Submit a canonical ActionEnvelope JSON file through rosclawd",
    )
    request.add_argument("action_file", help="ActionEnvelope JSON path, or - for stdin")
    request.add_argument(
        "--wait",
        type=float,
        default=5.0,
        help="Seconds to wait for a receipt. Zero returns a ticket. Renewal ends on CLI exit.",
    )
    _add_client_arguments(request)
    request.set_defaults(daemon_handler=_cmd_request_action)

    action_status = subparsers.add_parser("action-status", help="Read an action or find active IDs")
    selector = action_status.add_mutually_exclusive_group(required=True)
    selector.add_argument("action_id", nargs="?")
    selector.add_argument(
        "--active-for-body", metavar="BODY_ID", help="Own queued and running work"
    )
    _add_client_arguments(action_status)
    action_status.set_defaults(daemon_handler=_cmd_action_status)

    receipt = subparsers.add_parser("receipt", help="Read a daemon ExecutionReceipt")
    receipt.add_argument("action_id")
    receipt.add_argument("--expected-fact-sha256", help="Require this exact historical fact digest")
    _add_client_arguments(receipt)
    receipt.set_defaults(daemon_handler=_cmd_receipt)

    cancel = subparsers.add_parser("cancel", help="Cancel an action before dispatch")
    cancel.add_argument("action_id")
    _add_client_arguments(cancel)
    cancel.set_defaults(daemon_handler=_cmd_cancel)

    renew = subparsers.add_parser("renew-action", help="Renew an active Action Lease")
    renew.add_argument("action_id")
    renew.add_argument("session_id")
    _add_client_arguments(renew)
    renew.set_defaults(daemon_handler=_cmd_renew_action)

    worker_status = subparsers.add_parser("worker-status", help="Show Adapter worker health")
    worker_status.add_argument("worker_id", nargs="?")
    _add_client_arguments(worker_status)
    worker_status.set_defaults(daemon_handler=_cmd_worker_status)

    for operation in ("start", "stop", "restart"):
        worker_control = subparsers.add_parser(
            f"worker-{operation}",
            help=f"{operation.title()} an Adapter worker",
        )
        worker_control.add_argument("worker_id")
        _add_client_arguments(worker_control)
        worker_control.set_defaults(
            daemon_handler=_cmd_worker_control,
            worker_operation=operation,
        )

    emergency = subparsers.add_parser(
        "emergency-stop",
        help="Request acknowledged emergency stop through rosclawd",
    )
    emergency.add_argument("--reason", default="operator emergency stop")
    emergency.add_argument("--stop-timeout", type=float, default=1.0)
    _add_client_arguments(emergency)
    emergency.set_defaults(daemon_handler=_cmd_emergency_stop)

    security = subparsers.add_parser(
        "security-check",
        help="Check whether this client process lacks direct southbound access",
    )
    _add_client_arguments(security)
    security.set_defaults(daemon_handler=_cmd_security_check)

    stop = subparsers.add_parser(
        "stop",
        help="Request shutdown (allowed only to the rosclawd service UID)",
    )
    _add_client_arguments(stop)
    stop.set_defaults(daemon_handler=_cmd_stop)
    return parser


def _add_serve_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--socket",
        default=os.environ.get("ROSCLAW_DAEMON_SOCKET"),
        help="Unix socket path (default: $ROSCLAW_HOME/run/rosclawd.sock)",
    )
    parser.add_argument(
        "--socket-mode",
        type=_parse_octal_mode,
        default=0o600,
        help="Socket mode in octal (default: 0600; use 0660 with a client group)",
    )
    parser.add_argument(
        "--socket-group",
        default=os.environ.get("ROSCLAW_DAEMON_SOCKET_GROUP"),
        help="Optional group owning the client socket",
    )
    parser.add_argument(
        "--robot-id",
        default=os.environ.get("ROSCLAW_ROBOT_ID", "rosclaw_default"),
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default=os.environ.get("ROSCLAW_LOG_LEVEL", "INFO").upper(),
    )
    parser.add_argument(
        "--ledger",
        default=os.environ.get("ROSCLAW_DAEMON_LEDGER"),
        help="Durable daemon ledger path (default: $ROSCLAW_HOME/state/daemon/ledger.sqlite3)",
    )
    parser.add_argument(
        "--ledger-key",
        default=os.environ.get("ROSCLAW_DAEMON_LEDGER_KEY"),
        help="Daemon-private ledger HMAC key path",
    )
    parser.add_argument(
        "--receipt-feed-dir",
        type=Path,
        help="Optional daemon-owned 0750 receipt export directory",
    )
    parser.add_argument("--receipt-feed-scope", help="Scope required for the receipt export")
    parser.add_argument(
        "--observe-only",
        choices=tuple(OBSERVER_SOURCES),
        help="Use a sensor-only socket with no action executors or action ledger",
    )


def _add_client_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--socket",
        default=os.environ.get("ROSCLAW_DAEMON_SOCKET"),
        help="Unix socket path",
    )
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--json", action="store_true")


def _client(args: argparse.Namespace) -> DaemonClient:
    return DaemonClient(socket_path=args.socket, timeout_sec=args.timeout)


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        return run_daemon(
            socket_path=args.socket,
            socket_mode=args.socket_mode,
            socket_group=args.socket_group,
            robot_id=args.robot_id,
            log_level=args.log_level,
            ledger_path=args.ledger,
            ledger_key_path=args.ledger_key,
            receipt_feed_dir=args.receipt_feed_dir,
            receipt_feed_scope=args.receipt_feed_scope,
            observe_only=args.observe_only,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[rosclawd] startup failed: {exc}", file=sys.stderr)
        return 1


def _cmd_status(args: argparse.Namespace) -> int:
    payload = _client(args).get_runtime_status()
    return _print_payload(args, payload)


def _cmd_robot_state(args: argparse.Namespace) -> int:
    state = _client(args).get_robot_state(wait_for_first_sec=args.wait_for_first_sec)
    return _print_payload(args, state)


def _cmd_inventory(args: argparse.Namespace) -> int:
    return _print_payload(args, _client(args).get_capability_inventory(args.status))


def _cmd_acknowledge_recovery(args: argparse.Namespace) -> int:
    payload = _client(args).acknowledge_recovery(args.reason)
    _print_payload(args, payload)
    return 0 if payload.get("recovery_required") is False else 3


def _cmd_arm(args: argparse.Namespace) -> int:
    return _print_payload(args, _client(args).arm_runtime(args.reason))


def _cmd_permit_issue(args: argparse.Namespace) -> int:
    action = _read_action_payload(args.action_file)
    return _print_payload(
        args,
        _client(args).issue_execution_permit(
            action,
            principal_id=args.principal_id,
            target_peer_uid=args.target_uid,
            expires_in_sec=args.expires_in,
            reason=args.reason,
        ),
    )


def _cmd_disarm(args: argparse.Namespace) -> int:
    payload = _client(args).disarm_runtime(args.reason)
    _print_payload(args, payload)
    return 0 if payload.get("supervision_state") == "ESTOPPED" else 3


def _cmd_session_create(args: argparse.Namespace) -> int:
    payload = _client(args).create_session(
        session_id=args.session_id,
        actor_id=args.actor_id,
        agent_framework=args.agent_framework,
        body_scope=args.body_scope,
        capability_scope=args.capability_scope,
        ttl_ms=args.ttl_ms,
    )
    return _print_payload(args, payload)


def _cmd_session_heartbeat(args: argparse.Namespace) -> int:
    return _print_payload(args, _client(args).heartbeat_session(args.session_id))


def _cmd_session_status(args: argparse.Namespace) -> int:
    return _print_payload(args, _client(args).get_session(args.session_id))


def _cmd_session_close(args: argparse.Namespace) -> int:
    return _print_payload(
        args,
        _client(args).close_session(args.session_id, reason=args.reason),
    )


def _cmd_request_action(args: argparse.Namespace) -> int:
    if not math.isfinite(args.wait) or args.wait < 0:
        raise DaemonClientError("INVALID_ARGUMENT", "--wait must be finite and nonnegative")
    action = _read_action_payload(args.action_file)
    client = _client(args)
    payload = client.request_action(action)
    action_id = payload["action_id"]
    if args.wait > 0 and payload.get("receipt") is None:
        try:
            payload = client.wait_for_action(action_id, timeout_sec=args.wait)
        except DaemonClientError as exc:
            try:
                # Re-read the same ticket, including a possible terminal transition.
                payload = client.get_action_status(action_id)
            except DaemonClientError as read_error:
                raise DaemonClientError(
                    "OUTCOME_UNKNOWN",
                    f"Action {action_id!r} was admitted. Query its status. Do not resubmit.",
                    details={
                        "action_id": action_id,
                        "wait_error": exc.code,
                        "status_error": read_error.code,
                        "client_renews_after_exit": False,
                    },
                ) from read_error
            if exc.code != "ACTION_WAIT_TIMEOUT" and payload.get("receipt") is None:
                payload = {**payload, "wait_status": "INTERRUPTED", "wait_error": exc.code}
    payload.pop("action_created_by_request", None)
    if payload.get("receipt") is None:
        payload.setdefault("wait_status", "TIMEOUT" if args.wait else "NOT_REQUESTED")
        payload["client_renews_after_exit"] = False
    result = _print_payload(args, payload)
    receipt = payload.get("receipt")
    if isinstance(receipt, dict) and receipt.get("final_state") not in {
        "COMPLETED",
        "DEGRADED",
    }:
        return 3
    return result


def _read_action_payload(action_file: str) -> dict[str, Any]:
    from rosclaw.daemon.protocol import MAX_FRAME_BYTES
    from rosclaw.utils.files import parse_json_object, read_regular_file

    try:
        if action_file == "-":
            raw = sys.stdin.read(MAX_FRAME_BYTES + 1).encode("utf-8")
            if len(raw) > MAX_FRAME_BYTES:
                raise ValueError("Action exceeds daemon frame limit")
        else:
            raw = read_regular_file(Path(action_file).absolute(), max_bytes=MAX_FRAME_BYTES)
        return parse_json_object(raw.decode("utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise DaemonClientError("INVALID_ACTION_JSON", str(exc)) from exc


def _cmd_action_status(args: argparse.Namespace) -> int:
    client = _client(args)
    if args.active_for_body is not None:
        return _print_payload(args, client.list_active_actions(args.active_for_body))
    return _print_payload(args, client.get_action_status(args.action_id))


def _cmd_receipt(args: argparse.Namespace) -> int:
    result = _client(args).get_execution_receipt(
        args.action_id, expected_fact_sha256=args.expected_fact_sha256
    )
    return _print_payload(args, result)


def _cmd_cancel(args: argparse.Namespace) -> int:
    payload = _client(args).cancel_action(args.action_id)
    _print_payload(args, payload)
    return 0 if payload.get("cancelled") is True else 3


def _cmd_renew_action(args: argparse.Namespace) -> int:
    return _print_payload(
        args,
        _client(args).renew_action_lease(args.action_id, args.session_id),
    )


def _cmd_worker_status(args: argparse.Namespace) -> int:
    return _print_payload(args, _client(args).get_worker_status(args.worker_id))


def _cmd_worker_control(args: argparse.Namespace) -> int:
    return _print_payload(
        args,
        _client(args).control_worker(args.worker_operation, args.worker_id),
    )


def _cmd_emergency_stop(args: argparse.Namespace) -> int:
    from rosclaw.daemon.client import DEFAULT_DAEMON_TIMEOUT_SEC, request_stop, stop_failure

    if not 0 < args.timeout <= 10:
        args.timeout = DEFAULT_DAEMON_TIMEOUT_SEC
    try:
        client = _client(args)
    except DaemonClientError as exc:
        payload = stop_failure(exc)
    else:
        payload = request_stop(
            client, args.reason, source="rosclaw.daemon.cli", timeout_sec=args.stop_timeout
        )
    _print_payload(args, payload)
    return 0 if payload["ok"] else 3


def _boundary_blockers(check: dict[str, Any]) -> list[str]:
    """Report every failed condition using the same fields that determine readiness."""
    required = (
        "process_separated",
        "privilege_separated",
        "daemon_observed_client",
        "daemon_peer_matches_status",
        "daemon_uid_pinned",
        "daemon_uid_pin_matches",
        "socket_owner_matches_daemon",
        "socket_group_member",
        "socket_client_read_write",
        "runtime_directory_owner_trusted",
        "ledger_enabled",
        "ledger_integrity_verified",
        "ledger_write_available",
        "ledger_state_private",
    )
    forbidden = (
        "socket_world_accessible",
        "runtime_directory_group_world_writable",
        "runtime_directory_client_writable",
        "client_in_dialout",
        "accessible_serial_devices",
    )
    return [key for key in required if check[key] is not True] + [
        key for key in forbidden if check[key]
    ]


def _cmd_security_check(args: argparse.Namespace) -> int:
    client = _client(args)
    status = client.get_runtime_status()
    socket_path = get_daemon_socket_path(args.socket)
    socket_metadata = socket_path.stat()
    runtime_directory = socket_path.parent
    runtime_metadata = runtime_directory.stat()
    serial_devices = {
        path
        for pattern in ("/dev/ttyUSB*", "/dev/ttyACM*", "/dev/serial/by-id/*")
        for path in Path("/").glob(pattern.lstrip("/"))
    }
    readable_devices = sorted(
        str(path) for path in serial_devices if _effective_access(path, os.R_OK)
    )
    writable_devices = sorted(
        str(path) for path in serial_devices if _effective_access(path, os.W_OK)
    )
    accessible_devices = sorted(set(readable_devices) | set(writable_devices))
    group_ids = sorted({os.getegid(), *os.getgroups()})
    group_names = _group_names(group_ids)
    daemon_uid = status.get("daemon_uid")
    daemon_peer = status.get("daemon_peer")
    client_peer = status.get("client_peer")
    expected_daemon_uid = client.expected_daemon_uid
    ledger = status.get("ledger")
    ledger_paths = []
    if isinstance(ledger, dict):
        ledger_paths = [
            str(value)
            for key in ("path", "anchor_path", "key_path")
            if isinstance((value := ledger.get(key)), str) and value
        ]
    accessible_ledger_paths = [path for path in ledger_paths if _any_effective_access(Path(path))]
    socket_mode = stat.S_IMODE(socket_metadata.st_mode)
    runtime_mode = stat.S_IMODE(runtime_metadata.st_mode)
    daemon_peer_uid = daemon_peer.get("uid") if isinstance(daemon_peer, dict) else None
    daemon_peer_pid = daemon_peer.get("pid") if isinstance(daemon_peer, dict) else None
    identified = (
        type(daemon_uid) is int
        and daemon_uid == daemon_peer_uid
        and type(status.get("daemon_pid")) is int
        and status["daemon_pid"] == daemon_peer_pid
        and status["daemon_pid"] > 0
    )
    observed_client = isinstance(client_peer, dict) and (
        client_peer.get("pid") == os.getpid()
        and client_peer.get("uid") == os.geteuid()
        and client_peer.get("gid") == os.getegid()
    )
    check = {
        "schema_version": "rosclaw.daemon.security_check.v2",
        "client_pid": os.getpid(),
        "client_uid": os.geteuid(),
        "client_groups": group_names,
        "daemon_pid": status.get("daemon_pid"),
        "daemon_uid": daemon_uid,
        "daemon_peer_uid": daemon_peer_uid,
        "daemon_peer_pid": daemon_peer_pid,
        "expected_daemon_uid": expected_daemon_uid,
        "process_separated": identified and daemon_peer_pid != os.getpid(),
        "privilege_separated": identified and daemon_peer_uid != os.geteuid(),
        "daemon_observed_client": observed_client,
        "daemon_peer_matches_status": identified,
        "daemon_uid_pinned": expected_daemon_uid is not None,
        "daemon_uid_pin_matches": expected_daemon_uid == daemon_uid,
        "socket_path": str(socket_path),
        "socket_mode": f"{socket_mode:04o}",
        "socket_uid": socket_metadata.st_uid,
        "socket_gid": socket_metadata.st_gid,
        "socket_owner_matches_daemon": socket_metadata.st_uid == daemon_uid,
        "socket_group_member": socket_metadata.st_gid in group_ids,
        "socket_client_read_write": _effective_access(socket_path, os.R_OK | os.W_OK),
        "socket_world_accessible": bool(socket_mode & 0o007),
        "runtime_directory": str(runtime_directory),
        "runtime_directory_mode": f"{runtime_mode:04o}",
        "runtime_directory_uid": runtime_metadata.st_uid,
        "runtime_directory_gid": runtime_metadata.st_gid,
        "runtime_directory_owner_trusted": runtime_metadata.st_uid in {0, daemon_uid},
        "runtime_directory_group_world_writable": bool(runtime_mode & 0o022),
        "runtime_directory_client_writable": _effective_access(runtime_directory, os.W_OK),
        "ledger_enabled": isinstance(ledger, dict),
        "ledger_integrity_verified": isinstance(ledger, dict)
        and ledger.get("integrity_verified") is True,
        "ledger_write_available": isinstance(ledger, dict) and ledger.get("write_failed") is False,
        "ledger_state_paths": ledger_paths,
        "ledger_state_client_accessible": accessible_ledger_paths,
        "ledger_state_private": len(ledger_paths) == 3 and not accessible_ledger_paths,
        "client_in_dialout": "dialout" in group_names,
        "readable_serial_devices": readable_devices,
        "writable_serial_devices": writable_devices,
        "accessible_serial_devices": accessible_devices,
    }
    check["boundary_blockers"] = _boundary_blockers(check)
    check["boundary_ready"] = not check["boundary_blockers"]
    _print_payload(args, check)
    return 0 if check["boundary_ready"] else 3


def _cmd_stop(args: argparse.Namespace) -> int:
    return _print_payload(args, _client(args).shutdown())


def _print_payload(args: argparse.Namespace, payload: dict[str, Any]) -> int:
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _parse_octal_mode(value: str) -> int:
    try:
        mode = int(value, 8)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("socket mode must be octal, e.g. 0600 or 0660") from exc
    if mode < 0 or mode > 0o777 or mode & 0o007 or mode & 0o600 != 0o600:
        raise argparse.ArgumentTypeError(
            "socket mode must grant owner read/write and must not be world-accessible"
        )
    return mode


def _group_names(group_ids: list[int]) -> list[str]:
    import grp

    names: list[str] = []
    for group_id in group_ids:
        try:
            names.append(grp.getgrgid(group_id).gr_name)
        except KeyError:
            names.append(str(group_id))
    return sorted(set(names))


def _effective_access(path: Path, mode: int) -> bool:
    try:
        return os.access(path, mode, effective_ids=True)
    except (NotImplementedError, TypeError):
        return os.access(path, mode)


def _any_effective_access(path: Path) -> bool:
    return _effective_access(path, os.R_OK) or _effective_access(path, os.W_OK)


__all__ = [
    "build_daemon_runtime",
    "dispatch_daemon_argv",
    "main",
    "run_daemon",
]


if __name__ == "__main__":
    raise SystemExit(main())
