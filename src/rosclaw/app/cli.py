"""Thin CLI for installing, authoring, validating, and running Apps."""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from rosclaw.app.runner import AppRunner
from rosclaw.app.schema import APP_API_VERSION, APP_KIND, AppManifest, read_manifest
from rosclaw.app.store import AppStore, AppStoreError, manifest_digest
from rosclaw.daemon.client import DaemonClient, DaemonClientError
from rosclaw.kernel import ExecutionMode
from rosclaw.utils.files import open_directory, parse_json_object, publish_bytes


def dispatch_app_argv(argv: list[str]) -> int | None:
    if not argv or argv[0] != "app":
        return None
    parser = _build_parser()
    args = parser.parse_args(argv)
    return dispatch_app_command(args)


def dispatch_app_command(args: argparse.Namespace) -> int:
    handler = getattr(args, "app_handler", None)
    if not callable(handler):
        return 1
    try:
        return int(handler(args))
    except (AppStoreError, DaemonClientError, OSError, ValueError) as exc:
        error_code = str(getattr(exc, "code", "APP_COMMAND_FAILED"))
        if isinstance(exc, ValidationError):
            first = exc.errors(include_input=False, include_context=False, include_url=False)[0]
            field = ".".join(map(str, first["loc"])) or "manifest"
            message = f"Invalid App field {field} ({first['type']})"
        else:
            message = str(exc)
        payload = {
            "ok": False,
            "error": {
                "code": error_code,
                "message": message,
            },
        }
        if getattr(args, "json", False):
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(f"[ROSClaw] {error_code}: {message}", file=sys.stderr)
        return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rosclaw")
    app = parser.add_subparsers(dest="command").add_parser("app", help="Capability App commands")
    commands = app.add_subparsers(dest="app_command")
    add_app_subparsers(commands)
    return parser


def add_app_subparsers(commands: Any) -> None:
    """Add capability-only App commands to an argparse subparser."""

    install = commands.add_parser("install", help="Install a local or bundled App")
    install.add_argument("source")
    install.add_argument("--home", default=None)
    install.add_argument("--force", action="store_true")
    install.add_argument("--json", action="store_true")
    install.set_defaults(app_handler=_cmd_install)

    listing = commands.add_parser("list", help="List installed Apps")
    listing.add_argument("--home", default=None)
    listing.add_argument("--json", action="store_true")
    listing.set_defaults(app_handler=_cmd_list)

    init = commands.add_parser("init", help="Create a minimal App manifest")
    init.add_argument("name")
    init.add_argument("--path", default=".")
    init.add_argument("--force", action="store_true")
    init.add_argument("--json", action="store_true")
    init.set_defaults(app_handler=_cmd_init)

    add = commands.add_parser("add", help="Add a Capability step to an App manifest")
    add.add_argument("capability")
    add.add_argument("--app", default="app.yaml")
    add.add_argument("--save-as", default=None)
    add.add_argument("--input", default="{}", help="Step input JSON")
    add.add_argument("--json", action="store_true")
    add.set_defaults(app_handler=_cmd_add)

    validate = commands.add_parser("validate", help="Validate an App manifest")
    validate.add_argument("target", nargs="?", default="app.yaml")
    validate.add_argument("--home", default=None)
    validate.add_argument("--json", action="store_true")
    validate.set_defaults(app_handler=_cmd_validate)

    run = commands.add_parser("run", help="Run an installed App through rosclawd")
    run.add_argument("name")
    run.add_argument("--home", default=None)
    run.add_argument("--body", required=True)
    run.add_argument("--snapshot", default="")
    run.add_argument(
        "--mode",
        choices=[mode.value for mode in ExecutionMode],
        default=ExecutionMode.SHADOW.value,
    )
    run.add_argument("--principal", help=argparse.SUPPRESS)
    run.add_argument("--permit", action="append", help=argparse.SUPPRESS)
    run.add_argument("--input", default="{}", help="App input JSON")
    run.add_argument("--socket", default=None)
    run.add_argument("--timeout", type=float, default=5.0)
    run.add_argument("--json", action="store_true")
    run.set_defaults(app_handler=_cmd_run)


def _cmd_install(args: argparse.Namespace) -> int:
    record = AppStore(args.home).install(args.source, force=args.force)
    payload = {"ok": True, "kind": "App", **record.__dict__}
    return _print(args, payload)


def _cmd_list(args: argparse.Namespace) -> int:
    records = AppStore(args.home).list_installed()
    payload = {"ok": True, "apps": [record.__dict__ for record in records]}
    if args.json:
        return _print(args, payload)
    if not records:
        print("No Apps installed.")
    for record in records:
        print(f"{record.name} {record.version} {record.manifest_digest}")
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    payload = {
        "apiVersion": APP_API_VERSION,
        "kind": APP_KIND,
        "metadata": {"name": args.name, "version": "0.1.0"},
        "requires": {"capabilities": ["app.placeholder"]},
        "workflow": [{"call": "app.placeholder", "input": {}}],
        "verification": {"require": []},
    }
    metadata = AppManifest.model_validate(payload).metadata
    directory = Path(args.path).expanduser().absolute() / metadata.name
    manifest_path = directory / "app.yaml"
    with open_directory(directory, create=True) as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if manifest_path.is_symlink():
            raise ValueError("App manifest cannot be a symbolic link")
        publish_bytes(
            fd, "app.yaml", yaml.safe_dump(payload, sort_keys=False).encode(), replace=args.force
        )
    return _print(args, {"ok": True, "path": str(manifest_path)})


def _cmd_add(args: argparse.Namespace) -> int:
    path = Path(args.app).expanduser().absolute()
    if path.is_dir():
        path = path / "app.yaml"
    step_input = parse_json_object(args.input)
    with open_directory(path.parent) as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        raw = AppManifest.from_path(path).to_dict()
        capabilities = raw["requires"]["capabilities"]
        workflow = raw["workflow"]
        if capabilities == ["app.placeholder"] and workflow == [
            {"call": "app.placeholder", "input": {}, "timeout_sec": 30.0}
        ]:
            capabilities.clear()
            workflow.clear()
        if args.capability not in capabilities:
            capabilities.append(args.capability)
        workflow.append({"call": args.capability, "input": step_input, "save_as": args.save_as})
        manifest = AppManifest.model_validate(raw)
        content = yaml.safe_dump(manifest.to_dict(), sort_keys=False).encode()
        AppManifest.from_bytes(content)
        publish_bytes(fd, path.name, content)
    return _print(args, {"ok": True, "path": str(path), "capability": args.capability})


def _cmd_validate(args: argparse.Namespace) -> int:
    candidate = Path(args.target).expanduser()
    if re.fullmatch(r"[a-z][a-z0-9-]{1,63}(?:@[^/]+)?", args.target):
        record, manifest = AppStore(args.home).resolve(args.target)
        source = args.target
        digest = record.manifest_digest
    else:
        content = read_manifest(candidate)
        manifest = AppManifest.from_bytes(content)
        source = str(candidate.absolute())
        digest = manifest_digest(content)
    payload = {
        "ok": True,
        "valid": True,
        "kind": manifest.kind,
        "name": manifest.metadata.name,
        "version": manifest.metadata.version,
        "source": source,
        "manifest_digest": digest,
        "capabilities": manifest.requires.capabilities,
        "steps": len(manifest.workflow),
        "modes": manifest.requires.modes or [mode.value for mode in ExecutionMode],
    }
    return _print(args, payload)


def _pending(action_id: str, request_id: str) -> None:
    print(
        json.dumps(
            {"decision": "APPROVAL_PENDING", "action_id": action_id, "request_id": request_id}
        ),
        file=sys.stderr,
        flush=True,
    )


def _cmd_run(args: argparse.Namespace) -> int:
    if args.principal is not None or args.permit is not None:
        raise DaemonClientError(
            "APP_OPERATOR_CLAIMS_FORBIDDEN",
            "Remove --principal and --permit. Only the operator can approve an exact step.",
        )
    _record, manifest = AppStore(args.home).resolve(args.name)
    inputs = parse_json_object(args.input)
    client = DaemonClient(socket_path=args.socket, timeout_sec=args.timeout)
    result = AppRunner(client).run(
        manifest,
        body_id=args.body,
        body_snapshot_hash=args.snapshot,
        execution_mode=ExecutionMode(args.mode),
        on_pending=_pending,
        inputs=inputs,
    )
    _print(args, result.to_dict())
    return 0 if result.status == "success" else 3


def _print(args: argparse.Namespace, payload: dict[str, Any]) -> int:
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        if payload.get("ok") is True:
            print("App command completed.")
        else:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


__all__ = ["add_app_subparsers", "dispatch_app_argv", "dispatch_app_command"]
