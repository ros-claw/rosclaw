"""Read-only skill discovery, Body checks and receipt verification."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from rosclaw.firstboot.workspace import resolve_home
from rosclaw.interaction.results import public_action_result, safe_arguments
from rosclaw.utils.files import parse_json_object


def add_operations(subparsers: Any) -> None:
    listing = subparsers.add_parser("list", help="List packaged skills and handler availability")
    check = subparsers.add_parser("check", help="Check a manifest against the current body")
    selection = check.add_mutually_exclusive_group(required=True)
    selection.add_argument("skill_id", nargs="?")
    selection.add_argument("--all", action="store_true")
    invoke = subparsers.add_parser(
        "invoke", aliases=["run"], help="Read existing evidence with a packaged skill"
    )
    invoke.add_argument("skill_id")
    invoke.add_argument(
        "input", nargs="?", default="{}", help="JSON object with original action_id and body_id"
    )
    invoke.add_argument("--body", dest="body_id", help="Exact original body ID")
    invoke.add_argument(
        "--output",
        dest="output_dir",
        help="Legacy option. Read-only skills reject output overrides.",
    )
    invoke.add_argument("--trace-id", help="Root trace ID for this check")
    for parser, handler in ((listing, cmd_list), (check, cmd_check), (invoke, cmd_skill_invoke)):
        parser.add_argument("--workspace", help="Workspace to inspect")
        parser.add_argument("--json", action="store_true")
        parser.set_defaults(func=handler)


def dispatch(argv: list[str]) -> int | None:
    if len(argv) < 2 or argv[1] not in ("list", "check", "invoke", "run"):
        return None
    parser = argparse.ArgumentParser(prog="rosclaw skill")
    add_operations(parser.add_subparsers(required=True))
    args = parser.parse_args(argv[1:])
    return args.func(args)


def _print(result: dict[str, Any], code: int = 0) -> int:
    print(
        json.dumps(
            {**public_action_result(result), "usable_for_real_execution": False},
            indent=2,
            allow_nan=False,
        )
    )
    return code


def cmd_list(args: argparse.Namespace) -> int:
    from .builtins import list_builtin_skills

    skills = [
        {
            "skill_id": item["name"],
            "version": item["version"],
            "handler_available": item["handler_available"],
            "description": item["description"],
        }
        for item in list_builtin_skills()
    ]
    if args.json:
        return _print({"skills": skills})
    print("ROSClaw Skill Registry")
    for item in skills:
        status = "read-only" if item["handler_available"] else "unavailable"
        print(f"{item['skill_id']}@{item['version']}  {status}  {item['description']}")
    return 0


def _input(args: argparse.Namespace) -> tuple[dict[str, Any], str | None]:
    data = parse_json_object(args.input)
    if not safe_arguments(data):
        raise ValueError
    for field in ("body_id", "workspace", "trace_id", "output_dir"):
        override = getattr(args, field)
        if override is not None and data.setdefault(field, override) != override:
            raise ValueError
        if field in data and (
            not isinstance(data[field], str)
            or not data[field].strip()
            or data[field] != data[field].strip()
        ):
            raise ValueError
    trace = data.pop("trace_id", None)
    if trace is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.:_-]{0,127}", trace):
        raise ValueError
    if data.get("body_id") == "current":
        raise ValueError
    return data, trace


def cmd_skill_invoke(args: argparse.Namespace) -> int:
    from rosclaw.core.event_bus import EventBus
    from rosclaw.runtime.plugin import RuntimeSkillPlugin
    from rosclaw.skill_manager.executor import SkillExecutor

    from .builtins import load_builtins

    try:
        data, trace = _input(args)
    except (ValueError, OverflowError, RecursionError):
        return _print(
            {
                "status": "error",
                "reason": "INVALID_ARGUMENT",
                "message": "Use one JSON object, exact IDs and matching options.",
            },
            1,
        )
    try:
        registry, items = load_builtins()
        entry = registry.get(args.skill_id)
        if entry is None:
            return _print(
                {
                    "status": "error",
                    "reason": "SKILL_NOT_FOUND",
                    "available": [e.name for e in items if e.handler],
                },
                1,
            )
        if entry.handler is None:
            return _print({"status": "blocked", "reason": "SKILL_HANDLER_UNAVAILABLE"}, 1)
        executor = SkillExecutor(
            event_bus=EventBus(), registry=registry, runtime_plugin=RuntimeSkillPlugin()
        )
        result = executor.execute(args.skill_id, parameters=data, trace_id=trace)
        return _print(result, 0 if result["status"] == "success" else 1)
    except Exception:
        return _print({"status": "error", "reason": "SKILL_INVOCATION_FAILED"}, 1)


def cmd_check(args: argparse.Namespace) -> int:
    from rosclaw.body.resolver import BodyResolver

    from .builtins import load_builtins

    try:
        resolver = BodyResolver(resolve_home(args.workspace))
        if args.all:
            if not resolver.is_linked():
                return _print({"error": "No body linked"}, 1)
            report = resolver.check_all_skills()
            if args.json:
                return _print(report.to_dict())
            print(
                f"Skill compatibility for {report.body_instance_id} ({report.effective_body_hash})"
            )
            for key, result in sorted(report.skills.items()):
                print(f"  {key} ... {result.status}")
            return 0

        registry, items = load_builtins()
        entry = registry.get(args.skill_id)
        name, sep, version = args.skill_id.partition("@")
        manifest = resolver.load_skill_manifest(name) if not entry else None
        if not entry and (
            not manifest or manifest.skill_id != name or (sep and version != manifest.skill_version)
        ):
            available = sorted(s.name for s in items)
            if args.json:
                return _print(
                    {
                        "skill_id": args.skill_id,
                        "found": False,
                        "status": "not_found",
                        "available": available,
                    },
                    1,
                )
            print(
                f"Skill '{args.skill_id}' not found. Packaged skills include {', '.join(available)}."
            )
            return 1
        version = entry.version if entry else manifest.skill_version
        handler = bool(entry and entry.handler)
        compatibility = None
        if resolver.is_linked():
            path = Path(entry.metadata["manifest_path"]) if entry else None
            compatibility = resolver.check_skill_compatibility(name, version, path).to_dict()
        state = compatibility["status"] if compatibility else "unknown"
        if entry and not handler:
            state = "unavailable"
        if args.json:
            return _print(
                {
                    "skill_id": name,
                    "found": True,
                    "skill_type": entry.skill_type if entry else "manifest",
                    "version": version,
                    "handler_available": handler,
                    "status": state,
                    "compatibility": compatibility,
                }
            )
        print(f"Checking skill: {name}@{version}")
        print("Packaged handler available (read-only)" if handler else "No packaged handler")
        print(
            "Body compatibility:",
            compatibility["status"] if compatibility else "unknown (no body linked)",
        )
        if compatibility and compatibility.get("reason"):
            print(compatibility["reason"])
        return 0
    except Exception:
        return _print({"status": "error", "reason": "SKILL_CHECK_FAILED"}, 1)
