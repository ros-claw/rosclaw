"""Read-only CLI for a previously authorized capture."""

from __future__ import annotations

import argparse
import json
import sys

from rosclaw.skill.builtins.realsense_capture_rgbd.runner import run


def configure(parser: argparse.ArgumentParser) -> None:
    parser.description = (
        "Recheck an existing camera.capture_rgbd action through rosclawd. "
        "Use request_guarded_action with required_evidence=PHYSICALLY_OBSERVED to capture."
    )
    parser.add_argument("--action-id", required=True, help="Original daemon action ID")
    parser.add_argument("--body", required=True, help="Exact configured camera instance ID")
    parser.add_argument("--workspace", help="Use this workspace's run/rosclawd.sock")
    parser.add_argument("--json", action="store_true", help="Output machine-readable evidence")


def command(args: argparse.Namespace) -> int:
    result = run({"workspace": args.workspace, "body_id": args.body, "action_id": args.action_id})
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif result["status"] != "success":
        print(result["reason"], result.get("message", ""), file=sys.stderr)
    else:
        print(f"Verified RGB-D evidence for {args.body} action {args.action_id}")
        for key, uri in result["artifacts"].items():
            print(key, uri, result["artifact_hashes"][key])
    return 0 if result["status"] == "success" else 1


def dispatch(argv: list[str]) -> int | None:
    if argv[:2] != ["test", "realsense"]:
        return None
    parser = argparse.ArgumentParser(prog="rosclaw test realsense")
    configure(parser)
    return command(parser.parse_args(argv[2:]))
