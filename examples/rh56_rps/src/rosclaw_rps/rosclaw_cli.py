"""ROSClaw-native CLI for the RH56 RPS demo."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import yaml

from rosclaw_rps.rosclaw_integration import RosclawRpsSession


def _load_rosclaw_config(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="RH56 RPS Demo — ROSClaw runtime version")
    parser.add_argument(
        "--mode",
        choices=["mock"],
        default="mock",
        help="Software only. Real hardware requires the guarded daemon path.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent / "configs" / "dual",
        help="Directory containing gesture YAML and rps_rosclaw.yaml",
    )
    parser.add_argument(
        "--rosclaw-config",
        type=Path,
        default=None,
        help="Path to rps_rosclaw.yaml (default: CONFIG_DIR/rps_rosclaw.yaml)",
    )
    parser.add_argument("--rounds", type=int, default=None, help="Override number of rounds")
    parser.add_argument("--auto", action="store_true", help="Auto-advance rounds")
    parser.add_argument(
        "--ephemeral",
        action="store_true",
        help="Use in-memory skill statistics. Practice still records locally.",
    )
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV UI")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")
    args = parser.parse_args(argv)
    if args.rounds is not None and args.rounds <= 0:
        parser.error("--rounds must be positive")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    rosclaw_config_path = args.rosclaw_config or args.config_dir / "rps_rosclaw.yaml"
    rosclaw_config = _load_rosclaw_config(rosclaw_config_path)
    if args.ephemeral:
        rosclaw_config.update(memory={"backend": "memory"}, seekdb={"enabled": False})
        rosclaw_config.setdefault("practice", {})["seekdb"] = {"enabled": False}

    session = RosclawRpsSession(config_dir=args.config_dir, rosclaw_config=rosclaw_config)
    try:
        session.initialize()
        session.start()
        parameters = {
            "mode": args.mode,
            "rounds": args.rounds,
            "auto": args.auto,
            "headless": args.headless,
        }
        result = session.run_skill(parameters)
        practice_id = session.active_practice_id
    finally:
        session.stop()

    # The top-level result comes from SkillExecutor; the actual skill output is
    # nested under handler_result when a runtime handler is invoked.
    skill_result = result.get("handler_result", result)
    recording = session.recorder.summary if session.recorder else None
    digest = recording.recovery_sha256 if recording else None
    needs_evidence = rosclaw_config.get("practice", {}).get("recorder", {}).get("mcap_enabled")
    verified = bool(recording and recording.practice_id == practice_id and digest)
    completed = (
        result.get("status") == "success"
        and skill_result.get("status") == "success"
        and skill_result.get("mode") == "mock"
        and (verified or not needs_evidence)
    )
    print("\n=== ROSClaw RPS run result ===")
    print(f"skill status: {skill_result.get('status', result.get('status'))}")
    print(f"mode:   {skill_result.get('mode')}")
    if practice_id:
        print(f"practice_id: {practice_id}")
        data_root = session.recorder.layout.data_root
        session_dir = data_root / "sessions" / practice_id
        print(f"session_dir: {session_dir}")
        print(f"catalog:     {data_root / 'indexes' / 'practice_catalog.sqlite'}")
    if needs_evidence:
        if verified:
            print(f"recovery_sha256: {digest}")
        else:
            print("Recording incomplete. Check MCAP and the session index.", file=sys.stderr)
    print(f"summary: {skill_result.get('summary')}")
    if skill_result.get("status") != "success":
        # Executor-level failures (skill not found, blocked, precondition)
        # carry message/error/reason — never fail silently.
        for key in ("error", "message", "reason"):
            if skill_result.get(key) or result.get(key):
                print(f"{key}: {skill_result.get(key) or result.get(key)}")

    return 0 if completed else 1


if __name__ == "__main__":
    sys.exit(main())
