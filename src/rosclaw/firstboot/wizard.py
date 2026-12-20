"""ROSClaw First Boot interactive and non-interactive wizard."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rosclaw import __version__
from rosclaw.feedback.consent import ConsentManager
from rosclaw.feedback.installation import InstallationManager
from rosclaw.feedback.telemetry_client import TelemetryClient
from rosclaw.utils.files import atomic_write_bytes

from .config import FirstbootConfig, generate_rosclaw_yaml, read_setup_config, validate_config
from .doctor import FirstbootDoctor
from .mcp import generate_mcp_config, read_mcp_config
from .telemetry import check_feedback_settings, generate_feedback_yaml, generate_telemetry_yaml
from .workspace import (
    SetupError,
    check_workspace_paths,
    init_workspace,
    is_workspace_initialized,
    load_install_state,
    save_install_state,
    setup_home,
    setup_lock,
    workspace_state,
)

WELCOME_MESSAGE = """Welcome to ROSClaw First Boot

ROSClaw grounds AI agents into the physical world through:
  • local runtime
  • e-URDF embodiment profiles
  • sandbox / firewall validation
  • practice capture
  • memory
  • MCP agent interface
  • self-evolving skills

No robot will be moved during first boot.
"""

SAFETY_NOTICE = """
╔══════════════════════════════════════════════════════════════╗
║  Real Robot Safety Notice                                    ║
║                                                              ║
║  • ROSClaw will not connect to or command any real robot     ║
║    during first boot.                                        ║
║  • All real-robot capabilities require explicit opt-in.      ║
║  • Keep emergency stop systems engaged when testing.         ║
╚══════════════════════════════════════════════════════════════╝
"""


# ------------------------------------------------------------------
# Interactive prompts
# ------------------------------------------------------------------


def _is_tty() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def ask_choice(prompt: str, choices: list[str], default: str) -> str:
    """Ask user to select one of several choices."""
    if not _is_tty():
        return default

    print(prompt)
    for idx, item in enumerate(choices, 1):
        marker = " [default]" if item == default else ""
        print(f"  {idx}. {item}{marker}")

    try:
        value = input(f"Select [{default}]: ").strip()
    except (EOFError, KeyboardInterrupt):
        return default

    if not value:
        return default

    if value.isdigit():
        idx = int(value) - 1
        if 0 <= idx < len(choices):
            return choices[idx]

    if value in choices:
        return value

    print(f"Invalid choice. Using default: {default}")
    return default


def ask_yes_no(prompt: str, default: bool) -> bool:
    """Ask a yes/no question."""
    if not _is_tty():
        return default

    suffix = " [Y/n]" if default else " [y/N]"
    try:
        value = input(f"{prompt}{suffix}: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return default

    if not value:
        return default
    return value in ("y", "yes")


def ask_text(prompt: str, default: str) -> str:
    """Ask for free text input."""
    if not _is_tty():
        return default

    try:
        value = input(f"{prompt} [{default}]: ").strip()
    except (EOFError, KeyboardInterrupt):
        return default

    return value if value else default


# ------------------------------------------------------------------
# Interactive flow
# ------------------------------------------------------------------


def _interactive_workspace(home: Path) -> Path:
    print("Where should ROSClaw store local data?")
    print(f"  [default: {home}]")
    print("  1. ~/.rosclaw")
    print("  2. ./.rosclaw")
    print("  3. custom path")
    choice = ask_choice("Select:", ["~/.rosclaw", "./.rosclaw", "custom"], "~/.rosclaw")
    if choice == "./.rosclaw":
        return setup_home(".rosclaw")
    if choice == "custom":
        custom = ask_text("Enter path", str(home))
        return setup_home(custom)
    return home


def _interactive_profile(default: str = "offline") -> str:
    return ask_choice(
        "Choose your default operating mode:",
        ["offline", "cloud", "hybrid"],
        default,
    )


def _module_defaults(current: dict) -> dict[str, bool]:
    return {
        "sandbox": current.get("sandbox", {}).get("enabled", True),
        "ros2": current.get("runtime", {}).get("ros2_enabled", False),
        "mcp": current.get("mcp", {}).get("enabled", True),
        "practice": current.get("practice", {}).get("enabled", False),
        "memory": current.get("memory", {}).get("enabled", False),
        "auto": current.get("evolution", {}).get(
            "enabled", current.get("auto", {}).get("enabled", False)
        ),
        "real_robot": False,
    }


def _interactive_use_cases(current: dict) -> dict[str, bool]:
    print("\nWhat do you want to use ROSClaw for first?")
    defaults = _module_defaults(current)
    if not _is_tty():
        return defaults

    choices = [
        ("sandbox", "Simulation sandbox"),
        ("ros2", "ROS 2 robot connection"),
        ("mcp", "MCP Agent / Claude Code integration"),
        ("practice", "Practice capture"),
        ("memory", "Memory experiments"),
        ("auto", "Auto evolution / Darwin benchmark"),
        ("real_robot", "Real robot safety precheck"),
    ]

    selected: dict[str, bool] = {}
    for key, label in choices:
        selected[key] = ask_yes_no(label, defaults[key])
    return selected


def _interactive_robot() -> str:
    robots = ["sim_ur5e", "turtlebot", "unitree_go2", "unitree_g1", "custom / later"]
    return ask_choice("Choose a default robot profile:", robots, "sim_ur5e")


def _interactive_safety() -> str:
    return ask_choice(
        "Choose safety level:",
        ["strict", "moderate", "relaxed"],
        "strict",
    )


def _interactive_telemetry() -> bool:
    print(
        "\nHelp improve ROSClaw?\n\n"
        "ROSClaw can send lightweight anonymous product telemetry:\n"
        "  • install success\n"
        "  • firstboot completion\n"
        "  • version\n"
        "  • OS / Python / ROS environment\n"
        "  • command success/failure summary\n"
        "  • module usage\n"
        "  • daily active heartbeat\n\n"
        "Never sent by default:\n"
        "  • prompts\n"
        "  • logs\n"
        "  • camera/video/audio\n"
        "  • local file paths\n"
        "  • API keys\n"
        "  • robot serial numbers\n"
        "  • MCAP/raw traces\n\n"
        "You can disable this anytime:\n"
        "  rosclaw feedback telemetry off"
    )
    return ask_yes_no("Enable lightweight product telemetry", False)


def _consent_choice(
    args: argparse.Namespace, name: str, ask: Callable[[], bool] | None = None
) -> bool:
    if getattr(args, f"no_{name}", False):
        return False
    if getattr(args, name, False) is True:
        return True
    return ask() if ask else False


def _interactive_diagnostics() -> bool:
    print(
        "\nAllow ROSClaw to upload redacted diagnostic summaries when errors occur?\n"
        "This may include:\n"
        "  • crash type\n"
        "  • failure type\n"
        "  • sandbox block reason\n"
        "  • provider latency bucket\n\n"
        "This does NOT include full stacktraces, prompts, logs, or paths."
    )
    return ask_yes_no("Enable redacted diagnostics", False)


def _interactive_rich_feedback() -> bool:
    print(
        "\nManual feedback shares only selected feedback categories. "
        "Media, MCAP and product telemetry are excluded.\n"
        "All categories start local-only in config/feedback.yaml."
    )
    return ask_yes_no("Enable manual rich feedback upload", False)


def _print_summary(
    home: Path,
    profile: str,
    robot: str,
    safety: str,
    telemetry_enabled: bool,
    diagnostics_enabled: bool,
    rich_feedback_enabled: bool,
    enable_mcp: bool,
    use_cases: dict[str, bool],
) -> None:
    print("\n" + "=" * 62)
    print(" First Boot Summary")
    print("=" * 62)
    print(f"Workspace:       {home}")
    print(f"Profile:         {profile}")
    print(f"Robot:           {robot}")
    print(f"Safety:          {safety}")
    print(f"Telemetry:       {'enabled' if telemetry_enabled else 'disabled'}")
    print(f"Diagnostics:     {'enabled' if diagnostics_enabled else 'disabled'}")
    print(f"Rich feedback:   {'enabled' if rich_feedback_enabled else 'disabled'}")
    print(f"MCP config:      {'enabled' if enable_mcp else 'disabled'}")
    print("Use cases:")
    for key, val in use_cases.items():
        print(f"  • {key}: {'yes' if val else 'no'}")
    print("=" * 62)


def _current_settings(home: Path) -> dict:
    check_workspace_paths(home)
    return read_setup_config(home)


def run_firstboot_interactive(args: argparse.Namespace) -> int:
    """Run the interactive firstboot wizard."""
    print(WELCOME_MESSAGE)

    home = setup_home(getattr(args, "workspace", None))
    home = _interactive_workspace(home)

    if is_workspace_initialized(home) and not args.force:
        print(f"\nExisting ROSClaw workspace detected: {home}")
        print("A backup of your current rosclaw.yaml will be created before merging.")
        if not ask_yes_no("Continue and merge configuration", True):
            print("First boot cancelled. Existing configuration kept.")
            return 0

    current = _current_settings(home)
    profile = current.get("workspace", {}).get("profile") or _interactive_profile(
        getattr(args, "profile", "offline")
    )
    use_cases = _interactive_use_cases(current)
    runtime = current.get("runtime", {})
    robot = runtime.get("robot_id") or getattr(args, "robot", None) or _interactive_robot()
    safety = runtime.get("safety_level") or getattr(args, "safety", None) or _interactive_safety()
    for name in ("ros2", "memory", "practice", "auto"):
        if getattr(args, f"enable_{name}", False):
            use_cases[name] = True

    enable_mcp = use_cases.get("mcp", True)
    if getattr(args, "disable_mcp", False):
        enable_mcp = False
    elif getattr(args, "enable_mcp", False):
        enable_mcp = True
    elif enable_mcp:
        enable_mcp = ask_yes_no("Generate MCP config sample", True)
    use_cases["mcp"] = enable_mcp
    if getattr(args, "disable_sandbox", False):
        use_cases["sandbox"] = False
    elif getattr(args, "enable_sandbox", False):
        use_cases["sandbox"] = True

    telemetry_enabled = _consent_choice(args, "telemetry", _interactive_telemetry)
    diagnostics_enabled = _consent_choice(args, "diagnostics", _interactive_diagnostics)
    rich_feedback_enabled = _consent_choice(args, "rich_feedback", _interactive_rich_feedback)

    _print_summary(
        home=home,
        profile=profile,
        robot=robot,
        safety=safety,
        telemetry_enabled=telemetry_enabled,
        diagnostics_enabled=diagnostics_enabled,
        rich_feedback_enabled=rich_feedback_enabled,
        enable_mcp=enable_mcp,
        use_cases=use_cases,
    )

    if not ask_yes_no("Apply these settings", True):
        print("\nFirst boot cancelled. No changes were made.")
        return 0

    with setup_lock(home):
        if _current_settings(home) != current:
            raise SetupError(
                "config/rosclaw.yaml", "Settings changed during setup. Review the new values."
            )
        exit_code = _write_firstboot(
            home=home,
            existing=current,
            change_auto=bool(getattr(args, "enable_auto", False))
            or use_cases.get("auto", False) != _module_defaults(current)["auto"],
            profile=profile,
            robot=robot,
            safety=safety,
            telemetry_enabled=telemetry_enabled,
            diagnostics_enabled=diagnostics_enabled,
            rich_feedback_enabled=rich_feedback_enabled,
            enable_mcp=enable_mcp,
            use_cases=use_cases,
            force=args.force,
            json_output=args.json,
            dev=args.dev,
        )
    if exit_code == 0 and enable_mcp and not args.json:
        print("Connect a coding agent in your project with `rosclaw agent install --skip-secrets`.")
    return exit_code


# ------------------------------------------------------------------
# Non-interactive flow
# ------------------------------------------------------------------


def run_firstboot_noninteractive(args: argparse.Namespace) -> int:
    """Run firstboot with CLI arguments only."""
    home = setup_home(getattr(args, "workspace", None))

    if getattr(args, "dry_run", False):
        return _configure(home, args)
    with setup_lock(home):
        return _configure(home, args)


def _configure(home: Path, args: argparse.Namespace) -> int:
    current = _current_settings(home)
    runtime = current.get("runtime", {})
    profile = (
        current.get("workspace", {}).get("profile") or getattr(args, "profile", None) or "offline"
    )
    robot = runtime.get("robot_id") or getattr(args, "robot", None) or "sim_ur5e"
    safety = runtime.get("safety_level") or getattr(args, "safety", None) or "strict"

    telemetry_enabled = _consent_choice(args, "telemetry")
    diagnostics_enabled = _consent_choice(args, "diagnostics")
    rich_feedback_enabled = _consent_choice(args, "rich_feedback")

    use_cases = _module_defaults(current)
    for name in use_cases:
        if getattr(args, f"disable_{name}", False):
            use_cases[name] = False
        elif getattr(args, f"enable_{name}", False):
            use_cases[name] = True
    enable_mcp = use_cases["mcp"]

    if getattr(args, "dry_run", False):
        workspace_state(home)
        check_feedback_settings(home)
        if enable_mcp:
            read_mcp_config(home)
        if args.json:
            preview = {
                "dry_run": True,
                "workspace": str(home),
                "profile": profile,
                "robot": robot,
                "safety": safety,
                "telemetry": telemetry_enabled,
                "diagnostics": diagnostics_enabled,
                "rich_feedback": rich_feedback_enabled,
                **use_cases,
            }
            print(json.dumps(preview))
        else:
            print("First boot preview. No changes applied.")
            _print_summary(
                home,
                profile,
                robot,
                safety,
                telemetry_enabled,
                diagnostics_enabled,
                rich_feedback_enabled,
                enable_mcp,
                use_cases,
            )
        return 0

    return _write_firstboot(
        home=home,
        existing=current,
        change_auto=getattr(args, "enable_auto", False),
        profile=profile,
        robot=robot,
        safety=safety,
        telemetry_enabled=telemetry_enabled,
        diagnostics_enabled=diagnostics_enabled,
        rich_feedback_enabled=rich_feedback_enabled,
        enable_mcp=enable_mcp,
        use_cases=use_cases,
        force=args.force,
        json_output=args.json,
        dev=args.dev,
    )


# ------------------------------------------------------------------
# Shared write logic
# ------------------------------------------------------------------


def initialize_config(home: Path, *, force: bool) -> None:
    """Prepare a locked workspace without running diagnostics or changing consent."""
    current = _current_settings(home)
    if (home / "config/rosclaw.yaml").exists() and not force:
        if not validate_config(home)[0]:
            raise SetupError(
                "config/rosclaw.yaml", "Check settings or use --force to fill defaults."
            )
        init_workspace(home)
        return
    profile = current.get("workspace", {}).get("profile", "offline")
    config = FirstbootConfig(
        workspace={"home": str(home), "profile": profile},
        telemetry=current.get("telemetry", {}),
    )
    # Repair never grants new consent or activates a cloud profile.
    defaults = _module_defaults(current)
    config.runtime["ros2_enabled"] = defaults["ros2"]
    for name in ("sandbox", "mcp", "practice", "memory"):
        getattr(config, name)["enabled"] = defaults[name]
    init_workspace(home)
    generate_rosclaw_yaml(home, config, existing=current)


def _write_firstboot(
    home: Path,
    existing: dict,
    change_auto: bool,
    profile: str,
    robot: str,
    safety: str,
    telemetry_enabled: bool,
    diagnostics_enabled: bool,
    rich_feedback_enabled: bool,
    enable_mcp: bool,
    use_cases: dict[str, bool],
    force: bool,
    json_output: bool,
    dev: bool,
) -> int:
    """Create workspace, write configs, run doctor, print results."""
    _ = dev  # reserved for future dev-mode path handling

    telemetry = check_feedback_settings(home)
    if enable_mcp:
        read_mcp_config(home)
    workspace = init_workspace(home, force=force)

    config = FirstbootConfig(
        workspace={"home": str(home), "profile": profile},
        runtime={"robot_id": robot, "safety_level": safety},
    )
    config.apply_profile(profile)

    for name in ("sandbox", "mcp", "practice", "memory"):
        existing.setdefault(name, {})["enabled"] = use_cases.get(name, False)
    existing.setdefault("runtime", {})["ros2_enabled"] = use_cases.get("ros2", False)
    if change_auto:
        for name in ("auto", "darwin", "evolution"):
            existing.setdefault(name, {})["enabled"] = use_cases.get("auto", False)
    config.telemetry["enabled"] = telemetry_enabled
    config.telemetry["anonymous_install_ping"] = telemetry_enabled
    generate_rosclaw_yaml(home, config, existing=existing)
    generate_telemetry_yaml(home, telemetry_enabled, existing=telemetry)
    generate_feedback_yaml(home)
    if enable_mcp:
        generate_mcp_config(home)
    if use_cases.get("real_robot", False):
        safety_path = home / "config" / "REAL_ROBOT_SAFETY.md"
        if not safety_path.exists():
            atomic_write_bytes(safety_path, SAFETY_NOTICE.encode())

    install_state = load_install_state(home) or {}
    install_state["install_id"] = workspace["install_id"]
    install_state.setdefault("installer_version", __version__)
    install_state.setdefault("installed_at", datetime.now(UTC).isoformat().replace("+00:00", "Z"))
    install_channel = install_state.setdefault(
        "install_channel", config.workspace["install_channel"]
    )
    install_state["firstboot_completed"] = False
    install_state["firstboot_profile"] = profile
    install_state["firstboot_robot"] = robot
    install_state["firstboot_safety"] = safety
    install_state["firstboot_at"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    save_install_state(home, install_state)

    installation = InstallationManager(home).ensure_installation(
        install_channel=install_channel,
        telemetry_enabled=telemetry_enabled,
        diagnostics_enabled=diagnostics_enabled,
        rich_feedback_enabled=False,
    )
    if rich_feedback_enabled:
        try:
            ConsentManager(home).set_rich_feedback(True)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1

    client = TelemetryClient(home)
    if telemetry_enabled:
        with contextlib.suppress(Exception):
            client.record_event(event_type="firstboot_started")
        if installation.is_new:
            with contextlib.suppress(Exception):
                client.record_event(
                    event_type="install_completed",
                    payload={"install_channel": install_channel},
                )

    doctor = FirstbootDoctor(home)
    result = doctor.run_setup(json_output=json_output)

    install_state["firstboot_completed"] = result.exit_code == 0
    install_state["last_doctor_status"] = result.status.value
    save_install_state(home, install_state)
    if result.exit_code != 0:
        return result.exit_code
    if telemetry_enabled and not json_output:
        with contextlib.suppress(Exception):
            client.record_event(
                event_type="firstboot_completed",
                payload={
                    "profile": profile,
                    "robot": robot,
                    "safety": safety,
                    "doctor_status": result.status.value.lower(),
                    "enabled_modules": [k for k, v in use_cases.items() if v],
                },
            )

    if not json_output:
        _print_success(home, profile, result.status.value, result.checks)

    return result.exit_code


def _print_success(home: Path, profile: str, status: str, checks: list[Any]) -> None:
    warnings = [c for c in checks if getattr(c, "status", None) in ("WARN", "FAIL")]

    print("\n" + "=" * 62)
    print(" ROSClaw First Boot Complete")
    print("=" * 62)
    print(f"Profile:    {profile}")
    print(f"Workspace:  {home}")
    print(f"Config:     {home / 'config' / 'rosclaw.yaml'}")
    print(f"Runtime:    {status}")
    if warnings:
        print("\nWarnings:")
        for c in warnings:
            print(f"  • {getattr(c, 'name', c.id)}: {getattr(c, 'message', '')}")
    print("\nNext steps:")
    print("  1. Run your first verified simulation")
    print("     rosclaw demo run ur5e-reach")
    print("\n  2. Explain its receipt")
    print("     rosclaw explain latest")
    print("\n  3. Check evidence-backed capabilities")
    print("     rosclaw status capabilities")
    print("\n  4. Connect an Agent")
    print("     rosclaw agent install --project-root . --skip-secrets")
    print("\n  5. View the doctor report")
    print("     rosclaw doctor --full")
    print("=" * 62)


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------


def run_firstboot(args: argparse.Namespace) -> int:
    """Dispatch to interactive or non-interactive firstboot."""
    try:
        if getattr(args, "dry_run", False) or args.yes or not _is_tty():
            return run_firstboot_noninteractive(args)
        return run_firstboot_interactive(args)
    except (ValueError, OSError, RecursionError) as exc:
        message = "Check file types, configuration and install IDs."
        detail = {"status": "FAILED", "error": "WORKSPACE_SETUP_FAILED"}
        if isinstance(exc, SetupError):
            detail.update(file=exc.file, message=str(exc))
            message = f"{exc.file} — {exc}"
        if getattr(args, "json", False):
            print(json.dumps(detail))
        else:
            print(f"Cannot configure the workspace. {message}", file=sys.stderr)
        return 1


__all__ = [
    "ask_choice",
    "ask_yes_no",
    "ask_text",
    "run_firstboot",
    "run_firstboot_interactive",
    "run_firstboot_noninteractive",
]
