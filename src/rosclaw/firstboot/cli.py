"""Small workspace command parsers shared by the console and legacy parser."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any

import yaml

from rosclaw.feedback.hooks import telemetry_command_hook
from rosclaw.feedback.telemetry_client import TelemetryClient
from rosclaw.utils.files import atomic_write_bytes

from .config import PROFILES, read_setup_config, validate_config
from .wizard import initialize_config, run_firstboot
from .workspace import (
    SetupError,
    backup_file,
    check_workspace_paths,
    resolve_home,
    setup_home,
    setup_lock,
)


def add_workspace_parsers(subparsers: Any) -> None:
    init_parser = subparsers.add_parser("init", help="Initialize a ROSClaw workspace")
    init_parser.add_argument(
        "workspace", metavar="DIR", nargs="?", help="Default to ROSCLAW_HOME or ~/.rosclaw"
    )
    init_parser.add_argument(
        "--force", action="store_true", help="Back up the current config and fill missing defaults"
    )

    # doctor
    doctor_parser = subparsers.add_parser(
        "doctor", help="Check Core and optional local devices (--full for workspace diagnostics)"
    )
    doctor_parser.add_argument(
        "--ros2", action="store_true", help="Check ROS2 environment profile (L1-L5)"
    )
    doctor_parser.add_argument(
        "--ros", action="store_true", help="Check rosbridge ROS connector profile (no rclpy)"
    )
    doctor_parser.add_argument(
        "--realsense", action="store_true", help="Check RealSense D405 stack"
    )
    doctor_parser.add_argument(
        "--endpoint", default="ws://127.0.0.1:9090", help="rosbridge endpoint for --ros check"
    )
    doctor_parser.add_argument("--bootstrap", action="store_true", help="L0 bootstrap check only")
    doctor_parser.add_argument("--full", action="store_true", help="Run L1-L3 full health check")
    doctor_parser.add_argument(
        "--level",
        choices=["package", "configured", "runtime", "connected", "execution", "verified"],
        default=None,
        help="Run progressive execution-readiness checks",
    )
    doctor_parser.add_argument("--fix", action="store_true", help="Auto-fix safe issues only")
    doctor_parser.add_argument(
        "--task",
        default=None,
        metavar="GOAL",
        help="Task readiness check (e.g. --task '画五角星'): trajectory/executor/verifier",
    )
    doctor_parser.add_argument("--json", action="store_true", help="Output structured JSON")
    doctor_parser.add_argument("--gpu", action="store_true", help="Include GPU/CUDA check")
    doctor_parser.add_argument(
        "--network", action="store_true", help="Include network reachability check"
    )

    # firstboot
    firstboot_parser = subparsers.add_parser("firstboot", help="Run ROSClaw first boot wizard")
    firstboot_parser.add_argument(
        "--yes", action="store_true", help="Non-interactive mode with defaults"
    )
    firstboot_parser.add_argument("--workspace", default=None, help="Custom workspace path")
    firstboot_parser.add_argument(
        "--profile", choices=["offline", "cloud", "hybrid"], default="offline"
    )
    firstboot_parser.add_argument("--robot", default="sim_ur5e", help="Default robot profile")
    firstboot_parser.add_argument(
        "--safety", choices=["strict", "moderate", "relaxed"], default="strict"
    )
    firstboot_parser.add_argument("--enable-sandbox", action="store_true", help="Enable sandbox")
    firstboot_parser.add_argument("--disable-sandbox", action="store_true", help="Disable sandbox")
    firstboot_parser.add_argument(
        "--enable-mcp", action="store_true", help="Enable MCP config generation"
    )
    firstboot_parser.add_argument(
        "--disable-mcp", action="store_true", help="Disable MCP config generation"
    )
    firstboot_parser.add_argument("--enable-ros2", action="store_true", help="Enable ROS 2 mode")
    firstboot_parser.add_argument(
        "--enable-memory", action="store_true", help="Enable memory module"
    )
    firstboot_parser.add_argument(
        "--enable-practice", action="store_true", help="Enable practice capture"
    )
    firstboot_parser.add_argument(
        "--enable-auto", action="store_true", help="Enable auto evolution"
    )
    firstboot_parser.add_argument(
        "--telemetry", action="store_true", help="Enable anonymous telemetry"
    )
    firstboot_parser.add_argument(
        "--no-telemetry", action="store_true", help="Disable anonymous telemetry"
    )
    firstboot_parser.add_argument(
        "--diagnostics", action="store_true", help="Allow redacted diagnostic upload"
    )
    firstboot_parser.add_argument(
        "--no-diagnostics", action="store_true", help="Disallow redacted diagnostic upload"
    )
    firstboot_parser.add_argument(
        "--rich-feedback", action="store_true", help="Allow manual rich feedback upload"
    )
    firstboot_parser.add_argument(
        "--no-rich-feedback", action="store_true", help="Disallow manual rich feedback upload"
    )
    firstboot_parser.add_argument("--dev", action="store_true", help="Developer mode")
    firstboot_parser.add_argument(
        "--force", action="store_true", help="Re-run even if already initialized"
    )
    firstboot_parser.add_argument(
        "--dry-run", action="store_true", help="Show what would be done without writing"
    )
    firstboot_parser.add_argument("--json", action="store_true", help="JSON output")

    # config
    config_parser = subparsers.add_parser("config", help="Configuration commands")
    config_subparsers = config_parser.add_subparsers(dest="config_command")
    config_subparsers.add_parser("show", help="Show saved settings with credential fields masked")
    config_subparsers.add_parser("path", help="Show config file path")
    config_subparsers.add_parser("validate", help="Validate config schema")
    config_edit_parser = config_subparsers.add_parser("edit", help="Open config in editor")
    config_edit_parser.add_argument(
        "--editor", default=None, help="Editor command (default: $EDITOR or nano)"
    )

    # profile
    profile_parser = subparsers.add_parser("profile", help="Profile management")
    profile_subparsers = profile_parser.add_subparsers(dest="profile_command")
    profile_subparsers.add_parser("list", help="List available profiles")
    profile_use_parser = profile_subparsers.add_parser("use", help="Activate a profile")
    profile_use_parser.add_argument("profile_name", choices=PROFILES)
    profile_subparsers.add_parser("current", help="Show active profile")

    for parser, handler in (
        (init_parser, cmd_init),
        (doctor_parser, cmd_doctor),
        (firstboot_parser, run_firstboot),
        (config_parser, cmd_config),
        (profile_parser, cmd_profile),
    ):
        parser.set_defaults(workspace_handler=handler, workspace_help=parser.print_help)


def dispatch_workspace_argv(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="rosclaw")
    add_workspace_parsers(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    with telemetry_command_hook(args):
        return args.workspace_handler(args)


def cmd_init(args: argparse.Namespace) -> int:
    try:
        home = setup_home(args.workspace)
        with setup_lock(home):
            initialize_config(home, force=args.force)
    except (OSError, ValueError, RecursionError) as exc:
        return _config_error(exc)
    print(f"[ROSClaw] Workspace {home}")
    print(f"[ROSClaw] Run ROSCLAW_HOME={shlex.quote(str(home))} rosclaw config validate")
    return 0


def _cmd_doctor_ros2() -> int:
    """Run L1-L5 ROS2 environment profile check."""
    import subprocess

    checks = []

    # L1: ros2 CLI
    ros2_path = shutil.which("ros2")
    l1_ok = ros2_path is not None
    checks.append(("L1: ros2 CLI", ros2_path or "not found", l1_ok))

    # L2: ROS_DISTRO / AMENT_PREFIX_PATH
    distro = os.environ.get("ROS_DISTRO", "")
    ament = os.environ.get("AMENT_PREFIX_PATH", "")
    l2_ok = bool(distro and ament)
    if l2_ok:
        checks.append(("L2: ROS_DISTRO", f"{distro} @ {ament.split(':')[0]}", True))
    else:
        # Fallback: check /opt/ros
        opt_ros = "/opt/ros"
        if os.path.isdir(opt_ros):
            distros = [d for d in os.listdir(opt_ros) if os.path.isdir(os.path.join(opt_ros, d))]
            if distros:
                checks.append(
                    (
                        "L2: ROS_DISTRO",
                        f"unset (found /opt/ros/{distros[0]} — source setup.bash?)",
                        False,
                    )
                )
            else:
                checks.append(("L2: ROS_DISTRO", "not set, no /opt/ros/* found", False))
        else:
            checks.append(("L2: ROS_DISTRO", "not set, /opt/ros missing", False))

    # L3: rclpy import
    try:
        import rclpy  # noqa: F401

        l3_ok = True
        checks.append(("L3: Python rclpy", "OK", True))
    except ImportError as exc:
        l3_ok = False
        checks.append(("L3: Python rclpy", f"FAIL: {exc}", False))

    # L4: ros2 graph commands
    l4_ok = True
    l4_failures = []
    for cmd, label in [
        ("ros2 topic list", "topic"),
        ("ros2 service list", "service"),
        ("ros2 node list", "node"),
    ]:
        try:
            result = subprocess.run(cmd.split(), capture_output=True, text=True, timeout=10)
            if result.returncode != 0:
                l4_ok = False
                l4_failures.append(f"{label}: {result.stderr.strip()[:60]}")
        except Exception as exc:
            l4_ok = False
            l4_failures.append(f"{label}: {exc}")
    if l4_ok:
        checks.append(("L4: Graph commands", "OK", True))
    else:
        checks.append(("L4: Graph commands", "; ".join(l4_failures), False))

    # L5: active pub/sub (optional — no running nodes is OK for a fresh env)
    try:
        result = subprocess.run(
            ["ros2", "topic", "list"], capture_output=True, text=True, timeout=10
        )
        topics = result.stdout.strip().splitlines() if result.returncode == 0 else []
        if topics and topics != ["/rosout"]:
            checks.append(("L5: Active pub/sub", f"{len(topics)} topic(s)", True))
            l5_ok = True
        else:
            checks.append(
                (
                    "L5: Active pub/sub",
                    "no active topics (no running nodes — OK for fresh env)",
                    True,
                )
            )
            l5_ok = True
    except Exception as exc:
        checks.append(("L5: Active pub/sub", f"FAIL: {exc}", False))
        l5_ok = False

    # Print report
    print("=" * 60)
    print("ROSClaw Doctor — ROS2 Environment Profile")
    print("=" * 60)
    for name, value, ok in checks:
        icon = "✅" if ok else "❌"
        print(f"  {icon} {name:<28} {value}")
    print("=" * 60)

    # Determine level
    level = 0
    for i, ok in enumerate([l1_ok, l2_ok, l3_ok, l4_ok, l5_ok], 1):
        if ok:
            level = i
        else:
            break

    print(f"  Level achieved: L{level}")

    if level >= 4:
        print("  ROS2 profile: READY — ROSClaw ROS2 wrapper can run")
        return 0
    elif level >= 3:
        print("  ROS2 profile: PARTIAL — Python API OK but graph commands failed")
        print("  ROS2 wrapper importable but may fail at runtime if daemon is down")
        return 0
    elif level >= 1:
        print("  ROS2 profile: NOT READY — CLI found but Python API missing")
        print("  Tip: source /opt/ros/<distro>/setup.bash in your shell")
        return 1
    else:
        print("  ROS2 profile: NOT AVAILABLE — ROS2 not installed")
        print("  ROSClaw will run in sim-only / mock-only mode")
        return 0  # Not an error — sim-only is valid


def cmd_doctor(args: argparse.Namespace) -> int:
    """Deep health diagnosis for ROSClaw runtime and dependencies."""
    if getattr(args, "ros", False):
        from rosclaw.connectors.ros.cli import cmd_doctor_ros

        return cmd_doctor_ros(args)
    home = resolve_home()
    if getattr(args, "fix", False) or not (home / "config" / "installation.json").is_file():
        return _run_doctor(args)
    client = TelemetryClient(home)
    _record_doctor_event(client, "doctor_started")

    exit_code = 1
    try:
        exit_code = _run_doctor(args)
    finally:
        status = "success" if exit_code == 0 else "failure"
        _record_doctor_event(client, "doctor_completed", status)
    return exit_code


def _run_doctor_task(goal: str, *, json_output: bool = False) -> int:
    """七审 PR-SEVEN-5：`rosclaw doctor task <goal>`——按第一方 Robot
    Kit manifest 静态评估任务就绪（trajectory/executor/verifier）；
    MISSING 时给结构化 remediation（幂等、可取消、绝不自动完成
    REAL 授权）。"""
    import importlib.util

    from rosclaw.sim.robot_kit import configured_sim_body, kit_for_body, required_groups_for_goal

    home = resolve_home()
    body_id, disabled = configured_sim_body(home)
    kit = kit_for_body(body_id)
    required = required_groups_for_goal(goal)
    missing: list[str] = []
    if kit is None or kit.kit_id in disabled:
        missing = list(required)
    else:
        checks = {
            "trajectory": any("plan" in t for t in kit.compute_tools),
            "verifier": any("verify" in t for t in (*kit.compute_tools, *kit.observation_tools)),
            "executor": importlib.util.find_spec(kit.executor_module) is not None,
        }
        missing = [name for name in required if not checks.get(name, False)]
    remediation = None
    if missing and kit is not None:
        remediation = {
            "kind": "enable_robot_kit",
            "kit_id": kit.kit_id,
            "idempotent": True,
            "cancellable": True,
            "real_authorization": False,
            "command": f"/robot repair {kit.kit_id}",
        }
    report = {
        "goal": goal,
        "body_id": body_id,
        "kit_id": kit.kit_id if kit else None,
        "required": required,
        "missing": missing,
        "state": "READY" if not missing else "MISSING",
        "remediation": remediation,
        "note": "Static manifest check. Inspect live status and execution receipts through rosclawd.",
    }
    if json_output:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"Task readiness: {report['state']} (body={body_id}, kit={report['kit_id']})")
        print(f"  required: {', '.join(required)}")
        if missing:
            print(f"  missing:  {', '.join(missing)}")
            if remediation:
                print(
                    f"  remediation: {remediation['command']} "
                    f"(idempotent, cancellable, no REAL authorization)"
                )
    return 0 if not missing else 1


def _run_doctor(args: argparse.Namespace) -> int:
    """Internal doctor implementation."""
    # 七审 PR-SEVEN-5：task readiness——静态检查（无需 agentd 在线）：
    # "画五角星"需要 trajectory + executor + verifier。
    if getattr(args, "task", None):
        return _run_doctor_task(str(args.task), json_output=getattr(args, "json", False))
    if getattr(args, "level", None):
        from rosclaw.runtime.doctor_levels import LevelDoctor

        level_result = LevelDoctor(resolve_home()).run(args.level)
        if getattr(args, "json", False):
            print(json.dumps(level_result.to_dict(), indent=2, default=str))
        else:
            fields = [
                ("Package healthy", level_result.package_healthy),
                ("Configured", level_result.configured),
                ("Runtime initialized", level_result.runtime_initialized),
                ("Southbound connected", level_result.southbound_connected),
                ("Action dry run", level_result.action_dry_run),
                ("Verified action path", level_result.verified_action_path),
                ("Robot connected", level_result.robot_connected),
                ("Real execution ready", level_result.real_execution_ready),
            ]
            print("=" * 60)
            print(f"ROSClaw Doctor - {level_result.requested_level.value.upper()}")
            print("=" * 60)
            for name, ready in fields:
                print(f"{name:<25} {'YES' if ready else 'NO'}")
            print(f"Verified execution mode  {level_result.verified_execution_mode or 'NONE'}")
            print("=" * 60)
            for check in level_result.checks:
                scope = "required" if check.required else "informational"
                print(
                    f"[{'PASS' if check.passed else 'FAIL'}] {check.id} ({scope}): {check.detail}"
                )
            print("=" * 60)
        return level_result.exit_code

    # --ros2 profile check: L1-L5 layered ROS2 environment validation
    if getattr(args, "ros2", False):
        return _cmd_doctor_ros2()

    # RealSense D405 stack check
    if getattr(args, "realsense", False):
        return _run_doctor_realsense(args)

    from rosclaw.firstboot.doctor import FirstbootDoctor

    doctor = FirstbootDoctor(resolve_home())
    fix = getattr(args, "fix", False)
    as_json = getattr(args, "json", False)
    if getattr(args, "bootstrap", False):
        return doctor.run_bootstrap(fix=fix, json_output=as_json).exit_code
    if fix or any(getattr(args, flag, False) for flag in ("full", "gpu", "network")):
        return doctor.run_full(
            fix=fix,
            json_output=as_json,
            check_gpu=getattr(args, "gpu", False),
            check_network=getattr(args, "network", False),
        ).exit_code
    checks, warnings, issues = _collect_realsense_checks(args)
    return doctor.run_core(
        json_output=as_json, realsense=checks, recommendations=warnings + issues
    ).exit_code


def _record_doctor_event(
    client: TelemetryClient, event_type: str, status: str | None = None
) -> None:
    """Record a doctor_started / doctor_completed telemetry event."""
    import contextlib

    with contextlib.suppress(Exception):
        client.record_event(
            event_type=event_type,
            command_name="doctor",
            command_status=status,
        )


def _collect_realsense_checks(
    args: argparse.Namespace,
) -> tuple[list[tuple[str, str, bool]], list[str], list[str]]:
    """Collect RealSense D405 health checks without formatting output."""
    import importlib
    import subprocess

    from rosclaw.mcp.onboarding.installed import InstalledRegistry
    from rosclaw.runtime import RobotRegistry

    checks: list[tuple[str, str, bool]] = []
    warnings: list[str] = []
    issues: list[str] = []

    # 1. rs-enumerate-devices
    rs_enum = shutil.which("rs-enumerate-devices")
    if rs_enum:
        try:
            proc = subprocess.run(
                [rs_enum, "--compact"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            output = proc.stdout.strip().lower()
            enum_ok = proc.returncode == 0 and bool(output) and "no device" not in output
            summary = "found" if enum_ok else "no devices"
            if not enum_ok:
                issues.append("RealSense enumeration did not find a device")
            if enum_ok:
                # Detect USB mode from output
                if "USB2" in proc.stdout or "Usb2" in proc.stdout:
                    warnings.append("RealSense running on USB2 (degraded bandwidth). Use USB3.")
                if "USB3" in proc.stdout or "Usb3" in proc.stdout:
                    summary = "USB3 device found"
        except Exception as exc:
            enum_ok = False
            summary = f"error: {exc}"
            issues.append("RealSense enumeration failed")
    else:
        enum_ok = False
        summary = "not installed"
        issues.append("rs-enumerate-devices not found; install librealsense2-utils")
    checks.append(("rs-enumerate-devices", summary, enum_ok))

    # 2. pyrealsense2
    try:
        import pyrealsense2 as rs

        checks.append(("pyrealsense2", getattr(rs, "__version__", "installed"), True))
    except (ImportError, OSError, RuntimeError):
        checks.append(("pyrealsense2", "unavailable", False))
        warnings.append(
            "Local pyrealsense2 unavailable. Check the managed adapter environment "
            "for REAL capture. The offline benchmark only reads recorded summaries."
        )

    # 3. ROS2 checks
    ros2_cli = shutil.which("ros2")
    checks.append(("ros2 CLI", "found" if ros2_cli else "not found", ros2_cli is not None))
    if not ros2_cli:
        warnings.append("ros2 CLI not found; ROS2 RealSense checks skipped")

    try:
        importlib.import_module("rclpy")
        checks.append(("rclpy", "OK", True))
    except Exception as exc:
        checks.append(("rclpy", f"FAIL: {exc}", False))
        warnings.append("rclpy not importable")

    if ros2_cli:
        try:
            proc = subprocess.run(
                ["ros2", "pkg", "list"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            pkg_list = proc.stdout if proc.returncode == 0 else ""
            has_realsense2_camera = "realsense2_camera" in pkg_list.splitlines()
            checks.append(
                (
                    "realsense2_camera package",
                    "found" if has_realsense2_camera else "not found",
                    has_realsense2_camera,
                )
            )
            if not has_realsense2_camera:
                warnings.append("realsense2_camera ROS2 package not found")
        except Exception as exc:
            checks.append(("realsense2_camera package", f"error: {exc}", False))

    # 4. Installed RealSense MCPs
    installed_ok: list[str] = []
    try:
        registry = InstalledRegistry()
        records = registry.list()
        for name in ("librealsense-mcp", "realsense-ros-mcp"):
            rec = next((r for r in records if r.name == name), None)
            if rec and rec.status in ("installed", "healthy"):
                installed_ok.append(f"{name} ({rec.status})")
            elif rec:
                issues.append(
                    f"{name} health is unverified ({rec.status}). Run `rosclaw mcp health`."
                )
            else:
                issues.append(f"{name} not installed; run `rosclaw mcp install --from-git ...`")
        checks.append(
            (
                "RealSense MCPs",
                ", ".join(installed_ok) if installed_ok else "none",
                len(installed_ok) == 2,
            )
        )
    except Exception as exc:
        checks.append(("RealSense MCPs", f"error: {exc}", False))
        issues.append("Unable to read the RealSense MCP inventory")

    # 5. e-URDF profile
    try:
        robot_registry = RobotRegistry()
        profile = robot_registry.get("realsense_d405")
        checks.append(
            ("realsense_d405 profile", "found" if profile else "missing", profile is not None)
        )
        if not profile:
            issues.append("realsense_d405 e-URDF profile missing")
    except Exception as exc:
        checks.append(("realsense_d405 profile", f"error: {exc}", False))
        issues.append(f"Could not load realsense_d405 profile: {exc}")

    # 6. Cosmos endpoint (optional)
    if not getattr(args, "network", False):
        checks.append(("Cosmos endpoint", "not checked (use --realsense --network)", False))
        return checks, warnings, issues
    cosmos_reachable = False
    try:
        import urllib.request

        req = urllib.request.Request("http://127.0.0.1:5000/health", method="HEAD")
        with urllib.request.urlopen(req, timeout=2) as resp:
            cosmos_reachable = resp.status == 200
    except Exception:
        pass
    checks.append(
        ("Cosmos endpoint", "reachable" if cosmos_reachable else "not reachable", cosmos_reachable)
    )

    return checks, warnings, issues


def _run_doctor_realsense(args: argparse.Namespace) -> int:
    """Run RealSense D405 health checks."""
    checks, warnings, issues = _collect_realsense_checks(args)

    result = {
        "profile": "realsense",
        "scope": "local_inventory",
        "real_execution_ready": False,
        "checks": [{"name": n, "value": v, "ok": o} for n, v, o in checks],
        "warnings": warnings,
        "issues": issues,
        "healthy": len(issues) == 0,
    }

    if getattr(args, "json", False):
        print(json.dumps(result, indent=2, default=str))
        return 0 if result["healthy"] else 1

    print("=" * 60)
    print("ROSClaw Doctor — RealSense D405")
    print("=" * 60)
    for name, value, ok in checks:
        icon = "✅" if ok else "⚠️"
        print(f"  {icon} {name:<30} {value}")
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  • {w}")
    if issues:
        print(f"\nIssues found ({len(issues)}):")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
    print("=" * 60)
    return 0 if result["healthy"] else 1


def _config_error(exc: Exception) -> int:
    if isinstance(exc, SetupError):
        print(f"[ROSClaw] {exc.file} — {exc}", file=sys.stderr)
    else:
        print("[ROSClaw] Review workspace permissions and file contents.", file=sys.stderr)
    return 1


_PRIVATE_FIELD = re.compile(
    r"api[-_]?key|pass(word|wd|phrase)|secret|credential|token|authorization|"
    r"cookie|private[-_]?key|access[-_]?key|dsn|seekdb[-_]?url",
    re.IGNORECASE,
)


def _display_settings(data: dict) -> str:
    """Mask known fields on the parsed tree and preserve shared YAML references."""
    pending: list[Any] = [data]
    seen = set()
    while pending:
        obj = pending.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        for key in obj if isinstance(obj, dict) else range(len(obj)):
            value = obj[key]
            if _PRIVATE_FIELD.search(str(key)) or (
                isinstance(value, str) and "://" in value and ("@" in value or "?" in value)
            ):
                obj[key] = "[redacted]"
            elif isinstance(value, (dict, list)):
                pending.append(value)
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def cmd_config(args: argparse.Namespace) -> int:
    home = setup_home()
    path = home / "config/rosclaw.yaml"
    if args.config_command == "path":
        print(path)
        return 0
    if not args.config_command:
        args.workspace_help()
        return 1
    try:
        check_workspace_paths(home)
        if args.config_command == "validate":
            valid, errors = validate_config(home)
            if valid:
                print("[ROSClaw] Config is valid.")
                return 0
            print("[ROSClaw] Config validation failed.")
            for error in errors:
                print(f"  • {error}")
            return 1
        if not path.is_file():
            print("[ROSClaw] No config found. Run `rosclaw firstboot`.")
            return 1
        if args.config_command == "show":
            print(_display_settings(read_setup_config(home)), end="")
            return 0
        with setup_lock(home):
            try:
                editor = shlex.split(args.editor or os.environ.get("EDITOR") or "nano")
                if not editor:
                    raise ValueError("Empty editor")
                return subprocess.run([*editor, str(path)], check=False).returncode
            except (ValueError, OSError):
                print("Cannot launch editor. Check --editor or EDITOR.", file=sys.stderr)
                return 1
    except (OSError, ValueError, RecursionError) as exc:
        return _config_error(exc)


def cmd_profile(args: argparse.Namespace) -> int:
    home = setup_home()
    if args.profile_command == "list":
        print("Available profiles")
        for name in PROFILES:
            print(f"  • {name}")
        return 0
    if not args.profile_command:
        args.workspace_help()
        return 1
    try:
        check_workspace_paths(home)
        path = home / "config/rosclaw.yaml"
        if args.profile_command == "current":
            print(read_setup_config(home).get("workspace", {}).get("profile", "offline"))
            return 0
        if not path.is_file():
            print("[ROSClaw] No config found. Run `rosclaw firstboot`.")
            return 1
        with setup_lock(home):
            config = read_setup_config(home)
            config.setdefault("workspace", {})["profile"] = args.profile_name
            data = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
            backup_file(path)
            atomic_write_bytes(path, data.encode())
        print(f"Profile set to {args.profile_name}")
        return 0
    except (OSError, ValueError, RecursionError) as exc:
        return _config_error(exc)
