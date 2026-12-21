"""CLI lifecycle for Robot Integration onboarding and verification."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

from rosclaw.body.registry import BodyRegistryError
from rosclaw.robot_pack.catalog import RobotPackCatalog, RobotPackNotFoundError
from rosclaw.robot_pack.discovery import discover_realsense_devices
from rosclaw.robot_pack.instance import (
    RobotInstanceError,
    RobotInstanceNotFoundError,
    configure_robot_instance,
    load_robot_instance,
    rebind_robot_instance,
    require_bound_body,
    resolve_adapter_binding,
)
from rosclaw.robot_pack.store import RobotPackStore, RobotPackStoreError
from rosclaw.robot_pack.verification import verify_installed_robot_pack
from rosclaw.robot_pack.verifier import RobotPackVerificationError

_ROBOT_PACK_COMMANDS = frozenset(
    {
        "discover",
        "install",
        "add",
        "configure",
        "rebind",
        "verify",
        "status",
        "list",
        "inspect",
        "validate",
    }
)


def add_robot_pack_subparsers(subparsers: Any) -> None:
    """Add Robot Integration commands to an existing ``robot`` parser."""

    for name, help_text in (
        ("list", "List offline robot profiles"),
        ("inspect", "Inspect a robot profile"),
        ("validate", "Validate robot e-URDF files"),
    ):
        profile = subparsers.add_parser(name, help=help_text, allow_abbrev=False)
        if name != "list":
            profile.add_argument("robot_id")
        profile.add_argument("--json", action="store_true")
        profile.set_defaults(robot_pack_handler=_profile)

    discover = subparsers.add_parser("discover", help="Discover supported physical devices")
    discover.add_argument("--type", choices=["camera"], default="camera")
    discover.add_argument("--backend", choices=["auto", "sdk", "sysfs"], default="auto")
    discover.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    discover.set_defaults(robot_pack_handler=cmd_robot_discover)

    install = subparsers.add_parser("install", help="Install a signed Robot Integration")
    _add_install_arguments(install)
    install.set_defaults(robot_pack_handler=cmd_robot_install)

    add = subparsers.add_parser("add", help="Alias for 'robot install'")
    _add_install_arguments(add)
    add.set_defaults(robot_pack_handler=cmd_robot_add)

    configure = subparsers.add_parser("configure", help="Bind an Integration to a device and Body")
    configure.add_argument("pack", help="Installed Integration ref, name, or alias")
    configure.add_argument("--instance", default=None, help="Stable Body instance id")
    configure.add_argument("--serial", default=None, help="Exact hardware serial")
    configure.add_argument("--model", default=None, help="Exact supported model")
    configure.add_argument("--stable-uri", default=None, help="Offline stable device URI")
    configure.add_argument("--allow-offline", action="store_true")
    configure.add_argument("--force", action="store_true", help=argparse.SUPPRESS)
    configure.add_argument("--switch-active", action="store_true")
    configure.add_argument("--home", default=None, help="ROSCLAW_HOME override")
    configure.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    configure.set_defaults(robot_pack_handler=cmd_robot_configure)

    rebind = subparsers.add_parser("rebind", help="Bind a reviewed Body snapshot after maintenance")
    rebind.add_argument("instance", help="Exact configured instance id")
    rebind.add_argument("--body-snapshot", required=True, help="Reviewed effective_body_hash")
    rebind.add_argument("--home", default=None, help="ROSCLAW_HOME override")
    rebind.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    rebind.set_defaults(robot_pack_handler=cmd_robot_rebind)

    verify = subparsers.add_parser("verify", help="Verify Integration contracts or hardware")
    verify.add_argument("target", help="Installed Integration or configured instance id")
    verify.add_argument("--stage", choices=["contract", "read-only"], default="contract")
    verify.add_argument(
        "--read-only",
        action="store_const",
        const="read-only",
        dest="stage",
        help="Alias for --stage read-only",
    )
    verify.add_argument("--instance", default=None, help="Configured instance id")
    verify.add_argument("--receipt", default=None, help="Canonical rosclawd receipt JSON")
    verify.add_argument("--output", default=None, help="Evidence report output path")
    verify.add_argument("--home", default=None, help="ROSCLAW_HOME override")
    verify.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    verify.set_defaults(robot_pack_handler=cmd_robot_verify)

    status = subparsers.add_parser("status", help="Show Robot Integration readiness")
    status.add_argument("target", help="Installed Integration or configured instance id")
    status.add_argument("--home", default=None, help="ROSCLAW_HOME override")
    status.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    status.set_defaults(robot_pack_handler=cmd_robot_status)


def _add_install_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("source", help="Integration ref, alias, manifest, or local directory")
    parser.add_argument("--home", default=None, help="ROSCLAW_HOME override")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace the same locked Integration version",
    )
    parser.add_argument(
        "--install-adapter",
        action="store_true",
        help="Install the Integration's hardware MCP at its locked git revision",
    )
    parser.add_argument(
        "--adapter-python", default=None, help="Python for the isolated MCP adapter"
    )
    parser.add_argument("--no-install-adapter-deps", action="store_true")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")


def dispatch_robot_pack_argv(argv: list[str]) -> int | None:
    """Handle robot commands without importing the legacy CLI."""

    if len(argv) < 2 or argv[0] != "robot" or argv[1] not in _ROBOT_PACK_COMMANDS:
        return None
    parser = argparse.ArgumentParser(prog="rosclaw")
    robot = parser.add_subparsers(dest="command").add_parser("robot")
    subparsers = robot.add_subparsers(dest="robot_command")
    add_robot_pack_subparsers(subparsers)
    args = parser.parse_args(argv)
    return dispatch_robot_pack_command(args)


def dispatch_robot_pack_command(args: argparse.Namespace) -> int:
    handler = getattr(args, "robot_pack_handler", None)
    if not callable(handler):
        return 1
    return int(handler(args))


def cmd_robot_discover(args: argparse.Namespace) -> int:
    try:
        entry = RobotPackCatalog().resolve("realsense")
        report = discover_realsense_devices(entry.manifest, backend=args.backend)
    except Exception as exc:  # noqa: BLE001 - hardware discovery boundary
        return _print_error(args, "DISCOVERY_FAILED", str(exc))
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print("ROSClaw Device Discovery")
        print(f"Integration: {entry.manifest.canonical_ref}")
        print(f"Backends: {', '.join(report.attempted_backends) or 'none'}")
        if not report.devices:
            print("Devices: 0")
        for device in report.devices:
            completeness = "complete" if device.identity_complete else "partial"
            print(
                f"- {device.model} serial={device.serial or 'unknown'} "
                f"usb={device.usb_speed} backend={device.backend} identity={completeness}"
            )
            print(f"  vid:pid={device.vendor_id}:{device.product_id} uri={device.stable_uri}")
            print(f"  firmware={device.firmware} stream_profiles={len(device.stream_profiles)}")
        for warning in report.warnings:
            print(f"WARN: {warning}")
        for error in report.errors:
            print(f"FAIL: {error}")
    return 0 if report.ok else 2


def cmd_robot_add(args: argparse.Namespace) -> int:
    try:
        store = RobotPackStore(args.home)
        record = store.install(args.source, force=args.force)
        from rosclaw.robot_pack.schema import RobotPackManifest

        manifest = RobotPackManifest.from_path(Path(record.path) / "robot-pack.yaml")
    except (RobotPackNotFoundError, RobotPackStoreError, ValueError) as exc:
        return _print_error(args, "ROBOT_PACK_INSTALL_FAILED", str(exc))
    adapter_result: dict[str, Any] | None = None
    adapter_error: str | None = None
    if args.install_adapter:
        component = manifest.component(manifest.adapter.component_id)
        try:
            from rosclaw.mcp.onboarding.source_installer import install_from_git

            installed = install_from_git(
                component.ref,
                server_name=manifest.adapter.component_id,
                home=store.home,
                python=args.adapter_python,
                no_install_deps=args.no_install_adapter_deps,
                revision=component.version,
            )
            adapter_result = installed.to_dict()
            if not installed.success or installed.commit != component.version:
                adapter_error = "; ".join(installed.errors) or (
                    f"adapter commit {installed.commit!r} does not match {component.version!r}"
                )
        except Exception as exc:  # noqa: BLE001 - git/native dependency boundary
            adapter_error = str(exc)
    adapter_status = _installed_adapter_status(manifest, store.home)
    if args.install_adapter and adapter_error is None and adapter_status != "installed":
        adapter_error = f"Adapter binding could not be verified ({adapter_status})"
    body_profiles = [variant.body_profile for variant in manifest.device.variants]
    real_actuation = "forbidden" if manifest.safety.actuation == "forbidden" else "locked"
    payload = {
        "ok": adapter_error is None,
        "kind": "RobotIntegration",
        "internal_kind": "RobotPack",
        "status": "installed" if adapter_error is None else "pack_installed_adapter_failed",
        "pack_installed": True,
        "pack_ref": record.ref,
        "manifest_digest": record.manifest_digest,
        "signature_status": record.signature_status,
        "trusted": record.trusted,
        "support_tier": record.support_tier,
        "install_path": record.path,
        "body_profiles": body_profiles,
        "transport_adapter": {
            "component_id": manifest.adapter.component_id,
            "locked_revision": manifest.component(manifest.adapter.component_id).version,
            "status": adapter_status,
            "install_result": adapter_result,
            "error": adapter_error,
        },
        "calibration": "factory-device-calibration",
        "verification_stages": [stage.id for stage in manifest.verification],
        "real_actuation": real_actuation,
        "agent_blackbox": "not_verified",
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print("Robot Integration installed")
        print(f"Integration: {record.ref}")
        print(f"Signature: {record.signature_status} (trusted={str(record.trusted).lower()})")
        print(f"Support tier: {record.support_tier}")
        print(f"Body profiles: {', '.join(body_profiles)}")
        print(f"Transport adapter: {adapter_status} ({manifest.adapter.component_id})")
        print("Calibration: factory device calibration")
        print("Read-only verification: available")
        print(f"Real actuation: {real_actuation}")
        print("Agent black-box: not verified")
        print(f"Next: rosclaw robot configure {manifest.pack.name}")
    if adapter_error:
        if args.json:
            return 2
        print(f"[ROSClaw] ADAPTER_INSTALL_FAILED: {adapter_error}", file=sys.stderr)
        return 2
    return 0


def cmd_robot_install(args: argparse.Namespace) -> int:
    """Install an Integration, falling back to the legacy e-URDF registry."""

    source = str(args.source)
    try:
        RobotPackCatalog().resolve(source)
    except RobotPackVerificationError as exc:
        return _print_error(args, "ROBOT_PACK_INSTALL_FAILED", str(exc))
    except RobotPackNotFoundError:
        candidate = Path(source).expanduser()
        if candidate.exists() or "/" in source or source.startswith("rosclaw:"):
            return cmd_robot_add(args)
        from rosclaw.runtime import RobotRegistry

        registry = RobotRegistry()
        try:
            profile = registry.install(source)
        except FileNotFoundError as exc:
            if getattr(args, "json", False):
                return _print_error(args, "ROBOT_INTEGRATION_NOT_FOUND", str(exc))
            print(f"[ROSClaw] Installation failed: {exc}")
            available = registry.list_available()
            if available:
                print(f"[ROSClaw] Available robots: {', '.join(available)}")
            return 1
        except Exception as exc:  # noqa: BLE001 - legacy registry boundary
            return _print_error(args, "ROBOT_INTEGRATION_NOT_FOUND", str(exc))
        payload = {
            "ok": True,
            "kind": "BodyProfile",
            "legacy": True,
            "robot_id": profile.robot_id,
            "name": profile.name,
        }
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(f"Legacy Body profile installed: {profile.name} ({profile.robot_id})")
        return 0
    return cmd_robot_add(args)


def cmd_robot_configure(args: argparse.Namespace) -> int:
    try:
        config, path = configure_robot_instance(
            args.pack,
            home=args.home,
            instance_id=args.instance,
            serial=args.serial,
            model=args.model,
            stable_uri=args.stable_uri,
            allow_offline=args.allow_offline,
            force=args.force,
            switch_active=args.switch_active,
        )
    except (RobotInstanceError, RobotPackStoreError, BodyRegistryError, OSError) as exc:
        return _print_error(args, "ROBOT_PACK_CONFIGURE_FAILED", str(exc))
    payload = {"ok": True, "config_path": str(path), "instance": config.model_dump(mode="json")}
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print("Robot Integration configured")
        print(f"Instance: {config.instance_id}")
        print(f"Integration: {config.pack.ref}")
        print(f"Device: {config.device.model} serial={config.device.serial}")
        print(f"Stable URI: {config.device.stable_uri}")
        print(f"Body snapshot: {config.body_snapshot_hash}")
        print(f"Adapter: {config.adapter.status}")
        if config.device.offline_configured:
            print("WARN: offline binding is not hardware verification")
        print(
            f"Next: rosclaw robot verify {config.instance_id} --stage read-only --receipt RECEIPT.json"
        )
    return 0


def cmd_robot_rebind(args: argparse.Namespace) -> int:
    try:
        config, previous = rebind_robot_instance(args.instance, args.body_snapshot, home=args.home)
    except (RobotInstanceError, RobotPackStoreError, OSError) as exc:
        return _print_error(args, "ROBOT_PACK_REBIND_FAILED", str(exc))
    payload = {
        "ok": True,
        "changed": previous != config.body_snapshot_hash,
        "previous_body_snapshot_hash": previous,
        "instance": config.model_dump(mode="json"),
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"Body binding for {config.instance_id}: {previous} -> {config.body_snapshot_hash}")
        print("Verify the device and restart rosclawd before requesting new approvals.")
    return 0


def cmd_robot_verify(args: argparse.Namespace) -> int:
    try:
        report = verify_installed_robot_pack(
            args.target,
            stage=args.stage,
            instance_id=args.instance,
            home=args.home,
            receipt_path=args.receipt,
            output_path=args.output,
        )
    except (RobotPackStoreError, RobotInstanceError, ValueError) as exc:
        return _print_error(args, "ROBOT_PACK_VERIFY_FAILED", str(exc))
    payload = report.to_dict()
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"Robot Integration verification: {'PASS' if report.passed else 'FAIL'}")
        print(f"Evidence ID: {report.evidence_id}")
        print(f"Integration: {report.pack_ref}")
        print(f"Stage: {report.stage}")
        print(f"Support tier: {report.support_tier}")
        if report.observed_candidate_tier:
            print(f"Observed candidate: {report.observed_candidate_tier}")
        for check in report.checks:
            print(f"[{check.status.upper()}] {check.id}: {check.message}")
        for blocker in report.promotion_blockers:
            print(f"BLOCKER: {blocker}")
        print(f"Evidence report: {report.report_path}")
    return 0 if report.passed else 3


def cmd_robot_status(args: argparse.Namespace) -> int:
    store = RobotPackStore(args.home)
    instance = None
    instance_path = None
    try:
        with contextlib.suppress(RobotInstanceNotFoundError):
            instance, instance_path = load_robot_instance(args.target, home=args.home)
        record, manifest = store.resolve_installed(instance.pack.ref if instance else args.target)
        if instance is not None:
            require_bound_body(store.home, instance, manifest, record.manifest_digest)
    except RobotInstanceError as exc:
        return _print_error(args, "ROBOT_PACK_BINDING_INVALID", str(exc))
    except RobotPackStoreError as exc:
        return _print_error(args, "ROBOT_INTEGRATION_NOT_FOUND", str(exc))
    adapter = resolve_adapter_binding(manifest, store.home)
    payload = {
        "ok": True,
        "kind": "RobotIntegration",
        "internal_kind": "RobotPack",
        "name": manifest.pack.name,
        "ref": record.ref,
        "version": record.version,
        "trusted": record.trusted,
        "signature_status": record.signature_status,
        "support_tier": record.support_tier,
        "latest_verification_id": record.latest_verification_id,
        "capabilities": [capability.id for capability in manifest.capabilities],
        "adapter": adapter.model_dump(mode="json"),
        "configured": instance is not None,
        "instance": instance.model_dump(mode="json") if instance is not None else None,
        "instance_path": str(instance_path) if instance_path is not None else None,
        "readiness": {
            "contract_verified": record.support_tier != "H0_INDEXED",
            "hardware_read_verified": record.support_tier
            in {
                "H3_HARDWARE_READ_VERIFIED",
                "H4_HARDWARE_ACTUATION_VERIFIED",
                "H5_AGENT_BLACKBOX_VERIFIED",
                "H6_REFERENCE_SUPPORTED",
            },
            "adapter_installed": adapter.status == "installed",
        },
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"Robot Integration: {record.ref}")
        print(f"Trust: {record.signature_status} (trusted={str(record.trusted).lower()})")
        print(f"Support tier: {record.support_tier}")
        print(f"Configured: {str(instance is not None).lower()}")
        print(f"Adapter: {adapter.status} ({adapter.component_id})")
        print(f"Capabilities: {', '.join(payload['capabilities'])}")
    return 0


def _print_error(args: argparse.Namespace, code: str, message: str) -> int:
    payload = {"ok": False, "error": {"code": code, "message": message}}
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"[ROSClaw] {code}: {message}", file=sys.stderr)
    return 2


def _installed_adapter_status(manifest: Any, home: Path) -> str:
    from rosclaw.robot_pack.instance import resolve_adapter_binding

    return resolve_adapter_binding(manifest, home).status


__all__ = [
    "add_robot_pack_subparsers",
    "dispatch_robot_pack_argv",
    "dispatch_robot_pack_command",
    "cmd_robot_status",
]


def _profile(args: argparse.Namespace) -> int:
    """Read static models. Profile availability does not imply a connected device."""
    import yaml

    from rosclaw.runtime import RobotRegistry

    registry = RobotRegistry()
    if args.robot_command == "list":
        names: dict[str, list[str]] = {}
        for entry in registry.list_available():
            canonical = registry.canonical_id(entry)
            aliases = names.setdefault(canonical, [])
            if canonical != entry:
                aliases.append(entry)
        if args.json:
            print(
                json.dumps(
                    {
                        "profiles": [
                            {"robot_id": key, "aliases": names[key]} for key in sorted(names)
                        ]
                    }
                )
            )
        else:
            print(f"Robot Registry ({len(names)} offline profiles)")
            for key in sorted(names):
                suffix = f" ({', '.join(names[key])})" if names[key] else ""
                print(f"  {key}{suffix}")
        return 0
    robot_id = args.robot_id
    if args.robot_command == "validate":
        result = registry.validate(robot_id)
        if args.json:
            print(json.dumps(result))
            return 0 if result["valid"] else 1
        return _print_validation(robot_id, result)
    try:
        profile = registry.inspect(robot_id)
        encoded = json.dumps(profile, allow_nan=False)
    except (
        FileNotFoundError,
        OSError,
        TypeError,
        ValueError,
        AttributeError,
        KeyError,
        yaml.YAMLError,
    ) as exc:
        code = "PROFILE_NOT_FOUND" if isinstance(exc, FileNotFoundError) else "INVALID_PROFILE"
        print(
            json.dumps({"error": code, "robot_id": robot_id}) if args.json else f"{code} {robot_id}"
        )
        return 1
    if args.json:
        print(encoded)
        return 0
    _print_profile(profile)
    return 0


def _print_profile(profile: dict[str, Any]) -> None:
    emb = profile["embodiment"]
    safety = profile["safety"]
    cap = profile["capability"]
    sim = profile["simulation"]
    sem = profile["semantic"]

    print("=" * 60)
    print(f"Robot Profile: {profile['name']} ({profile['robot_id']})")
    print("=" * 60)
    print(f"Vendor:      {profile['vendor']}")
    print(f"Version:     {profile['version']}")
    print(f"Description: {profile['description'].strip()}")
    print()
    print(f"DOF:         {emb['dof']}")
    print(f"Links:       {len(emb['links'])}")
    for link in emb["links"]:
        print(f"  • {link['name']} ({link.get('type', 'link')}, mass={link.get('mass', 0)}kg)")
    print()
    print(f"Joints:      {len(emb['joints'])}")
    for joint in emb["joints"]:
        lim = joint.get("limits", {})
        lim_str = f"[{lim.get('lower', 0):.2f}, {lim.get('upper', 0):.2f}]" if lim else "[-, -]"
        print(f"  • {joint['name']} ({joint['type']}) limits={lim_str}")
    print()
    print(f"Sensors:     {len(emb['sensors'])}")
    for sensor in emb["sensors"]:
        print(f"  • {sensor['name']} ({sensor['type']}) on {sensor.get('parent_link', 'N/A')}")
    print()
    print(f"Actuators:   {len(emb['actuators'])}")
    for act in emb["actuators"]:
        modes = ", ".join(act.get("control_mode", []))
        print(f"  • {act['name']} ({act['type']}) joint={act.get('joint', 'N/A')} modes=[{modes}]")
    print()
    print("Safety Limits:")
    print(f"  Safety Level: {safety['safety_level']}")
    if safety.get("pfl"):
        print(f"  PFL max TCP force: {safety['pfl'].get('max_tcp_force', 'N/A')} N")
    if safety.get("workspace_boundaries"):
        print(f"  Workspace: {safety['workspace_boundaries'].get('type', 'N/A')}")
    print()
    print("Capabilities:")
    for capability in cap.get("capabilities", []):
        category = capability.get("category", capability.get("provider", "skill").split(".")[0])
        print(f"  • {capability['name']} ({category}) — {capability.get('description', '')}")
    print()
    print("Simulation Backends:")
    for backend_name, backend_cfg in sim.get("backends", {}).items():
        print(f"  • {backend_name}: {backend_cfg.get('model_file', 'N/A')}")
    print()
    print("Semantic Tags:")
    print(f"  {', '.join(sem.get('semantic_tags', []))}")
    print("=" * 60)


def _print_validation(robot_id: str, result: dict[str, Any]) -> int:
    print(f"Validation Result: {robot_id}")
    print("=" * 50)
    print(f"Valid: {'✅ YES' if result['valid'] else '❌ NO'}")
    print()

    if result["files_found"]:
        print(f"Files found ({len(result['files_found'])}):")
        for f in result["files_found"]:
            print(f"  ✅ {f}")

    if result["files_missing"]:
        print(f"\nFiles missing ({len(result['files_missing'])}):")
        for f in result["files_missing"]:
            print(f"  ❌ {f}")

    if result["warnings"]:
        print(f"\nWarnings ({len(result['warnings'])}):")
        for w in result["warnings"]:
            print(f"  ⚠️  {w}")

    if result["errors"]:
        print(f"\nErrors ({len(result['errors'])}):")
        for e in result["errors"]:
            print(f"  🚫 {e}")

    print("=" * 50)
    return 0 if result["valid"] else 1
