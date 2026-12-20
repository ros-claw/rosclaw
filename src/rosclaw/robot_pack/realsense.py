"""Daemon adapter for the signed D400 Pack's single aligned frame capability."""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rosclaw.adapter_registry import install_lock
from rosclaw.robot_pack.discovery import match_device_variant
from rosclaw.robot_pack.instance import (
    RobotInstanceConfig,
    load_robot_instance,
    require_bound_body,
    resolve_adapter_binding,
)
from rosclaw.robot_pack.schema import RobotPackManifest
from rosclaw.robot_pack.store import RobotPackStore
from rosclaw.utils.files import parse_json_object

if TYPE_CHECKING:
    from rosclaw.kernel.contracts import ActionEnvelope
    from rosclaw.mcp.onboarding.stdio_client import McpServerSession

CAPTURE_TOOLS = frozenset(
    {"list_devices", "start_pipeline", "capture_aligned_rgbd", "stop_pipeline"}
)


def _call(
    session: McpServerSession, name: str, arguments: dict[str, Any], timeout: float
) -> dict[str, Any]:
    raw = session.call(name, arguments, timeout=timeout)
    blocks = raw.get("content")
    if (
        raw.get("isError", False) is not False
        or not isinstance(blocks, list)
        or len(blocks) != 1
        or blocks[0].get("type") != "text"
        or not isinstance(blocks[0].get("text"), str)
    ):
        raise ValueError(f"Invalid {name} response")
    text = blocks[0]["text"]
    if "structuredContent" in raw and raw["structuredContent"] != {"result": text}:
        raise ValueError(f"Conflicting {name} results")
    data = parse_json_object(text)
    if (
        "error" in data
        or data.get("success", True) is not True
        or data.get("status", "success") != "success"
        or data.get("serial", arguments.get("serial")) != arguments.get("serial")
    ):
        raise ValueError(f"Invalid or failed {name} result")
    return data


def _select_device(
    inventory: dict[str, Any], instance: RobotInstanceConfig, manifest: RobotPackManifest
) -> dict[str, Any]:
    devices = inventory.get("devices")
    if (
        not isinstance(devices, list)
        or type(inventory.get("count")) is not int
        or inventory["count"] != len(devices)
        or not all(isinstance(item, dict) for item in devices)
    ):
        raise ValueError("Invalid RealSense inventory")
    matches = [item for item in devices if item.get("serial") == instance.device.serial]
    if len(matches) != 1:
        raise ValueError("Expected exactly one RealSense with the bound serial")
    device: dict[str, Any] = matches[0]
    model = device.get("name")
    firmware = device.get("firmware_version")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Missing RealSense model")
    variant = match_device_variant(manifest, product_id=instance.device.product_id, model=model)
    if (
        variant is None
        or variant.body_profile != instance.body_profile
        or not isinstance(firmware, str)
        or firmware.strip().casefold() in ("", "unknown", "n/a")
    ):
        raise ValueError("RealSense model or firmware does not match the capture contract")
    return device


def capture(
    instance: RobotInstanceConfig, home: Path, directory: Path, action: ActionEnvelope
) -> dict[str, Any]:
    """Use one verified installation and process. Never reset, switch or retry a device."""
    from rosclaw.mcp.onboarding.stdio_client import McpServerSession

    started = time.monotonic()
    deadline = started + min(120.0, action.verification_policy.timeout_sec)

    def remaining() -> float:
        budget = deadline - time.monotonic()
        if action.deadline_at is not None:
            budget = min(budget, (action.deadline_at - datetime.now(UTC)).total_seconds())
        if budget <= 0:
            raise TimeoutError("RealSense capture deadline reached")
        return budget

    name = instance.adapter.server_name
    if not name or instance.adapter.status != "installed":
        raise ValueError("No installed RealSense adapter bound to this instance")
    record, manifest = RobotPackStore(home).resolve_installed(instance.pack.ref)
    if (
        manifest.discovery.backend != "realsense"
        or manifest.safety.perception_only is not True
        or manifest.safety.actuation != "forbidden"
        or load_robot_instance(instance.instance_id, home=home)[0] != instance
    ):
        raise ValueError("RealSense instance changed")
    require_bound_body(home, instance, manifest, record.manifest_digest)
    serial = {"serial": instance.device.serial}
    paths = {key: str(directory / f"{key}.png") for key in ("color", "depth")}
    # Hold publication until the same process has stopped its own pipeline.
    with install_lock(home, read=True):
        if resolve_adapter_binding(manifest, home) != instance.adapter:
            raise ValueError("RealSense adapter no longer matches the signed Pack")
        with McpServerSession(name, home=home, start_timeout=min(15.0, remaining())) as session:
            tools = {tool["name"] for tool in session.list_tools(timeout=remaining())}
            if not tools >= CAPTURE_TOOLS:
                raise ValueError(f"Missing RealSense tools: {sorted(CAPTURE_TOOLS - tools)}")
            inventory = _call(session, "list_devices", {}, remaining())
            device = _select_device(inventory, instance, manifest)
            timeout = remaining()
            try:
                pipeline = _call(session, "start_pipeline", serial, timeout)
                scale = pipeline.get("depth_scale")
                if (
                    pipeline.get("serial") != serial["serial"]
                    or pipeline.get("streams") not in (["depth", "color"], ["color", "depth"])
                    or pipeline.get("reset_done") is not False
                    or pipeline.get("reset_before_start") is not False
                    or not isinstance(scale, (int, float))
                    or isinstance(scale, bool)
                    or not math.isfinite(scale)
                    or scale <= 0
                ):
                    raise ValueError("Invalid RealSense pipeline identity or configuration")
                result = _call(
                    session,
                    "capture_aligned_rgbd",
                    {**serial, "color_path": paths["color"], "depth_path": paths["depth"]},
                    remaining(),
                )
                completed = datetime.now(UTC).isoformat().replace("+00:00", "Z")
                if (
                    result.get("depth_scale") != scale
                    or isinstance(result.get("depth_scale"), bool)
                    or pipeline.get("resolution") != f"{result.get('width')}x{result.get('height')}"
                    or any(result.get(f"{key}_path") != path for key, path in paths.items())
                ):
                    raise ValueError("RealSense frame does not match the pipeline or destination")
            finally:
                # Also release after a lost start ACK. Cleanup has a separate bounded budget.
                stopped = _call(session, "stop_pipeline", serial, 3.0)
                if stopped.get("serial") != serial["serial"] or stopped.get("stopped") is not True:
                    raise ValueError("RealSense pipeline stop was not confirmed")
            remaining()
    usb_mode = result.get("usb_mode") or result.get("usb_type") or "unknown"
    return {
        "status": "success",
        "timestamp": completed,
        "serial": device["serial"],
        "firmware": device["firmware_version"],
        "server_name": name,
        "tool": "capture_aligned_rgbd",
        "artifacts": paths,
        "mcp_result": result,
        "metrics": {
            "latency_ms": round(1000 * (time.monotonic() - started), 2),
            "usb_mode": usb_mode,
            "degraded": bool(result.get("degraded") or "USB2" in str(usb_mode).upper()),
            "depth_scale": scale,
            "timestamp_source": "host_capture_completed",
        },
    }
