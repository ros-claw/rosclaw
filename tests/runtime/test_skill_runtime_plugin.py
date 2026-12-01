"""Tests for the skill runtime plugin dispatch path (Milestone 7)."""

from __future__ import annotations

import json
from typing import Any

from rosclaw.core.event_bus import EventBus
from rosclaw.runtime.plugin import get_runtime_plugin, runtime_handler
from rosclaw.skill_manager.executor import SkillExecutor
from rosclaw.skill_manager.registry import SkillEntry, SkillRegistry


class _NoBodyResolver:
    """Body resolver that reports no linked body for testing."""

    def is_linked(self) -> bool:
        return False


def _make_executor() -> tuple[SkillExecutor, SkillRegistry, list[dict[str, Any]]]:
    bus = EventBus()
    registry = SkillRegistry(event_bus=bus)
    captured: list[dict[str, Any]] = []
    bus.subscribe(
        "skill.execution.start", lambda e: captured.append({"topic": e.topic, "payload": e.payload})
    )
    bus.subscribe(
        "skill.execution.complete",
        lambda e: captured.append({"topic": e.topic, "payload": e.payload}),
    )
    executor = SkillExecutor(event_bus=bus, registry=registry, body_resolver=_NoBodyResolver())
    return executor, registry, captured


def test_runtime_handler_takes_priority_over_legacy_handler() -> None:
    executor, registry, captured = _make_executor()

    @runtime_handler("runtime_only_skill")
    def _runtime_handler(params: dict[str, Any]) -> dict[str, Any]:
        return {"status": "success", "source": "runtime"}

    entry = SkillEntry(
        name="runtime_only_skill",
        description="A skill with no legacy handler",
        skill_type="programmed",
        handler=None,
    )
    registry.register(entry)

    result = executor.execute("runtime_only_skill")
    assert result["status"] == "success"
    assert result["handler_result"]["source"] == "runtime"
    assert any(e["topic"] == "skill.execution.start" for e in captured)
    assert any(e["topic"] == "skill.execution.complete" for e in captured)


def test_legacy_handler_falls_back_when_no_runtime_handler() -> None:
    executor, registry, _ = _make_executor()

    def legacy_handler(params: dict[str, Any]) -> dict[str, Any]:
        return {"status": "success", "source": "legacy"}

    entry = SkillEntry(
        name="legacy_only_skill",
        description="A skill with a legacy handler",
        skill_type="programmed",
        handler=legacy_handler,
    )
    registry.register(entry)

    result = executor.execute("legacy_only_skill")
    assert result["status"] == "success"
    assert result["handler_result"]["source"] == "legacy"


def test_builtin_camera_handlers_are_registered(tmp_path) -> None:
    # The autouse fixture clears the global plugin before each test, so
    # re-import the camera handler module to re-register its decorators.
    import importlib

    from rosclaw.runtime.handlers import camera

    importlib.reload(camera)

    plugin = get_runtime_plugin()
    assert "realsense_capture_rgbd" in plugin.list_handlers()
    assert "scene_risk_scan" in plugin.list_handlers()
    handler = plugin.get_handler("realsense_capture_rgbd")
    assert handler is not None

    # The handler talks to a real ROS2/MCP server; for a unit test we mock the
    # MCP capture result so the test is hermetic and does not require live
    # RealSense hardware.
    color_path = tmp_path / "color.png"
    depth_path = tmp_path / "depth.png"
    color_path.write_bytes(b"\x89PNG\r\n\x1a\n")
    depth_path.write_bytes(b"\x89PNG\r\n\x1a\n")

    import rosclaw.mcp.onboarding.stdio_client as stdio_client

    original_call = stdio_client.call_server_tool
    original_discover = camera._discover_realsense_ros_mcp

    def _fake_call(server_name, tool_name, arguments, home=None, timeout=None):
        return {
            "structuredContent": {
                "result": json.dumps(
                    {
                        "success": True,
                        "color": {
                            "path": str(color_path),
                            "topic": "/camera/d435i/color/image_raw",
                            "width": 424,
                            "height": 240,
                            "encoding": "rgb8",
                        },
                        "depth": {
                            "path": str(depth_path),
                            "topic": "/camera/d435i/depth/image_rect_raw",
                            "width": 424,
                            "height": 240,
                            "encoding": "16UC1",
                        },
                    }
                )
            }
        }

    stdio_client.call_server_tool = _fake_call
    camera._discover_realsense_ros_mcp = lambda home: "realsense-ros-mcp"
    try:
        result = handler({"output_dir": str(tmp_path / "out")})
        assert result["status"] == "success"
        assert "frames" in result
        assert "artifacts" in result
    finally:
        stdio_client.call_server_tool = original_call
        camera._discover_realsense_ros_mcp = original_discover


def test_runtime_handler_failure_is_recorded() -> None:
    executor, registry, _ = _make_executor()

    @runtime_handler("failing_runtime_skill")
    def _failing_handler(params: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("boom")

    registry.register(
        SkillEntry(
            name="failing_runtime_skill",
            description="Fails at runtime",
            skill_type="programmed",
            handler=None,
        )
    )

    result = executor.execute("failing_runtime_skill")
    assert result["status"] == "error"
    assert "boom" in result["error"]
    entry = registry.get("failing_runtime_skill")
    assert entry is not None
    assert entry.execution_count == 1
    assert entry.success_rate == 0.0


def test_navigation_without_backend_is_blocked_in_skill_executor() -> None:
    from rosclaw.runtime.handlers.navigation import _handle_navigate_to

    executor, registry, _ = _make_executor()
    get_runtime_plugin().register("navigate_to", _handle_navigate_to)
    entry = SkillEntry(
        name="navigate_to", description="Generic navigation", skill_type="programmed"
    )
    registry.register(entry)

    result = executor.execute("navigate_to", {"target": "dock"})

    assert result["status"] == "blocked"
    assert result["handler_result"]["reason"] == "NAVIGATION_BACKEND_UNAVAILABLE"
    assert result["handler_result"]["target"] == "dock"
    assert entry.execution_count == 1
    assert entry.success_rate == 0.0
