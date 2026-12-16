"""Xuanchuang (玄创) daemon executor tests — contract-first, honest evidence.

Mirrors the LIMO executor test style: dispatch is injected via request_fn;
no real platform is contacted.  Key invariants under test:
- forged/missing authorization is rejected before any dispatch;
- contract drift fails closed before dispatch;
- transport failure yields FAILED with outcome_unknown (never fake success);
- dispatch ack alone never exceeds DRIVER_CONFIRMED;
- readbacks that succeed yield at most PHYSICALLY_OBSERVED (no independent
  observer exists on this platform);
- SHADOW previews never dispatch.
"""

from __future__ import annotations

import json

import pytest

from rosclaw.kernel import (
    ActionEnvelope,
    ActionState,
    AuthorizationContext,
    EvidenceLevel,
    ExecutionMode,
)
from rosclaw.robot_pack.instance import RobotInstanceConfig
from rosclaw.robot_pack.runtime_loader import (
    _DAEMON_EXECUTOR_CONTRACTS,
)
from rosclaw.robot_pack.xuanchuang import (
    XuanchuangCaptureImageExecutor,
    XuanchuangEmergencyStopExecutor,
    XuanchuangEmergencyStopShadowExecutor,
    XuanchuangNavigatePresetExecutor,
    XuanchuangNavigatePresetShadowExecutor,
    XuanchuangReturnHomeExecutor,
    XuanchuangStatusExecutor,
    _default_request_fn,
)


@pytest.fixture(autouse=True)
def synthetic_routes(monkeypatch):
    monkeypatch.setenv(
        "ROSCLAW_XUANCHUANG_ROUTES",
        json.dumps(
            {
                "serial": "ROBOT-001",
                "points": ["DEMO-14"],
                "status": "/mock/{serial}/status",
                "capture": "/mock/{serial}/{camera}/snapshot",
                "stop": "/mock/{serial}/stop",
                "home": "/mock/{serial}/home",
                "navigate": "/presets/{point}/start",
            }
        ),
    )


def _instance() -> RobotInstanceConfig:
    return RobotInstanceConfig(
        schema_version="rosclaw.robot_instance.v1",
        instance_id="xuanchuang-r01",
        configured_at="2026-10-11T00:00:00Z",
        pack={
            "ref": "rosclaw://robot_pack/ros-claw/xuanchuang-inspection@0.1.0",
            "manifest_digest": "sha256:" + "0" * 64,
            "signature_status": "valid",
        },
        device={
            "type": "mobile_base",
            "vendor_id": "0000",
            "product_id": "0000",
            "model": "Xuanchuang Inspection",
            "serial": "ROBOT-001",
            "firmware_at_configure": "unknown",
            "usb_speed_at_configure": "unknown",
            "stable_uri": "device://xuanchuang/inspection/ROBOT-001",
            "discovery_backend": "manual",
        },
        body_profile="xuanchuang",
        body_snapshot_hash="ab" * 32,
        capabilities=[
            "xuanchuang.get_status",
            "xuanchuang.capture_image",
            "xuanchuang.navigate_preset_point",
            "xuanchuang.emergency_stop",
            "xuanchuang.return_home",
        ],
        adapter={
            "component_id": "inspection-adapter",
            "server_name": "inspection-adapter",
            "status": "installed",
        },
        safety={"agent_southbound_access": "daemon_only"},
    )


def _action(capability: str, *, approved: bool = True, **arguments) -> ActionEnvelope:
    scopes = [capability] if approved else []
    return ActionEnvelope(
        action_id="action-xc-test",
        actor_id="test-agent",
        agent_framework="pytest",
        session_id="session-xc",
        body_id="xuanchuang-r01",
        body_snapshot_hash="ab" * 32,
        capability_id=capability,
        arguments=arguments,
        execution_mode=ExecutionMode.REAL,
        authorization=AuthorizationContext(
            principal_id="operator",
            approved=approved,
            approval_id="approval-1" if approved else None,
            scopes=scopes,
        ),
    )


class FakePlatform:
    """Recorded fake of the Xuanchuang platform REST API."""

    def __init__(self, routes: dict | None = None, boom: bool = False):
        self.routes = routes or {}
        self.boom = boom
        self.calls: list[tuple[str, str, dict | None]] = []

    def __call__(self, method, path, params, timeout):
        self.calls.append((method, path, params))
        if self.boom:
            raise ConnectionError("platform unreachable")
        for key, value in self.routes.items():
            if key in path:
                return 200, value
        return 404, {"error": "not_found"}


# ---------- whitelist / loader contract ----------


def test_xuanchuang_capabilities_registered_in_daemon_contracts() -> None:
    expected = {
        "xuanchuang.get_status": ("read_only", {"REAL"}),
        "xuanchuang.capture_image": ("read_only", {"REAL"}),
        "xuanchuang.navigate_preset_point": ("actuation", {"SHADOW", "REAL"}),
        "xuanchuang.emergency_stop": ("actuation", {"SHADOW", "REAL"}),
        "xuanchuang.return_home": ("actuation", {"SHADOW", "REAL"}),
    }
    for cap_id, (safety, modes) in expected.items():
        assert cap_id in _DAEMON_EXECUTOR_CONTRACTS
        got_safety, got_modes = _DAEMON_EXECUTOR_CONTRACTS[cap_id]
        assert got_safety == safety
        assert set(got_modes) == modes


# ---------- read-only: status ----------


def test_status_executor_observes_simulated_status() -> None:
    platform = FakePlatform({"/status": {"battery": 87, "x": 1.0}})
    ex = XuanchuangStatusExecutor(_instance(), request_fn=platform)
    result = ex(_action("xuanchuang.get_status", schema_version="xuanchuang.status.v1"))
    assert result.final_state is ActionState.COMPLETED
    assert result.evidence_level is EvidenceLevel.PHYSICALLY_OBSERVED
    assert result.observations[0]["status"]["battery"] == 87
    # 只读也必须带授权上下文（daemon-authored）
    assert platform.calls


def test_status_executor_rejects_without_authorization() -> None:
    platform = FakePlatform({"/status": {"battery": 87}})
    ex = XuanchuangStatusExecutor(_instance(), request_fn=platform)
    result = ex(
        _action("xuanchuang.get_status", approved=False, schema_version="xuanchuang.status.v1")
    )
    assert result.final_state is ActionState.FAILED
    assert result.errors[0]["code"] == "XUANCHUANG_AUTHORIZATION_REQUIRED"
    assert platform.calls == []  # 未授权 = 零派发


# ---------- read-only: capture ----------


def test_capture_image_success_and_missing_reference() -> None:
    ok_platform = FakePlatform({"/snapshot": {"image_url": "/files/a.jpg"}})
    ex = XuanchuangCaptureImageExecutor(_instance(), request_fn=ok_platform)
    action = _action(
        "xuanchuang.capture_image", schema_version="xuanchuang.capture.v1", camera="visible"
    )
    assert ex(action).final_state is ActionState.COMPLETED

    bad_platform = FakePlatform({"/snapshot": {"unexpected": True}})
    ex2 = XuanchuangCaptureImageExecutor(_instance(), request_fn=bad_platform)
    result = ex2(action)
    assert result.final_state is ActionState.FAILED
    assert "image reference" in result.errors[0]["message"]


# ---------- actuation: navigation ----------


def _nav_action(**overrides) -> ActionEnvelope:
    args = {
        "schema_version": "xuanchuang.navigation.v1",
        "point_id": "DEMO-14",
        "goal_tolerance": {"xy_m": 0.5},
        "expected_effect": {"kind": "navigate_preset_point", "stop_required": True},
    }
    args.update(overrides)
    return _action("xuanchuang.navigate_preset_point", **args)


def test_navigation_dispatch_ack_is_driver_confirmed_not_task_verified() -> None:
    platform = FakePlatform(
        {
            "/presets/": {"success": True},
            "/status": {"x": 9.0, "y": 0.5},
        }
    )
    ex = XuanchuangNavigatePresetExecutor(_instance(), request_fn=platform)
    result = ex(_nav_action())
    assert result.final_state is ActionState.COMPLETED
    # 平台无进度/结果接口：派发确认最高 DRIVER_CONFIRMED，不得声称已到达
    assert result.evidence_level is EvidenceLevel.DRIVER_CONFIRMED
    assert result.observations[0]["goal_reached_observed"] is False
    assert result.dispatch_result["progress_source"] == "POSE_POLLING_DEGRADED"
    assert platform.calls[0] == ("POST", "/presets/DEMO-14/start", None)


def test_navigation_http_200_business_error_is_not_accepted() -> None:
    platform = FakePlatform({"/presets/": {"code": 500, "message": "robot busy"}})
    ex = XuanchuangNavigatePresetExecutor(_instance(), request_fn=platform)
    result = ex(_nav_action())
    assert result.final_state is ActionState.FAILED
    assert result.dispatch_result["accepted"] is False
    assert len(platform.calls) == 1


def test_default_request_uses_platform_api_key_header(monkeypatch) -> None:
    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, _limit):
            return b'{"code":200,"data":{}}'

    def urlopen(self, request, timeout):
        assert request.get_header("X-api-key") == "test-key"
        assert request.get_header("Authorization") is None
        assert request.full_url.endswith("/api/presets/DEMO-14/start")
        assert request.data is None
        assert timeout == 3
        return Response()

    monkeypatch.setattr("urllib.request.OpenerDirector.open", urlopen)
    call = _default_request_fn("http://platform/api", "test-key")
    assert call("POST", "/presets/DEMO-14/start", None, 3)[0] == 200


def test_navigation_rejects_contract_drift_before_dispatch() -> None:
    platform = FakePlatform({"/presets/": {"success": True}})
    ex = XuanchuangNavigatePresetExecutor(_instance(), request_fn=platform)
    result = ex(_nav_action(goal_tolerance={"xy_m": 9.9}))  # 超出 daemon 上限
    assert result.final_state is ActionState.FAILED
    assert result.errors[0]["code"] == "XUANCHUANG_NAVIGATION_CONTRACT_INVALID"
    assert platform.calls == []  # fail closed：契约不过 = 零派发


def test_navigation_platform_rejection_is_honest_failure() -> None:
    platform = FakePlatform({"/presets/": {"success": False, "message": "robot busy"}})
    ex = XuanchuangNavigatePresetExecutor(_instance(), request_fn=platform)
    result = ex(_nav_action())
    assert result.final_state is ActionState.FAILED
    assert not result.dispatch_result["accepted"]


def test_navigation_transport_failure_is_unknown_not_success() -> None:
    platform = FakePlatform(boom=True)
    ex = XuanchuangNavigatePresetExecutor(_instance(), request_fn=platform)
    result = ex(_nav_action())
    assert result.final_state is ActionState.FAILED
    assert result.evidence_level is EvidenceLevel.REQUESTED
    assert result.dispatch_result["outcome_unknown"] is True
    assert result.errors[0]["code"] == "XUANCHUANG_NAVIGATION_DISPATCH_UNKNOWN"


def test_navigation_body_mismatch_rejected() -> None:
    platform = FakePlatform({"/presets/": {"success": True}})
    ex = XuanchuangNavigatePresetExecutor(_instance(), request_fn=platform)
    action = _nav_action()
    action.body_id = "someone-else"
    result = ex(action)
    assert result.errors[0]["code"] == "XUANCHUANG_BODY_MISMATCH"
    assert platform.calls == []


# ---------- actuation: estop / gohome ----------


def test_estop_ack_is_driver_confirmed_and_physical_not_claimed() -> None:
    platform = FakePlatform({"/stop": {"success": True}})
    ex = XuanchuangEmergencyStopExecutor(_instance(), request_fn=platform)
    result = ex(
        _action(
            "xuanchuang.emergency_stop", schema_version="xuanchuang.estop.v1", reason="test halt"
        )
    )
    assert result.final_state is ActionState.COMPLETED
    assert result.evidence_level is EvidenceLevel.DRIVER_CONFIRMED
    assert result.observations[0]["physical_stop_observed"] is False


def test_return_home_ack_honest_about_arrival() -> None:
    platform = FakePlatform(
        {
            "/home": {"success": True},
            "/status": {"x": 0.1, "y": 0.0},
        }
    )
    ex = XuanchuangReturnHomeExecutor(_instance(), request_fn=platform)
    result = ex(_action("xuanchuang.return_home", schema_version="xuanchuang.gohome.v1"))
    assert result.final_state is ActionState.COMPLETED
    assert result.observations[0]["arrival_observed"] is False
    assert result.observations[0]["pose_readback"] is not None


# ---------- SHADOW: never dispatch ----------


def test_shadow_executors_validate_without_dispatch() -> None:
    def forbidden(*_args, **_kwargs):
        pytest.fail("SHADOW executor must not dispatch to the platform")

    for shadow_cls, action in (
        (XuanchuangNavigatePresetShadowExecutor, _nav_action()),
        (
            XuanchuangEmergencyStopShadowExecutor,
            _action(
                "xuanchuang.emergency_stop", schema_version="xuanchuang.estop.v1", reason="shadow"
            ),
        ),
    ):
        action.execution_mode = ExecutionMode.SHADOW
        action.authorization = AuthorizationContext()
        ex = shadow_cls(_instance(), request_fn=forbidden)
        result = ex(action)
        assert result.final_state is ActionState.COMPLETED
        assert result.dispatch_result["hardware_dispatched"] is False
        assert result.evidence_level is EvidenceLevel.SYNTHETIC


@pytest.mark.parametrize("point", ["OTHER", "../other", "bad/segment"])
def test_unbound_points_do_not_dispatch(point):
    platform = FakePlatform()
    ex = XuanchuangNavigatePresetExecutor(_instance(), request_fn=platform)
    assert ex(_nav_action(point_id=point)).final_state is ActionState.FAILED
    assert not platform.calls


def test_shadow_action_never_reaches_real_executor():
    action = _nav_action()
    action.execution_mode = ExecutionMode.SHADOW
    platform = FakePlatform()
    result = XuanchuangNavigatePresetExecutor(_instance(), request_fn=platform)(action)
    assert result.final_state is ActionState.FAILED
    assert not platform.calls


def test_serial_is_checked_before_dispatch(monkeypatch):
    monkeypatch.setenv("ROSCLAW_XUANCHUANG_ROUTES", '{"serial":"OTHER"}')
    platform = FakePlatform()
    result = XuanchuangNavigatePresetExecutor(_instance(), request_fn=platform)(_nav_action())
    assert result.errors[0]["code"] == "XUANCHUANG_BINDING_INVALID"
    assert not platform.calls


def test_missing_platform_reply_requires_reconciliation():
    calls = []

    def no_reply(method, path, params, timeout):
        calls.append(path)
        return 504, {}

    result = XuanchuangNavigatePresetExecutor(_instance(), request_fn=no_reply)(_nav_action())
    assert result.dispatch_result["outcome_unknown"]
    assert len(calls) == 1
