"""Daemon executors for the Xuanchuang inspection pack.

The deployment binds one robot to the platform routes. Status and camera
readbacks describe observations. Motion responses acknowledge dispatch only.
Do not infer arrival, physical stop or task completion from these receipts.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any, cast
from urllib.parse import urlsplit

from rosclaw.kernel import (
    ActionEnvelope,
    ActionExecutionResult,
    ActionState,
    EvidenceLevel,
    ExecutionMode,
)
from rosclaw.robot_pack.instance import RobotInstanceConfig

PLATFORM_URL_ENV = "ROSCLAW_XUANCHUANG_PLATFORM_URL"
PLATFORM_API_KEY_ENV = "ROSCLAW_XUANCHUANG_PLATFORM_API_KEY"
ROUTES_ENV = "ROSCLAW_XUANCHUANG_ROUTES"
_MAX_RESPONSE_BYTES = 262_144  # 256 KiB, mirrors the worker protocol cap

RequestFn = Callable[[str, str, dict[str, Any] | None, float], tuple[int, dict[str, Any]]]


def _failed_result(code: str, message: str) -> ActionExecutionResult:
    return ActionExecutionResult(
        final_state=ActionState.FAILED,
        evidence_level=EvidenceLevel.REQUESTED,
        policy_decision={"allowed": False, "reason": message},
        dispatch_result={"accepted": False},
        errors=[{"code": code, "message": message}],
    )


class _BindingError(ValueError):
    """No platform dispatch was attempted."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _default_request_fn(base_url: str, api_key: str) -> RequestFn:
    url_parts = urlsplit(base_url)
    if (
        not api_key
        or url_parts.scheme not in {"http", "https"}
        or not url_parts.hostname
        or url_parts.username is not None
        or url_parts.query
        or url_parts.fragment
    ):
        raise ValueError("Invalid platform configuration")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def _call(
        method: str, path: str, params: dict[str, Any] | None, timeout: float
    ) -> tuple[int, dict[str, Any]]:
        url = base_url.rstrip("/") + path
        data = None
        if method == "POST" and params is not None:
            data = json.dumps(params).encode()
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Accept", "application/json")
        if api_key:
            req.add_header("X-API-KEY", api_key)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with opener.open(req, timeout=timeout) as resp:
                raw = resp.read(_MAX_RESPONSE_BYTES + 1)
                status = resp.status
        except urllib.error.HTTPError as exc:
            return exc.code, {}
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise ValueError("platform response exceeded byte cap")
        return status, json.loads(raw.decode("utf-8"))

    return _call


class _XuanchuangPlatformExecutor:
    """Shared fail-closed base for Xuanchuang platform executors."""

    capability_id = ""
    schema = ""
    operation = ""
    policy_name = ""
    argument_keys: frozenset[str] = frozenset()
    # Platform ceiling: no independent observer → TASK_VERIFIED never claimed.
    max_evidence_level = EvidenceLevel.PHYSICALLY_OBSERVED

    def __init__(
        self,
        instance: RobotInstanceConfig,
        *,
        base_url: str | None = None,
        token: str | None = None,
        request_fn: RequestFn | None = None,
    ) -> None:
        self.instance = instance
        self.base_url = base_url or os.environ.get(PLATFORM_URL_ENV, "")
        key = token if token is not None else os.environ.get(PLATFORM_API_KEY_ENV, "")
        self._request_fn = request_fn
        if not request_fn and self.base_url and key:
            self._request_fn = _default_request_fn(self.base_url, key)

    def _route(self, operation: str, **fields: str) -> str:
        try:
            routes = json.loads(os.environ.get(ROUTES_ENV, "{}"))
        except ValueError as exc:
            raise _BindingError("Invalid route configuration") from exc
        serial = self.instance.device.serial
        if not isinstance(routes, dict) or not serial or routes.get("serial") != serial:
            raise _BindingError("Missing device binding")
        template = routes.get(operation)
        if operation == "navigate":
            points = routes.get("points")
            if not isinstance(points, list) or fields.get("point") not in points:
                raise _BindingError("Unbound preset")
        else:
            fields["serial"] = serial
        if not isinstance(template, str) or not template.startswith("/"):
            raise _BindingError("Missing route")
        parts = template[1:].split("/")
        for name, value in fields.items():
            placeholder = "{" + name + "}"
            if parts.count(placeholder) != 1:
                raise _BindingError("Missing route parameter")
            parts[parts.index(placeholder)] = value
        if not all(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", part) for part in parts):
            raise _BindingError("Invalid route segment")
        return "/" + "/".join(parts)

    # ---- contract validation (fail closed, before any dispatch) ----

    def _validate_action(
        self, action: ActionEnvelope, *, require_authorization: bool
    ) -> tuple[str, str] | None:
        mode = ExecutionMode.REAL if require_authorization else ExecutionMode.SHADOW
        if action.execution_mode != mode:
            return "XUANCHUANG_MODE_MISMATCH", "Action does not match the executor mode"
        if action.body_id != self.instance.instance_id:
            return "XUANCHUANG_BODY_MISMATCH", "Action Body does not match the Xuanchuang instance"
        if action.body_snapshot_hash != self.instance.body_snapshot_hash:
            return "XUANCHUANG_BODY_SNAPSHOT_MISMATCH", "Action Body snapshot is stale"
        if action.capability_id != self.capability_id:
            return "XUANCHUANG_CAPABILITY_MISMATCH", "Unsupported Xuanchuang capability"
        if require_authorization and (
            not action.authorization.approved
            or not action.authorization.approval_id
            or self.capability_id not in action.authorization.scopes
        ):
            return (
                "XUANCHUANG_AUTHORIZATION_REQUIRED",
                "REAL execution requires daemon-authored exact authorization",
            )
        if (
            set(action.arguments) != self.argument_keys
            or action.arguments.get("schema_version") != self.schema
        ):
            return (
                f"XUANCHUANG_{self.operation}_CONTRACT_INVALID",
                f"{self.operation} action fields are not exact",
            )
        return self._validate_arguments(action.arguments)

    def _validate_arguments(self, arguments: dict[str, Any]) -> tuple[str, str] | None:
        return None

    # ---- platform call ----

    def _call_platform(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None,
        timeout: float,
        *,
        acknowledge: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        if self._request_fn is None:
            raise _BindingError(
                f"Xuanchuang platform endpoint is not configured ({PLATFORM_URL_ENV})"
            )
        status, body = self._request_fn(method, path, params, timeout)
        if not isinstance(body, dict) or status >= 500 or status == 408:
            raise ValueError("No definitive platform reply")
        if body.get("success") is False:
            return 502, {}
        if "code" in body:
            if body["code"] != 200:
                return 502, {}
            data = body.get("data")
            if data is False or (isinstance(data, dict) and data.get("success") is False):
                return 502, {}
            if acknowledge:
                return status, {"success": True}
            if not isinstance(data, dict):
                return 502, {}
            body = data
        return status, body

    def _timeout(self, action: ActionEnvelope) -> float:
        return min(30.0, max(2.0, action.verification_policy.timeout_sec))

    # ---- result shaping ----

    def _validate_result(
        self, action: ActionEnvelope, status: int, body: dict[str, Any]
    ) -> str | None:
        raise NotImplementedError

    def _success_result(
        self, action: ActionEnvelope, body: dict[str, Any], extra: dict[str, Any]
    ) -> ActionExecutionResult:
        raise NotImplementedError

    def __call__(self, action: ActionEnvelope) -> ActionExecutionResult:
        contract_error = self._validate_action(action, require_authorization=True)
        if contract_error is not None:
            return _failed_result(contract_error[0], contract_error[1])
        dispatched_at = time.time()
        try:
            status, body = self._dispatch(action)
        except _BindingError as exc:
            return _failed_result("XUANCHUANG_BINDING_INVALID", str(exc))
        except (OSError, ValueError, RuntimeError) as exc:
            # 结果未知：派发状态不可知时如实 FAILED，绝不虚构成功。
            return ActionExecutionResult(
                final_state=ActionState.FAILED,
                evidence_level=EvidenceLevel.REQUESTED,
                policy_decision={
                    "allowed": True,
                    "policy": self.policy_name,
                    "reason": "dispatch outcome unknown; operator review required before retry",
                },
                authorization_decision={
                    "authorized": action.authorization.approved,
                    "approval_id": action.authorization.approval_id,
                },
                dispatch_result={"accepted": False, "outcome_unknown": True},
                errors=[
                    {
                        "code": f"XUANCHUANG_{self.operation}_DISPATCH_UNKNOWN",
                        "message": type(exc).__name__,
                    }
                ],
            )
        verification_error = self._validate_result(action, status, body)
        extra = {"dispatched_wall_time": dispatched_at, "completed_wall_time": time.time()}
        if verification_error is not None:
            return self._verification_failure_result(
                action, status, body, verification_error, extra
            )
        return self._success_result(action, body, extra)

    def _dispatch(self, action: ActionEnvelope) -> tuple[int, dict[str, Any]]:
        raise NotImplementedError

    def _verification_failure_result(
        self,
        action: ActionEnvelope,
        status: int,
        body: dict[str, Any],
        verification_error: str,
        extra: dict[str, Any],
    ) -> ActionExecutionResult:
        return ActionExecutionResult(
            final_state=ActionState.FAILED,
            evidence_level=EvidenceLevel.DISPATCH_CONFIRMED
            if 200 <= status < 300
            else EvidenceLevel.REQUESTED,
            policy_decision={
                "allowed": True,
                "policy": self.policy_name,
                "reason": "dispatch allowed; task verification failed",
            },
            authorization_decision={
                "authorized": action.authorization.approved,
                "approval_id": action.authorization.approval_id,
            },
            dispatch_result={"accepted": False, "platform_http_status": status},
            verification_result={"success": False, "predicate": verification_error},
            errors=[
                {
                    "code": f"XUANCHUANG_{self.operation}_VERIFICATION_FAILED",
                    "message": verification_error,
                }
            ],
        )


class _XuanchuangShadowExecutor:
    """Contract-only SHADOW preview: validates without any platform dispatch."""

    def __init__(self, validator: _XuanchuangPlatformExecutor) -> None:
        self.validator = validator

    def __call__(self, action: ActionEnvelope) -> ActionExecutionResult:
        contract_error = self.validator._validate_action(action, require_authorization=False)
        if contract_error is not None:
            return _failed_result(contract_error[0], contract_error[1])
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.SYNTHETIC,
            policy_decision={
                "allowed": True,
                "policy": self.validator.policy_name,
                "reason": "exact contract is valid for SHADOW preview",
            },
            authorization_decision={"authorized": False, "required": False},
            dispatch_result={
                "accepted": True,
                "shadow": True,
                "operation": f"VALIDATE_{self.validator.operation}",
                "hardware_dispatched": False,
            },
            driver_ack={"acknowledged": True, "shadow": True},
            observations=[
                {
                    "kind": f"{self.validator.operation.lower()}_contract_preview",
                    "arguments": action.arguments,
                    "hardware_observed": False,
                }
            ],
            verification_result={
                "success": True,
                "predicate": "exact contract validated without platform dispatch",
            },
        )


class XuanchuangStatusExecutor(_XuanchuangPlatformExecutor):
    """Read-only realtime status."""

    capability_id = "xuanchuang.get_status"
    schema = "xuanchuang.status.v1"
    operation = "STATUS"
    policy_name = "robot-pack/xuanchuang-status-v1"
    argument_keys = frozenset({"schema_version"})
    max_evidence_level = EvidenceLevel.PHYSICALLY_OBSERVED

    def _dispatch(self, action: ActionEnvelope) -> tuple[int, dict[str, Any]]:
        return self._call_platform(
            "GET",
            self._route("status"),
            None,
            self._timeout(action),
        )

    def _validate_result(self, action, status, body) -> str | None:
        if not (200 <= status < 300):
            return f"platform returned HTTP {status}"
        if not isinstance(body, dict) or not set(body).difference({"success", "message"}):
            return "platform returned an empty status payload"
        return None

    def _success_result(self, action, body, extra) -> ActionExecutionResult:
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.PHYSICALLY_OBSERVED,
            policy_decision={
                "allowed": True,
                "policy": self.policy_name,
                "reason": "read-only status observed from platform",
            },
            authorization_decision={
                "authorized": action.authorization.approved,
                "approval_id": action.authorization.approval_id,
            },
            dispatch_result={"accepted": True, "operation": "GET_STATUS"},
            driver_ack={"acknowledged": True, **extra},
            observations=[{"kind": "robot_status_observed", "status": body}],
            verification_result={"success": True, "predicate": "realtime status readback obtained"},
        )


class XuanchuangCaptureImageExecutor(_XuanchuangPlatformExecutor):
    """Read-only camera snapshot."""

    capability_id = "xuanchuang.capture_image"
    schema = "xuanchuang.capture.v1"
    operation = "CAPTURE"
    policy_name = "robot-pack/xuanchuang-capture-v1"
    argument_keys = frozenset({"schema_version", "camera"})
    max_evidence_level = EvidenceLevel.PHYSICALLY_OBSERVED

    def _validate_arguments(self, arguments):
        if arguments.get("camera") not in ("visible", "infrared"):
            return "XUANCHUANG_CAPTURE_CONTRACT_INVALID", "camera must be visible|infrared"
        return None

    def _dispatch(self, action) -> tuple[int, dict[str, Any]]:
        camera = action.arguments["camera"]
        return self._call_platform(
            "GET",
            self._route("capture", camera=camera),
            None,
            self._timeout(action),
        )

    def _validate_result(self, action, status, body) -> str | None:
        if not (200 <= status < 300):
            return f"platform returned HTTP {status}"
        if not any(
            isinstance(body.get(k), str) and body[k].strip()
            for k in ("image_url", "url", "file", "path", "data")
        ):
            return "snapshot response carries no image reference"
        return None

    def _success_result(self, action, body, extra) -> ActionExecutionResult:
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.PHYSICALLY_OBSERVED,
            policy_decision={
                "allowed": True,
                "policy": self.policy_name,
                "reason": "snapshot evidence obtained from platform",
            },
            authorization_decision={
                "authorized": action.authorization.approved,
                "approval_id": action.authorization.approval_id,
            },
            dispatch_result={
                "accepted": True,
                "operation": "CAPTURE_IMAGE",
                "camera": action.arguments["camera"],
            },
            driver_ack={"acknowledged": True, **extra},
            observations=[{"kind": "snapshot_captured", "response": body}],
            verification_result={"success": True, "predicate": "snapshot image reference obtained"},
        )


class _XuanchuangActuationExecutor(_XuanchuangPlatformExecutor):
    """Shared base for actuation: dispatch ack + optional pose readback evidence."""

    max_evidence_level = EvidenceLevel.PHYSICALLY_OBSERVED

    def _pose_readback(self, action: ActionEnvelope) -> dict[str, Any] | None:
        try:
            status, body = self._call_platform(
                "GET",
                self._route("status"),
                None,
                self._timeout(action),
            )
        except (OSError, ValueError, RuntimeError):
            return None
        if 200 <= status < 300 and isinstance(body, dict) and body:
            return body
        return None


class XuanchuangEmergencyStopExecutor(_XuanchuangActuationExecutor):
    """Soft E-stop.

    The platform has no stop-state readback (audited): evidence ceiling is
    DRIVER_CONFIRMED; the physical E-stop loop is a separate on-site
    acceptance item and is never claimed here.
    """

    capability_id = "xuanchuang.emergency_stop"
    schema = "xuanchuang.estop.v1"
    operation = "ESTOP"
    policy_name = "robot-pack/xuanchuang-estop-v1"
    argument_keys = frozenset({"schema_version", "reason"})
    max_evidence_level = EvidenceLevel.DRIVER_CONFIRMED

    def _validate_arguments(self, arguments):
        reason = arguments.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            return "XUANCHUANG_ESTOP_CONTRACT_INVALID", "reason is required"
        if len(reason) > 200:
            return "XUANCHUANG_ESTOP_CONTRACT_INVALID", "reason too long"
        return None

    def _dispatch(self, action) -> tuple[int, dict[str, Any]]:
        return self._call_platform(
            "GET",
            self._route("stop"),
            None,
            self._timeout(action),
            acknowledge=True,
        )

    def _validate_result(self, action, status, body) -> str | None:
        if not (200 <= status < 300):
            return f"platform returned HTTP {status}"
        if body.get("success") is not True:
            return "platform acknowledgement missing"
        return None

    def _success_result(self, action, body, extra) -> ActionExecutionResult:
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.DRIVER_CONFIRMED,
            policy_decision={
                "allowed": True,
                "policy": self.policy_name,
                "reason": "soft stop acknowledged by platform",
            },
            authorization_decision={
                "authorized": action.authorization.approved,
                "approval_id": action.authorization.approval_id,
            },
            dispatch_result={"accepted": True, "operation": "EMERGENCY_STOP"},
            driver_ack={"acknowledged": True, **extra},
            observations=[
                {
                    "kind": "soft_stop_acknowledged",
                    "physical_stop_observed": False,  # 诚实：平台无停止状态回读
                    "physical_estop": "on_site_acceptance_required",
                }
            ],
            verification_result={
                "success": True,
                "predicate": "platform accepted soft stop; physical stop not observed by software",
            },
        )


class XuanchuangReturnHomeExecutor(_XuanchuangActuationExecutor):
    """Return-home."""

    capability_id = "xuanchuang.return_home"
    schema = "xuanchuang.gohome.v1"
    operation = "GOHOME"
    policy_name = "robot-pack/xuanchuang-gohome-v1"
    argument_keys = frozenset({"schema_version"})

    def _dispatch(self, action) -> tuple[int, dict[str, Any]]:
        return self._call_platform(
            "GET",
            self._route("home"),
            None,
            self._timeout(action),
            acknowledge=True,
        )

    def _validate_result(self, action, status, body) -> str | None:
        if not (200 <= status < 300):
            return f"platform returned HTTP {status}"
        if body.get("success") is not True:
            return "platform acknowledgement missing"
        return None

    def _success_result(self, action, body, extra) -> ActionExecutionResult:
        readback = self._pose_readback(action)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.DRIVER_CONFIRMED,
            policy_decision={
                "allowed": True,
                "policy": self.policy_name,
                "reason": "return-home acknowledged by platform",
            },
            authorization_decision={
                "authorized": action.authorization.approved,
                "approval_id": action.authorization.approval_id,
            },
            dispatch_result={"accepted": True, "operation": "RETURN_HOME"},
            driver_ack={"acknowledged": True, **extra},
            observations=[
                {
                    "kind": "return_home_acknowledged",
                    "arrival_observed": False,  # 到达需位姿回读+现场阈值标定（Phase 3）
                    "pose_readback": readback,
                    "progress_source": "POSE_POLLING_DEGRADED",
                }
            ],
            verification_result={
                "success": True,
                "predicate": "platform accepted return-home; arrival verification pending",
            },
        )


class XuanchuangNavigatePresetExecutor(_XuanchuangActuationExecutor):
    """Navigate to a preset inspection point.

    Dispatch only to a device-bound preset. One optional status readback
    provides context. An independent observation must establish arrival.
    """

    capability_id = "xuanchuang.navigate_preset_point"
    schema = "xuanchuang.navigation.v1"
    operation = "NAVIGATION"
    policy_name = "robot-pack/xuanchuang-navigation-v1"
    argument_keys = frozenset({"schema_version", "point_id", "goal_tolerance", "expected_effect"})

    def _validate_arguments(self, arguments):
        code = "XUANCHUANG_NAVIGATION_CONTRACT_INVALID"
        point_id = arguments.get("point_id")
        if not isinstance(point_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}", point_id
        ):
            return code, "point_id is required"
        tolerance = arguments.get("goal_tolerance")
        if not isinstance(tolerance, dict) or set(tolerance) != {"xy_m"}:
            return code, "goal_tolerance fields are not exact"
        xy_m = tolerance.get("xy_m")
        if (
            isinstance(xy_m, bool)
            or not isinstance(xy_m, (int, float))
            or not 0.1 <= float(cast(int | float, xy_m)) <= 2.0
            or not math.isfinite(float(cast(int | float, xy_m)))
        ):
            return code, "goal_tolerance.xy_m must be within [0.1, 2.0] metres"
        expected = arguments.get("expected_effect")
        if expected != {
            "kind": "navigate_preset_point",
            "stop_required": True,
        }:
            return code, "expected navigation effect is not exact"
        return None

    def _dispatch(self, action) -> tuple[int, dict[str, Any]]:
        return self._call_platform(
            "POST",
            self._route("navigate", point=action.arguments["point_id"]),
            None,
            self._timeout(action),
            acknowledge=True,
        )

    def _validate_result(self, action, status, body) -> str | None:
        if not (200 <= status < 300):
            return f"platform returned HTTP {status}"

        if body.get("success") is not True:
            return "platform acknowledgement missing"
        return None

    def _success_result(self, action, body, extra) -> ActionExecutionResult:
        # 导航是长任务：平台无进度接口。这里只确认"派发被接受"，
        # 到点确认依赖后续位姿轮询回读（evidence 降级并如实标注）。
        readback = self._pose_readback(action)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.DRIVER_CONFIRMED,
            policy_decision={
                "allowed": True,
                "policy": self.policy_name,
                "reason": "preset-point navigation dispatch accepted by platform",
            },
            authorization_decision={
                "authorized": action.authorization.approved,
                "approval_id": action.authorization.approval_id,
            },
            dispatch_result={
                "accepted": True,
                "operation": "NAVIGATE_PRESET_POINT",
                "point_id": action.arguments["point_id"],
                "progress_source": "POSE_POLLING_DEGRADED",
            },
            driver_ack={"acknowledged": True, **extra},
            observations=[
                {
                    "kind": "navigation_dispatch_acknowledged",
                    "point_id": action.arguments["point_id"],
                    "goal_reached_observed": False,  # 平台无进度/结果接口（审计实证）
                    "pose_readback": readback,
                }
            ],
            verification_result={
                "success": True,
                "predicate": (
                    "platform accepted preset-point navigation; arrival must be "
                    "verified by subsequent pose polling (no platform progress API)"
                ),
            },
        )


class XuanchuangNavigatePresetShadowExecutor(_XuanchuangShadowExecutor):
    def __init__(self, instance: RobotInstanceConfig, **kwargs: Any) -> None:
        super().__init__(XuanchuangNavigatePresetExecutor(instance, **kwargs))


class XuanchuangEmergencyStopShadowExecutor(_XuanchuangShadowExecutor):
    def __init__(self, instance: RobotInstanceConfig, **kwargs: Any) -> None:
        super().__init__(XuanchuangEmergencyStopExecutor(instance, **kwargs))


class XuanchuangReturnHomeShadowExecutor(_XuanchuangShadowExecutor):
    def __init__(self, instance: RobotInstanceConfig, **kwargs: Any) -> None:
        super().__init__(XuanchuangReturnHomeExecutor(instance, **kwargs))


__all__ = [
    "XuanchuangCaptureImageExecutor",
    "XuanchuangEmergencyStopExecutor",
    "XuanchuangEmergencyStopShadowExecutor",
    "XuanchuangNavigatePresetExecutor",
    "XuanchuangNavigatePresetShadowExecutor",
    "XuanchuangReturnHomeExecutor",
    "XuanchuangReturnHomeShadowExecutor",
    "XuanchuangStatusExecutor",
]
