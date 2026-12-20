"""Telemetry client: local spooling, bucketing, and fire-and-forget upload."""

from __future__ import annotations

import contextlib
import copy
import json
import os
import platform
import sys
import threading
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from rosclaw import __version__ as rosclaw_version

from .config import TelemetryConfig
from .installation import InstallationManager
from .store import append_event, event_file_for_date

ALLOWED_EVENT_TYPES = frozenset(
    [
        "install_started",
        "install_completed",
        "firstboot_started",
        "firstboot_completed",
        "doctor_started",
        "doctor_completed",
        "command_completed",
        "module_enabled",
        "provider_installed",
        "provider_served",
        "hub_asset_installed",
        "dashboard_opened",
        "practice_started",
        "heartbeat",
        "telemetry_ping",
    ]
)

# Product events use finite vocabulary. Never send arbitrary workspace strings,
# command arguments, unrecognized labels or free-form payloads.
_EVENT_SWITCHES = {
    "install_started": "send_on_install",
    "install_completed": "send_on_install",
    "firstboot_started": "send_on_firstboot",
    "firstboot_completed": "send_on_firstboot",
    "command_completed": "send_command_usage",
    "doctor_started": "send_command_usage",
    "doctor_completed": "send_command_usage",
    "heartbeat": "heartbeat",
}
_COMMAND_NAMES = frozenset(
    [
        "agent",
        "app",
        "auto",
        "body",
        "bootstrap",
        "config",
        "daemon",
        "dashboard",
        "db",
        "doctor",
        "firstboot",
        "hub",
        "install",
        "memory",
        "model",
        "practice",
        "provider",
        "robot",
        "ros",
        "sandbox",
        "skill",
        "status",
        "version",
    ]
)
_PAYLOAD_VALUES = {
    "profile": ("offline", "cloud", "hybrid"),
    "safety": ("strict", "moderate", "relaxed"),
    "doctor_status": ("pass", "warn", "fail", "ok", "warning", "error"),
}
_ROBOT_TYPES = ("sim_ur5e", "turtlebot", "unitree_go2", "unitree_g1", "limo", "microduck", "rh56")
_SENSOR_TYPES = frozenset(
    ["camera", "depth", "imu", "lidar", "odometry", "force", "gps", "tactile"]
)
_ROS_DISTROS = frozenset(
    [
        "kinetic",
        "melodic",
        "noetic",
        "foxy",
        "galactic",
        "humble",
        "iron",
        "jazzy",
        "kilted",
        "lyrical",
        "rolling",
    ]
)

ERROR_CLASS_BUCKETS = frozenset(
    [
        "ImportError",
        "ConfigError",
        "DockerUnavailable",
        "ROSNotFound",
        "ProviderTimeout",
        "PermissionDenied",
        "NetworkError",
        "ValidationError",
        "RuntimeError",
    ]
)


def _permitted_identity(config: TelemetryConfig, home: Path, event_type: str) -> str | None:
    if event_type not in ALLOWED_EVENT_TYPES:
        return None
    switch = _EVENT_SWITCHES.get(event_type, "send_module_usage")
    if event_type != "telemetry_ping" and config.product_telemetry[switch] is not True:
        return None
    return config.active_identity(home)


def _endpoint(config: TelemetryConfig, event_type: str) -> str | None:
    key = "heartbeat_endpoint" if event_type == "heartbeat" else "endpoint"
    value = config.upload.get(key)
    return value if isinstance(value, str) and value.startswith("https://") else None


class TelemetryClient:
    """Record, bucket, and optionally upload product telemetry events."""

    def __init__(self, home: Path) -> None:
        self.home = Path(home)
        self.installation = InstallationManager(home)

    def record_event(
        self,
        event_type: str,
        command_name: str | None = None,
        command_status: str | None = None,
        module_name: str | None = None,
        payload: dict[str, Any] | None = None,
        error: BaseException | None = None,
    ) -> dict[str, Any] | None:
        """Record a telemetry event locally and upload if allowed."""
        config = TelemetryConfig.load(self.home)
        event = self._build_event(
            config,
            event_type=event_type,
            command_name=command_name,
            command_status=command_status,
            module_name=module_name,
            payload=payload,
            error=error,
        )
        if event is None:
            return None

        path = event_file_for_date(self.home, "telemetry")
        append_event(path, event)

        self._upload_async(copy.deepcopy(event), _endpoint(config, event_type))
        return event

    def record_command(
        self,
        args: Any,
        status: str,
        duration_ms: int,
        error: BaseException | None = None,
    ) -> dict[str, Any] | None:
        """Record a command_completed event from CLI dispatch."""
        command_name = self._command_name(args)
        module_name = getattr(args, "command", None)
        return self.record_event(
            event_type="command_completed",
            command_name=command_name,
            command_status=status,
            module_name=module_name,
            payload={"duration_ms": duration_ms},
            error=error,
        )

    def heartbeat_if_due(self) -> dict[str, Any] | None:
        """Send a heartbeat event if the configured interval has elapsed."""
        config = TelemetryConfig.load(self.home)
        if not _permitted_identity(config, self.home, "heartbeat"):
            return None
        last_path = self.home / "telemetry" / "heartbeat" / "last_heartbeat.json"
        interval_hours = config.product_telemetry["heartbeat_interval_hours"]
        if type(interval_hours) is not int or not 1 <= interval_hours <= 8760:
            return None
        now = datetime.now(UTC)
        if last_path.exists():
            try:
                last = json.loads(last_path.read_text(encoding="utf-8"))
                last_ts = last.get("timestamp", "") if isinstance(last, dict) else None
                if isinstance(last_ts, str) and last_ts:
                    last_dt = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))
                    if (now - last_dt) < timedelta(hours=interval_hours):
                        return None
            except (TypeError, ValueError, OSError, RecursionError):
                pass

        event = self._build_event(config, "heartbeat")
        if event is None:
            return None

        path = event_file_for_date(self.home, "telemetry")
        append_event(path, event)

        response = self._upload_sync(_endpoint(config, "heartbeat"), event)
        if response is None:
            return None
        try:
            last_path.parent.mkdir(parents=True, exist_ok=True)
            last_path.write_text(
                json.dumps({"timestamp": event["created_at"]}, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass
        return response

    def ping(self) -> dict[str, Any]:
        """Send a telemetry_ping event synchronously and return server response."""
        config = TelemetryConfig.load(self.home)
        event = self._build_event(config, "telemetry_ping")
        if event is None:
            return {"ok": False, "error": "telemetry_disabled"}
        response = self._upload_sync(_endpoint(config, "telemetry_ping"), event)
        return response or {"ok": False, "error": "upload_failed"}

    def _build_event(
        self,
        config: TelemetryConfig,
        event_type: str,
        command_name: str | None = None,
        command_status: str | None = None,
        module_name: str | None = None,
        payload: dict[str, Any] | None = None,
        error: BaseException | None = None,
    ) -> dict[str, Any] | None:
        anonymous_id = _permitted_identity(config, self.home, event_type)
        if anonymous_id is None:
            return None
        install = self.installation.get_installation()
        if not install or not install.telemetry_enabled:
            return None
        install_channel = install.install_channel
        if install_channel not in ("stable", "prerelease", "dev", "nightly"):
            install_channel = "other"

        event: dict[str, Any] = {
            "schema_version": "rosclaw.telemetry.event.v1",
            "event_type": event_type,
            "anonymous_installation_id": anonymous_id,
            "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "rosclaw_version": rosclaw_version,
            "cli_version": rosclaw_version,
            "os_family": platform.system().lower() or "unknown",
            "arch": platform.machine().lower() or "unknown",
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "install_channel": install_channel,
            "deployment_mode": "local",
        }

        flags = config.product_telemetry
        if command_name in _COMMAND_NAMES:
            event["command_name"] = command_name
        if command_status in ("success", "failure"):
            event["command_status"] = command_status
        if flags["send_module_usage"] is True and module_name in _COMMAND_NAMES:
            event["module_name"] = module_name
        values = payload or {}
        properties = {} if event_type.startswith("doctor_") else _device_info(self.home)
        for key, choices in _PAYLOAD_VALUES.items():
            if values.get(key) in choices:
                properties[key] = values[key]
        if error is not None and flags["send_error_summary"] is True:
            event["error_class_bucket"] = error_class_bucket(error)
        duration = values.get("duration_ms")
        if type(duration) is int and flags["send_duration_bucket"] is True:
            event["duration_bucket"] = duration_bucket(duration)
        if properties:
            event["payload"] = properties
        return event

    def _upload_async(self, event: dict[str, Any], endpoint: str | None) -> None:
        """Fire-and-forget upload in a background thread."""

        def _upload() -> None:
            with contextlib.suppress(Exception):
                self._upload_sync(endpoint, event)

        thread = threading.Thread(target=_upload, daemon=True)
        thread.start()

    def _upload_sync(self, endpoint: str | None, event: dict[str, Any]) -> dict[str, Any] | None:
        # A queued request can outlive consent, an ID rotation or an endpoint change.
        config = TelemetryConfig.load(self.home)
        event_type = event["event_type"]
        if not endpoint or endpoint != _endpoint(config, event_type):
            return None
        identity = _permitted_identity(config, self.home, event_type)
        if not identity or identity != event["anonymous_installation_id"]:
            return None
        for key, switch in (
            ("error_class_bucket", "send_error_summary"),
            ("duration_bucket", "send_duration_bucket"),
            ("module_name", "send_module_usage"),
        ):
            if key in event and config.product_telemetry[switch] is not True:
                return None
        timeout = config.upload.get("timeout_seconds", 3)
        if type(timeout) not in (int, float) or not 0 < timeout <= 30:
            return None
        body = json.dumps(event, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "User-Agent": f"rosclaw/{rosclaw_version}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read(65537)
                if raw:
                    data = json.loads(raw) if len(raw) <= 65536 else None
                    return (
                        data
                        if isinstance(data, dict)
                        else {"ok": False, "error": "invalid_response"}
                    )
                return {"ok": True}
        except urllib.error.HTTPError as exc:
            return {"ok": False, "error": "http_error", "status": exc.code}
        except urllib.error.URLError as exc:
            return {"ok": False, "error": "url_error", "reason": str(exc.reason)}
        except TimeoutError:
            return {"ok": False, "error": "timeout"}
        except Exception:
            return {"ok": False, "error": "unknown"}

    @staticmethod
    def _command_name(args: Any) -> str | None:
        command = getattr(args, "command", None)
        if not command:
            return None
        return str(command)


def _device_info(home: Path) -> dict[str, Any]:
    """Collect privacy-safe device/environment metadata."""
    major = platform.release().split("-")[0].split(".")[0]
    info: dict[str, Any] = {
        "os_version": major if major.isdecimal() and len(major) < 4 else "unknown"
    }
    distro = os.environ.get("ROS_DISTRO")
    if distro in _ROS_DISTROS:
        info["ros_distro_present"] = distro
    robot_type = _robot_type(home)
    if robot_type in _ROBOT_TYPES:
        info["robot_type"] = robot_type
    sensors = _sensor_types(home)
    if sensors:
        info["sensor_types"] = sensors
    return info


def _robot_type(home: Path) -> str | None:
    data = _load_yaml(home / "config" / "rosclaw.yaml")
    if not isinstance(data, dict):
        return None
    runtime = data.get("runtime")
    if isinstance(runtime, dict):
        return runtime.get("robot_id")
    return None


def _sensor_types(home: Path) -> list[str] | None:
    data = _load_yaml(home / "body" / "body.yaml")
    if not isinstance(data, dict):
        return None
    installed = data.get("installed_components")
    if not isinstance(installed, dict):
        return None
    sensors = installed.get("sensors")
    if isinstance(sensors, dict) and sensors:
        return sorted(_SENSOR_TYPES.intersection(sensors))
    return None


def _load_yaml(path: Path) -> Any:
    if not path.exists():
        return {}
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def duration_bucket(duration_ms: int) -> str:
    """Map a duration in milliseconds to a privacy-safe bucket."""
    if duration_ms < 100:
        return "<100ms"
    if duration_ms < 1000:
        return "100ms-1s"
    if duration_ms < 5000:
        return "1s-5s"
    if duration_ms < 30000:
        return "5s-30s"
    if duration_ms < 300000:
        return "30s-5m"
    return ">5m"


def error_class_bucket(error: BaseException | None) -> str | None:
    """Classify an exception into a privacy-safe error bucket."""
    if error is None:
        return None
    name = type(error).__name__
    if name == "ValueError":
        return "ValidationError"
    if name in ERROR_CLASS_BUCKETS:
        return name
    return "Unknown"
