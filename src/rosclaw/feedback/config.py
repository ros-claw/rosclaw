"""Telemetry and feedback configuration dataclasses with YAML persistence."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from rosclaw.utils.files import atomic_write_bytes

from .installation import InstallationManager


def _merge(existing: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    result = dict(existing)
    for key, value in defaults.items():
        if key not in result:
            result[key] = value
        elif isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
    return result


@dataclass
class TelemetryConfig:
    """Product telemetry configuration matching rosclaw_feedback_v1.md."""

    version: str = "1"
    mode: dict[str, Any] = field(default_factory=dict)
    identity: dict[str, Any] = field(default_factory=dict)
    product_telemetry: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    rich_feedback: dict[str, Any] = field(default_factory=dict)
    upload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._apply_defaults()

    def _apply_defaults(self) -> None:
        self.mode = _merge(
            self.mode,
            {
                "enabled": False,
                "product_telemetry": False,
                "diagnostics_upload": False,
                "rich_feedback_upload": False,
            },
        )
        self.identity = _merge(
            self.identity,
            {
                "use_anonymous_installation_id": True,
                "include_hostname": False,
                "include_username": False,
                "include_ip_field": False,
                "include_robot_serial": False,
                "rotate_installation_id": False,
            },
        )
        self.product_telemetry = _merge(
            self.product_telemetry,
            {
                "enabled": False,
                "opt_in": False,
                "heartbeat": True,
                "heartbeat_interval_hours": 24,
                "send_on_install": True,
                "send_on_firstboot": True,
                "send_on_version_check": True,
                "send_command_usage": True,
                "send_module_usage": True,
                "send_error_summary": True,
                "send_duration_bucket": True,
            },
        )
        self.diagnostics = _merge(
            self.diagnostics,
            {
                "enabled": False,
                "require_consent": True,
                "redact": True,
                "collect_crash_summary": True,
                "collect_failure_stats": True,
                "collect_sandbox_blocks": True,
                "collect_provider_performance": True,
                "include_stacktrace": False,
                "include_logs": False,
            },
        )
        self.rich_feedback = _merge(
            self.rich_feedback,
            {
                "enabled": False,
                "require_manual_upload": True,
                "require_redact": True,
                "raw_prompt_upload": False,
                "raw_media_upload": False,
                "raw_mcap_upload": False,
                "raw_trace_upload": False,
            },
        )
        self.upload = _merge(
            self.upload,
            {
                "endpoint": "https://www.rosclaw.io/api/telemetry/event",
                "heartbeat_endpoint": "https://www.rosclaw.io/api/telemetry/heartbeat",
                "timeout_seconds": 3,
                "max_retries": 1,
                "fail_silently": True,
                "max_events_per_batch": 50,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "mode": self.mode,
            "identity": self.identity,
            "product_telemetry": self.product_telemetry,
            "diagnostics": self.diagnostics,
            "rich_feedback": self.rich_feedback,
            "upload": self.upload,
        }

    def set_product_consent(self, enabled: bool) -> None:
        self.mode.update(enabled=enabled, product_telemetry=enabled)
        self.product_telemetry.pop("opt_out", None)
        self.product_telemetry.update(enabled=enabled, opt_in=enabled)

    def active_identity(self, home: Path) -> str | None:
        """Missing, ambiguous and pre-opt-in settings all disable collection."""
        if not (
            self.version == "1"
            and self.mode["enabled"] is True
            and self.mode["product_telemetry"] is True
            and self.product_telemetry["enabled"] is True
            and self.product_telemetry["opt_in"] is True
            and self.product_telemetry.get("opt_out", False) is False
            and self.identity["use_anonymous_installation_id"] is True
        ):
            return None
        return InstallationManager(home).get_anonymous_installation_id(require_consent=True)

    def save(self, home: Path) -> Path:
        path = home / "config" / "telemetry.yaml"
        atomic_write_bytes(
            path,
            yaml.safe_dump(
                self.to_dict(), default_flow_style=False, sort_keys=False, allow_unicode=True
            ).encode("utf-8"),
        )
        return path

    @classmethod
    def load(cls, home: Path) -> TelemetryConfig:
        path = home / "config" / "telemetry.yaml"
        if not path.exists():
            return cls()
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (yaml.YAMLError, OSError, UnicodeError, RecursionError):
            return cls()
        sections = (
            "mode",
            "identity",
            "product_telemetry",
            "diagnostics",
            "rich_feedback",
            "upload",
        )
        if not isinstance(data, dict) or any(
            not isinstance(data.get(k, {}), dict) for k in sections
        ):
            return cls()
        return cls(
            version=data.get("version", "1"),
            mode=data.get("mode", {}),
            identity=data.get("identity", {}),
            product_telemetry=data.get("product_telemetry", {}),
            diagnostics=data.get("diagnostics", {}),
            rich_feedback=data.get("rich_feedback", {}),
            upload=data.get("upload", {}),
        )


def is_product_telemetry_enabled(home: Path) -> bool:
    return TelemetryConfig.load(home).active_identity(home) is not None


@dataclass
class FeedbackConfig:
    """Local feedback and rich bundle configuration."""

    version: str = "1"
    mode: dict[str, Any] = field(default_factory=dict)
    retention: dict[str, Any] = field(default_factory=dict)
    collect: dict[str, Any] = field(default_factory=dict)
    redaction: dict[str, Any] = field(default_factory=dict)
    upload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._apply_defaults()

    def _apply_defaults(self) -> None:
        self.mode = _merge(
            self.mode,
            {
                "enabled": True,
                "local_store": True,
                "upload": False,
                "redact": True,
            },
        )
        self.retention = _merge(
            self.retention,
            {
                "local_days": 30,
                "max_local_size_mb": 512,
                "uploaded_metadata_days": 180,
                "uploaded_attachments_days": 30,
            },
        )
        self.collect = _merge(
            self.collect,
            {
                "failure_stats": {"enabled": True, "local_only": True},
                "skill_performance": {"enabled": True, "local_only": True},
                "crash_reports": {"enabled": True, "local_only": True, "include_stacktrace": False},
                "human_feedback": {"enabled": True, "local_only": True},
                "sandbox_blocks": {"enabled": True, "local_only": True},
                "provider_performance": {"enabled": True, "local_only": True},
                "prompts": {"enabled": False, "local_only": True},
                "media": {"enabled": False, "local_only": True},
                "mcap": {"enabled": False, "local_only": True},
            },
        )
        self.redaction = _merge(
            self.redaction,
            {
                "text": {
                    "enabled": True,
                    "replace_emails": True,
                    "replace_phone_numbers": True,
                    "replace_ips": True,
                    "replace_urls": True,
                    "replace_file_paths": True,
                    "replace_tokens": True,
                    "replace_usernames": True,
                },
                "prompts": {
                    "enabled": True,
                    "mode": "summary_and_hash",
                    "keep_full_prompt": False,
                },
                "media": {
                    "enabled": True,
                    "face_blur": True,
                    "person_blur": True,
                    "qr_blur": True,
                    "screen_blur": True,
                    "downsample_fps": 1,
                    "max_seconds": 15,
                },
                "mcap": {
                    "enabled": True,
                    "allow_topics": [
                        "/joint_states",
                        "/imu",
                        "/odom",
                        "/sandbox/decision",
                        "/rosclaw/runtime/event",
                        "/rosclaw/provider/perf",
                        "/rosclaw/skill/outcome",
                    ],
                    "deny_topics": [
                        "/camera",
                        "/rgb",
                        "/depth",
                        "/audio",
                        "/microphone",
                        "/pointcloud",
                    ],
                },
            },
        )
        self.upload = _merge(
            self.upload,
            {
                "endpoint": "https://www.rosclaw.io/api/feedback/upload",
                "timeout_seconds": 10,
                "max_retries": 1,
                "fail_silently": True,
                "require_redact": True,
                "max_bundle_mb": 25,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "mode": self.mode,
            "retention": self.retention,
            "collect": self.collect,
            "redaction": self.redaction,
            "upload": self.upload,
        }

    def save(self, home: Path) -> Path:
        path = home / "config" / "feedback.yaml"
        atomic_write_bytes(
            path,
            yaml.safe_dump(
                self.to_dict(), default_flow_style=False, sort_keys=False, allow_unicode=True
            ).encode(),
        )
        return path

    def recipient(self) -> str | None:
        endpoint = self.upload.get("endpoint")
        if not isinstance(endpoint, str) or not endpoint.startswith("https://"):
            return None
        try:
            parsed = urlsplit(endpoint)
            if (
                parsed.hostname
                and parsed.port != 0
                and parsed.username is None
                and not parsed.fragment
                and not parsed.query
                and "\\" not in endpoint
                and all(32 < ord(c) <= 126 for c in endpoint)
            ):
                return endpoint
        except ValueError:
            pass
        return None

    @classmethod
    def load(cls, home: Path) -> FeedbackConfig:
        path = home / "config" / "feedback.yaml"
        if not path.exists():
            return cls()
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            sections = ("mode", "retention", "collect", "redaction", "upload")
            if (
                isinstance(data, dict)
                and data.get("version", "1") == "1"
                and all(isinstance(data.get(key, {}), dict) for key in sections)
            ):
                return cls(**{key: data.get(key, {}) for key in sections})
        except (yaml.YAMLError, OSError, UnicodeError, RecursionError):
            pass
        # Never route an existing unreadable configuration to a default server.
        return cls(mode={"enabled": False}, upload={"endpoint": None})


__all__ = ["TelemetryConfig", "FeedbackConfig"]
