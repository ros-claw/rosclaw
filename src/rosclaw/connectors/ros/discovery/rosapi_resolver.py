"""ROS Connector - rosapi resolver.

Detects ROS version, distro, and rosapi service prefix without importing
ROS Python client libraries.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import Any

from rosclaw.connectors.ros.transport.base import RosTransportResult

logger = logging.getLogger("rosclaw.connectors.ros.discovery.rosapi_resolver")


class RosVersion(StrEnum):
    ROS1 = "ros1"
    ROS2 = "ros2"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class RosApiProfile:
    """Resolved rosapi interface profile."""

    version: RosVersion
    distro: str
    service_prefix: str
    type_prefix: str

    def service(self, short_name: str) -> str:
        return f"{self.service_prefix}/{short_name}"

    def service_type(self, short_name: str) -> str:
        return f"{self.type_prefix}/{short_name}"


class RosApiDetectionError(Exception):
    """Raised when the rosapi profile cannot be determined."""


class _ProbeStatus(Enum):
    SERVICE_ABSENT = "service absent"


def _probe_share(deadline: float, probes_left: int) -> float:
    now = time.monotonic()
    return now + (deadline - now) / probes_left


class RosApiResolver:
    """Detect ROS version and rosapi service layout via rosbridge."""

    CANDIDATE_PREFIXES = ["/rosapi", "/rosapi_node"]
    ROS1_DISTROS = frozenset(
        {
            "boxturtle",
            "cturtle",
            "diamondback",
            "electric",
            "fuerte",
            "groovy",
            "hydro",
            "indigo",
            "jade",
            "kinetic",
            "lunar",
            "melodic",
            "noetic",
        }
    )

    def __init__(self, transport):
        self._transport = transport
        self._profile: RosApiProfile | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def resolve(self, force: bool = False, *, timeout_sec: float | None = None) -> RosApiProfile:
        """Resolve (or return cached) rosapi profile."""
        if self._profile is not None and not force:
            return self._profile

        if timeout_sec is None:
            timeout_sec = getattr(getattr(self._transport, "endpoint", None), "timeout_sec", 5.0)
        if not math.isfinite(timeout_sec) or timeout_sec <= 0:
            raise RosApiDetectionError("ROS discovery deadline expired")
        profile = self._detect(time.monotonic() + timeout_sec)
        self._profile = profile
        return profile

    def reset_for_test(self) -> None:
        """Clear cached profile (used in tests)."""
        self._profile = None

    # ------------------------------------------------------------------
    # Detection logic
    # ------------------------------------------------------------------
    def _detect(self, deadline: float) -> RosApiProfile:
        not_found_count = 0
        last_error: str | None = None
        prefix_count = len(self.CANDIDATE_PREFIXES)

        # 1. Try get_ros_version on candidate prefixes.
        for index, prefix in enumerate(self.CANDIDATE_PREFIXES):
            # Leave time for other namespaces and legacy detection.
            probe_deadline = _probe_share(deadline, prefix_count - index + 1)
            profile, status = self._call_get_ros_version(prefix, probe_deadline)
            if profile is not None:
                return profile
            if status is _ProbeStatus.SERVICE_ABSENT:
                not_found_count += 1
            elif isinstance(status, str):
                last_error = status

        # Older rosapi versions may omit get_ros_version. Require positive
        # evidence from the parameter server or ROS2 service graph.
        if not_found_count == prefix_count:
            ros1_profile = self._detect_ros1(_probe_share(deadline, prefix_count + 1))
            if ros1_profile is not None:
                return ros1_profile
            for index, prefix in enumerate(self.CANDIDATE_PREFIXES):
                profile = self._detect_legacy_ros2(
                    prefix, _probe_share(deadline, prefix_count - index)
                )
                if profile is not None:
                    return profile

        if time.monotonic() >= deadline:
            raise RosApiDetectionError("ROS discovery deadline expired")
        raise RosApiDetectionError(
            f"Could not detect ROS version; rosbridge may be unreachable or rosapi not running: {last_error or 'unknown'}"
        )

    def _probe(
        self,
        service: str,
        args: dict[str, Any],
        deadline: float,
        *,
        ceiling_sec: float | None = None,
    ) -> RosTransportResult:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return RosTransportResult(ok=False, error="ROS discovery deadline expired")
        timeout = min(remaining, ceiling_sec) if ceiling_sec is not None else remaining
        result = self._transport.call_service(service, args, timeout_sec=timeout)
        if time.monotonic() >= deadline:
            return RosTransportResult(ok=False, error="ROS discovery deadline expired")
        return result

    def _call_get_ros_version(
        self, prefix: str, deadline: float
    ) -> tuple[RosApiProfile | None, _ProbeStatus | str | None]:
        """Call get_ros_version and classify the outcome.

        Returns:
            (profile, None) on success,
            (None, SERVICE_ABSENT) if the service does not exist,
            (None, error_message) for network/transport errors.
        """
        service = f"{prefix}/get_ros_version"
        result = self._probe(service, {}, deadline)
        if not result.is_ok:
            logger.debug("get_ros_version failed for %s: %s", prefix, result.error)
            error = result.error or "unknown"
            if error.strip().lower().rstrip(".") in {
                "not found",
                "service not found",
                f"service {service} not found",
                f"service {service} does not exist",
                f"service {service} is not available",
            }:
                return None, _ProbeStatus.SERVICE_ABSENT
            return None, error

        values = _extract_values(result)
        version_number = values.get("version")
        distro = values.get("distro", "")

        if type(version_number) is not int or version_number not in {1, 2}:
            return None, "invalid ROS version metadata"
        if not isinstance(distro, str):
            return None, "invalid ROS version distro metadata"
        distro = distro.strip()
        if distro and not (distro.isascii() and distro.isalpha()):
            return None, "invalid ROS version distro metadata"
        if (version_number == 2 and distro in self.ROS1_DISTROS) or (
            version_number == 1 and distro not in self.ROS1_DISTROS | {"", "unknown"}
        ):
            return None, "invalid ROS version and distro pairing"

        if version_number == 2:
            return RosApiProfile(
                version=RosVersion.ROS2,
                distro=distro or "unknown",
                service_prefix=prefix,
                type_prefix="rosapi_msgs/srv",
            ), None
        # ROS1 explicitly reports version 1.
        return RosApiProfile(
            version=RosVersion.ROS1,
            distro=distro or self._get_ros1_distro(prefix, deadline) or "unknown",
            service_prefix=prefix,
            type_prefix="rosapi",
        ), None

    def _detect_ros1(self, deadline: float) -> RosApiProfile | None:
        prefix = "/rosapi"
        distro = self._get_ros1_distro(prefix, deadline)
        if distro not in self.ROS1_DISTROS:
            return None
        return RosApiProfile(
            version=RosVersion.ROS1,
            distro=distro,
            service_prefix=prefix,
            type_prefix="rosapi",
        )

    def _detect_legacy_ros2(self, prefix: str, deadline: float) -> RosApiProfile | None:
        result = self._probe(f"{prefix}/topics", {}, deadline, ceiling_sec=1.0)
        values = _extract_values(result)
        topics, types = values.get("topics"), values.get("types")
        if not isinstance(topics, list) or not isinstance(types, list):
            return None
        core_topics = {
            ("/rosout", "rcl_interfaces/msg/Log"),
            ("/parameter_events", "rcl_interfaces/msg/ParameterEvent"),
        }
        if len(topics) != len(types):
            return None
        core_names = {topic for topic, _ in core_topics}
        observed_core = {
            (topic, msg_type)
            for topic, msg_type in zip(topics, types, strict=True)
            if isinstance(topic, str) and topic in core_names and isinstance(msg_type, str)
        }
        if not observed_core or not observed_core <= core_topics:
            return None
        return RosApiProfile(
            version=RosVersion.ROS2,
            distro="unknown",
            service_prefix=prefix,
            type_prefix="rosapi_msgs/srv",
        )

    def _get_ros1_distro(self, prefix: str, deadline: float) -> str:
        result = self._probe(
            f"{prefix}/get_param",
            {"name": "/rosdistro"},
            deadline,
        )
        values = _extract_values(result)
        if values.get("successful", True) is not True:
            return ""
        value = values.get("value")
        if isinstance(value, str):
            # ROS1 rosapi may return the parameter as a JSON-encoded string.
            try:
                decoded = json.loads(value)
                if not isinstance(decoded, str):
                    return ""
                value = decoded
            except json.JSONDecodeError:
                pass
            value = value.strip().removeprefix("/opt/ros/").rstrip("/")
            if value in self.ROS1_DISTROS:
                return value
        return ""


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _extract_values(result: RosTransportResult) -> dict[str, Any]:
    """Extract the ``values`` dict from a rosbridge service response."""
    response_data = result.data
    if (
        not result.is_ok
        or not isinstance(response_data, dict)
        or response_data.get("result", True) is not True
        or response_data.get("op", "service_response") != "service_response"
    ):
        return {}
    values = response_data.get("values")
    if isinstance(values, dict):
        return values
    return {}


def make_ros2_profile(prefix: str, distro: str) -> RosApiProfile:
    """Factory for tests."""
    return RosApiProfile(
        version=RosVersion.ROS2,
        distro=distro,
        service_prefix=prefix,
        type_prefix="rosapi_msgs/srv",
    )


def make_ros1_profile(prefix: str, distro: str) -> RosApiProfile:
    """Factory for tests."""
    return RosApiProfile(
        version=RosVersion.ROS1,
        distro=distro,
        service_prefix=prefix,
        type_prefix="rosapi",
    )
