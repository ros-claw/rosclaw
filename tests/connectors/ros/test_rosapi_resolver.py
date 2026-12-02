"""Tests for rosapi resolver."""

from __future__ import annotations

import pytest

from rosclaw.connectors.ros.discovery import (
    RosApiDetectionError,
    RosApiProfile,
    RosApiResolver,
    RosVersion,
)
from rosclaw.connectors.ros.transport import MockTransport, RosTransportResult


def _make_service_response(values: dict, request_id: str | None = None) -> RosTransportResult:
    return RosTransportResult(
        ok=True,
        data={"op": "service_response", "values": values},
        request_id=request_id,
    )


def test_ros2_humble_detection():
    transport = MockTransport()
    transport.queue_json({"op": "service_response", "values": {"version": 2, "distro": "humble"}})
    resolver = RosApiResolver(transport)
    profile = resolver.resolve()
    assert profile.version == RosVersion.ROS2
    assert profile.distro == "humble"
    assert profile.service_prefix == "/rosapi"
    assert profile.type_prefix == "rosapi_msgs/srv"
    assert profile.service("topics") == "/rosapi/topics"
    assert profile.service_type("topics") == "rosapi_msgs/srv/topics"


def test_ros2_jazzy_with_rosapi_node_prefix():
    transport = MockTransport()
    # First prefix /rosapi fails.
    transport.queue_response(RosTransportResult(ok=False, error="service not found"))
    # Second prefix /rosapi_node succeeds.
    transport.queue_json({"op": "service_response", "values": {"version": 2, "distro": "jazzy"}})
    resolver = RosApiResolver(transport)
    profile = resolver.resolve()
    assert profile.version == RosVersion.ROS2
    assert profile.distro == "jazzy"
    assert profile.service_prefix == "/rosapi_node"


def test_humble_rosapi_without_version_service_uses_typed_core_topics():
    transport = MockTransport()
    for prefix in ("/rosapi", "/rosapi_node"):
        transport.queue_response(
            RosTransportResult(ok=False, error=f"Service {prefix}/get_ros_version does not exist")
        )
    transport.queue_response(RosTransportResult(ok=False, error="parameter not found"))
    transport.queue_json(
        {
            "op": "service_response",
            "values": {
                "topics": ["/rosout", "/turtle1/cmd_vel"],
                "types": ["rcl_interfaces/msg/Log", "geometry_msgs/msg/Twist"],
            },
        }
    )
    profile = RosApiResolver(transport).resolve()
    assert profile.version == RosVersion.ROS2
    assert profile.service_prefix == "/rosapi"
    assert profile.distro == "unknown"


def test_failed_lookups_share_one_budget_without_falling_back(monkeypatch):
    from rosclaw.connectors.ros.discovery import rosapi_resolver

    now = [3.0]
    calls = []
    monkeypatch.setattr(rosapi_resolver.time, "monotonic", lambda: now[0])

    class SlowRosapi:
        def call_service(self, service, args, *, timeout_sec):
            calls.append((service, timeout_sec))
            now[0] += min(timeout_sec, 0.07)
            return RosTransportResult(ok=False, error="not found")

    with pytest.raises(RosApiDetectionError, match="deadline"):
        RosApiResolver(SlowRosapi()).resolve(timeout_sec=0.1)
    assert [service for service, _ in calls] == [
        "/rosapi/get_ros_version",
        "/rosapi_node/get_ros_version",
    ]
    assert sum(duration for _, duration in calls) <= 0.1


def test_silent_first_namespace_leaves_budget_for_second_namespace(monkeypatch):
    from rosclaw.connectors.ros.discovery import rosapi_resolver

    now = [5.0]
    calls = []
    monkeypatch.setattr(rosapi_resolver.time, "monotonic", lambda: now[0])

    class AliasedRosapi:
        def call_service(self, service, args, *, timeout_sec):
            calls.append(service)
            if service == "/rosapi/get_ros_version":
                now[0] += timeout_sec
                return RosTransportResult(ok=False, error="deadline expired")
            assert service == "/rosapi_node/get_ros_version"
            return _make_service_response({"version": 2, "distro": "jazzy"})

    profile = RosApiResolver(AliasedRosapi()).resolve(timeout_sec=0.2)
    assert profile.service_prefix == "/rosapi_node"
    assert len(calls) == 2


def test_silent_ros1_parameter_leaves_budget_for_typed_humble_topics(monkeypatch):
    from rosclaw.connectors.ros.discovery import rosapi_resolver

    now = [5.0]
    monkeypatch.setattr(rosapi_resolver.time, "monotonic", lambda: now[0])

    class LegacyRosapi:
        def call_service(self, service, args, *, timeout_sec):
            if service.endswith("/get_ros_version"):
                return RosTransportResult(ok=False, error="service not found")
            if service.endswith("/get_param"):
                now[0] += timeout_sec
                return RosTransportResult(ok=False, error="deadline expired")
            assert service == "/rosapi/topics"
            return _make_service_response(
                {"topics": ["/rosout"], "types": ["rcl_interfaces/msg/Log"]}
            )

    assert RosApiResolver(LegacyRosapi()).resolve(timeout_sec=0.2).version == RosVersion.ROS2


@pytest.mark.parametrize("error", ["HTTP proxy route not found", "not_found"])
def test_gateway_not_found_does_not_prove_absence_of_a_ros_service(error):
    transport = MockTransport()
    transport.queue_response(RosTransportResult(ok=False, error=error))
    transport.queue_response(RosTransportResult(ok=False, error="not found"))
    transport.queue_json({"op": "service_response", "values": {"value": "noetic"}})
    with pytest.raises(RosApiDetectionError, match=error):
        RosApiResolver(transport).resolve()
    assert len(transport.requests) == 2


@pytest.mark.parametrize(
    "data",
    [
        {"op": "publish", "values": {"version": 2, "distro": "humble"}},
        {"result": False, "values": {"version": 1, "distro": "melodic"}},
        {"result": True, "values": {"version": 2, "distro": {"unexpected": "humble"}}},
        {"result": True, "values": {"version": 2, "distro": "noetic"}},
        {"result": True, "values": {"version": 1, "distro": "humble"}},
    ],
)
def test_false_or_malformed_evidence_cannot_resolve_ros_version(data):
    transport = MockTransport()
    transport.queue_json(data)
    transport.queue_response(RosTransportResult(ok=False, error="not found"))
    with pytest.raises(RosApiDetectionError, match="invalid ROS version"):
        RosApiResolver(transport).resolve()
    assert len(transport.requests) == 2


def test_conflicting_core_topic_metadata_cannot_prove_legacy_ros2():
    transport = MockTransport()
    for _ in range(3):
        transport.queue_response(RosTransportResult(ok=False, error="service not found"))
    transport.queue_response(
        _make_service_response(
            {
                "topics": ["/rosout", "/rosout"],
                "types": ["rcl_interfaces/msg/Log", "rosgraph_msgs/Log"],
            }
        )
    )
    with pytest.raises(RosApiDetectionError):
        RosApiResolver(transport).resolve()


def test_ros1_fallback():
    transport = MockTransport()
    # get_ros_version fails on both prefixes.
    transport.queue_response(RosTransportResult(ok=False, error="not found"))
    transport.queue_response(RosTransportResult(ok=False, error="not found"))
    # ROS1 distro lookup succeeds.
    transport.queue_json({"op": "service_response", "values": {"value": "noetic"}})
    resolver = RosApiResolver(transport)
    profile = resolver.resolve()
    assert profile.version == RosVersion.ROS1
    assert profile.distro == "noetic"
    assert profile.service_prefix == "/rosapi"
    assert profile.type_prefix == "rosapi"


def test_ros1_distro_from_path_value():
    transport = MockTransport()
    transport.queue_response(RosTransportResult(ok=False, error="not found"))
    transport.queue_response(RosTransportResult(ok=False, error="not found"))
    transport.queue_json({"op": "service_response", "values": {"value": "/opt/ros/noetic"}})
    resolver = RosApiResolver(transport)
    profile = resolver.resolve()
    assert profile.distro == "noetic"


def test_ros1_distro_decodes_json_encoded_param_value():
    transport = MockTransport()
    transport.queue_response(RosTransportResult(ok=False, error="not found"))
    transport.queue_response(RosTransportResult(ok=False, error="not found"))
    transport.queue_json({"op": "service_response", "values": {"value": '"noetic\\n"'}})
    resolver = RosApiResolver(transport)
    profile = resolver.resolve()
    assert profile.distro == "noetic"


def test_cache_used():
    transport = MockTransport()
    transport.queue_json({"op": "service_response", "values": {"version": 2, "distro": "humble"}})
    resolver = RosApiResolver(transport)
    p1 = resolver.resolve()
    p2 = resolver.resolve()
    assert p1 is p2
    # Only one transport request was made.
    assert len([r for r in transport.requests if "/get_ros_version" in r.get("service", "")]) == 1


def test_reset_for_test():
    transport = MockTransport()
    transport.queue_json({"op": "service_response", "values": {"version": 2, "distro": "humble"}})
    resolver = RosApiResolver(transport)
    p1 = resolver.resolve()
    resolver.reset_for_test()
    transport.queue_json({"op": "service_response", "values": {"version": 2, "distro": "jazzy"}})
    p2 = resolver.resolve()
    assert p1.distro == "humble"
    assert p2.distro == "jazzy"


def test_network_error_raises():
    transport = MockTransport()
    transport.queue_response(RosTransportResult(ok=False, error="timeout"))
    transport.queue_response(RosTransportResult(ok=False, error="timeout"))
    transport.queue_response(RosTransportResult(ok=False, error="timeout"))
    resolver = RosApiResolver(transport)
    with pytest.raises(RosApiDetectionError):
        resolver.resolve()


def test_profile_helpers():
    p = RosApiProfile(
        version=RosVersion.ROS2,
        distro="humble",
        service_prefix="/rosapi",
        type_prefix="rosapi_msgs/srv",
    )
    assert p.service("nodes") == "/rosapi/nodes"
    assert p.service_type("nodes") == "rosapi_msgs/srv/nodes"


@pytest.mark.parametrize("error", ["service timeout", "service permission denied"])
def test_transport_failure_does_not_identify_ros1(error):
    transport = MockTransport()
    for _ in range(3):
        transport.queue_response(RosTransportResult(ok=False, error=error))
    with pytest.raises(RosApiDetectionError, match=error):
        RosApiResolver(transport).resolve()


def test_missing_version_service_requires_positive_ros1_distro_evidence():
    transport = MockTransport()
    for _ in range(2):
        transport.queue_response(RosTransportResult(ok=False, error="service not found"))
    transport.queue_response(RosTransportResult(ok=False, error="service timeout"))
    with pytest.raises(RosApiDetectionError):
        RosApiResolver(transport).resolve()
