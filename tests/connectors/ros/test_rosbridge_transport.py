"""Tests for rosbridge transport."""

from __future__ import annotations

import threading
import time

import pytest

from rosclaw.connectors.ros.transport import (
    MockTransport,
    RosbridgeEndpoint,
    RosbridgeTransport,
    RosTransportResult,
)


def test_endpoint_url():
    ep = RosbridgeEndpoint(host="localhost", port=9090)
    assert ep.url == "ws://localhost:9090"


def test_endpoint_url_custom_scheme():
    ep = RosbridgeEndpoint(host="example.com", port=443, scheme="wss")
    assert ep.url == "wss://example.com:443"


def test_transport_result_is_ok():
    ok = RosTransportResult(ok=True, data={})
    assert ok.is_ok
    fail = RosTransportResult(ok=False, error="boom")
    assert not fail.is_ok


def test_mock_transport_request_uses_queued_response():
    transport = MockTransport()
    transport.queue_json({"op": "service_response", "values": {"x": 1}}, request_id="r1")
    result = transport.request({"op": "call_service", "service": "/foo", "id": "r1"})
    assert result.ok
    assert result.data["values"]["x"] == 1
    assert result.request_id == "r1"
    assert len(transport.requests) == 1


def test_mock_transport_returns_error_without_response():
    transport = MockTransport()
    result = transport.request({"op": "call_service", "service": "/foo"})
    assert not result.ok
    assert "no mock response queued" in result.error


def test_mock_transport_dry_run():
    transport = MockTransport(dry_run=True)
    result = transport.request({"op": "publish", "topic": "/cmd_vel"})
    assert result.ok
    assert result.data.get("dry_run")


def test_rosbridge_transport_dry_run():
    transport = RosbridgeTransport(dry_run=True)
    result = transport.request({"op": "call_service", "service": "/foo"})
    assert result.ok
    assert result.data.get("dry_run")


def test_rosbridge_transport_request_injects_id():
    transport = RosbridgeTransport(dry_run=True)
    result = transport.request({"op": "call_service", "service": "/foo"})
    assert result.request_id is not None
    assert result.request_id.startswith("rosclaw_")


def test_rosbridge_transport_close_is_idempotent():
    transport = RosbridgeTransport(dry_run=True)
    transport.close()
    transport.close()  # should not raise


def test_rosbridge_loopback_connection_bypasses_environment_proxy(monkeypatch):
    import socket

    import websocket

    captured: dict[str, object] = {}

    class FakeWebSocket:
        connected = True

    class FakeSocket:
        pass

    def fake_create_connection(url, **options):
        captured["url"] = url
        captured.update(options)
        return FakeWebSocket()

    direct_socket = FakeSocket()
    monkeypatch.setattr(socket, "create_connection", lambda *args, **kwargs: direct_socket)
    monkeypatch.setattr(websocket, "create_connection", fake_create_connection)
    transport = RosbridgeTransport(
        endpoint=RosbridgeEndpoint(host="127.0.0.1", port=9090),
        max_retries=0,
    )

    result = transport.connect()

    assert result.ok
    assert captured["url"] == "ws://127.0.0.1:9090"
    assert captured["socket"] is direct_socket


def test_rosbridge_closes_direct_socket_when_handshake_fails(monkeypatch):
    import socket

    import websocket

    class FakeSocket:
        closed = False

        def close(self):
            self.closed = True

    direct_socket = FakeSocket()

    def fail_handshake(*args, **kwargs):
        raise RuntimeError("handshake failed")

    monkeypatch.setattr(socket, "create_connection", lambda *args, **kwargs: direct_socket)
    monkeypatch.setattr(websocket, "create_connection", fail_handshake)
    transport = RosbridgeTransport(
        endpoint=RosbridgeEndpoint(host="127.0.0.1", port=9090),
        max_retries=0,
    )

    result = transport.connect()

    assert result.ok is False
    assert direct_socket.closed is True


def test_rosbridge_transport_send_invalid_json():
    transport = RosbridgeTransport(dry_run=False)
    # No websocket server; connect will fail, returning structured error.
    result = transport.send({"op": "publish", "topic": "/x", "msg": object()})
    assert not result.ok


def test_mock_transport_publishes_are_recorded():
    transport = MockTransport()
    result = transport.publish("/cmd_vel", {"linear": {"x": 0.1}})
    assert result.ok
    assert transport.requests[-1]["topic"] == "/cmd_vel"


def test_mock_transport_subscribe_for_duration():
    transport = MockTransport()
    result = transport.subscribe_for_duration("/joint_states", duration_sec=0.05)
    assert result.ok
    assert result.data["count"] == 0


@pytest.mark.slow
def test_rosbridge_real_connection_fails_without_server():
    transport = RosbridgeTransport(
        endpoint=RosbridgeEndpoint(host="127.0.0.1", port=9999, timeout_sec=0.5),
        max_retries=0,
    )
    result = transport.connect()
    assert not result.ok
    assert "Failed to connect" in result.error or "websocket-client" in result.error


def test_request_deadline_is_not_multiplied_by_empty_receives_and_retries(monkeypatch):
    from rosclaw.connectors.ros.transport import rosbridge

    clock = [0.0]
    monkeypatch.setattr(rosbridge.time, "monotonic", lambda: clock[0])
    transport = RosbridgeTransport(max_retries=2)
    monkeypatch.setattr(transport, "send", lambda _, **kwargs: RosTransportResult(ok=True))
    waits = []

    def receive(timeout_sec, **kwargs):
        waits.append(timeout_sec)
        clock[0] += timeout_sec
        return RosTransportResult(ok=True)

    monkeypatch.setattr(transport, "receive", receive)
    result = transport.request({"op": "call_service", "service": "/foo"}, timeout_sec=0.3)
    assert not result.ok
    assert "deadline" in result.error
    assert waits == [pytest.approx(0.3)]


def test_request_budget_covers_uninterruptible_dial_and_discards_late_write(monkeypatch):
    transport = RosbridgeTransport()
    released = threading.Event()
    entered = threading.Event()
    finished = threading.Event()
    dials = []
    writes = []

    class Connection:
        connected = True

        def send(self, payload):
            writes.append(payload)
            raise OSError("fixture write")

    def connect():
        dials.append(1)
        entered.set()
        released.wait(1.0)
        transport._ws = Connection()
        return RosTransportResult(ok=True)

    monkeypatch.setattr(transport, "connect", connect)
    original_send = transport.send

    def send(*args, **kwargs):
        try:
            return original_send(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(transport, "send", send)
    try:
        started = time.monotonic()
        first = transport.call_service("/fixture/read", {}, timeout_sec=0.08)
        assert entered.is_set() and not first.ok and "deadline" in first.error
        assert time.monotonic() - started < 0.4
        second = transport.call_service("/fixture/read", {}, timeout_sec=0.04)
        assert not second.ok and "deadline" in second.error
        assert dials == [1]
    finally:
        released.set()
    assert finished.wait(1.0)
    assert writes == []


def test_disconnected_reply_does_not_replay_a_possibly_delivered_service(monkeypatch):
    writes = []

    class DroppedReply:
        connected = True

        def settimeout(self, timeout):
            pass

        def send(self, payload):
            writes.append(payload)

        def recv(self):
            raise OSError("reply lost")

        def abort(self):
            pass

        def shutdown(self):
            pass

    transport = RosbridgeTransport(max_retries=2)

    def connect():
        transport._ws = DroppedReply()
        return RosTransportResult(ok=True)

    monkeypatch.setattr(transport, "connect", connect)
    result = transport.call_service("/fixture/non_idempotent", {}, timeout_sec=0.1)
    assert not result.ok and "reply lost" in result.error
    assert len(writes) == 1


def test_request_budget_interrupts_a_blocked_write():
    import socket

    import websocket

    transport = RosbridgeTransport()
    connection = websocket.WebSocket()
    writer, reader = socket.socketpair()
    writer.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
    writer.settimeout(0.8)
    connection.sock = writer
    connection.connected = True
    transport._ws = connection
    try:
        started = time.monotonic()
        result = transport.call_service(
            "/fixture/non_idempotent", {"n": "x" * 500_000}, timeout_sec=0.12
        )
        assert not result.ok and "deadline" in result.error
        assert time.monotonic() - started < 0.5
        assert transport._request_slot.acquire(timeout=0.4)
        transport._request_slot.release()
        if writer.fileno() >= 0:
            writer.settimeout(0.3)
            assert writer.recv(1) == b""
    finally:
        writer.close()
        reader.close()


@pytest.mark.parametrize(
    "reply",
    [
        {"op": "status", "level": "error", "msg": "rejected"},
        {"op": "service_response", "result": False, "values": "rejected"},
    ],
)
def test_service_protocol_rejection_is_not_an_acknowledgement(monkeypatch, reply):
    transport = RosbridgeTransport()
    monkeypatch.setattr(transport, "send", lambda _, **kwargs: RosTransportResult(ok=True))
    monkeypatch.setattr(
        transport, "receive", lambda **_: RosTransportResult(ok=True, data={"id": "r", **reply})
    )
    result = transport.request({"op": "call_service", "id": "r"})
    assert not result.ok
    assert "rejected" in result.error


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ({"result": 1, "values": {}}, "malformed service response result"),
        ({"result": True, "values": "not an object"}, "malformed service response values"),
        ({"service": "/wrong", "values": {}}, "mismatched service response"),
    ],
)
def test_service_response_must_match_its_request_and_wire_shape(monkeypatch, reply, expected):
    transport = RosbridgeTransport()
    monkeypatch.setattr(transport, "send", lambda _, **kwargs: RosTransportResult(ok=True))
    monkeypatch.setattr(
        transport,
        "receive",
        lambda **_: RosTransportResult(
            ok=True, data={"id": "r", "op": "service_response", **reply}
        ),
    )
    result = transport.request({"op": "call_service", "id": "r", "service": "/fixture/read"})
    assert not result.ok
    assert expected in result.error


def test_blocking_listener_does_not_starve_goal_or_cancel_writes():
    import threading

    entered = threading.Event()
    released = threading.Event()
    sent_during_receive = []

    class DuplexSocket:
        connected = True

        def settimeout(self, _):
            pass

        def recv(self):
            entered.set()
            released.wait(1)
            released.set()
            return "{}"

        def send(self, _):
            sent_during_receive.append(not released.is_set())
            released.set()

    transport = RosbridgeTransport()
    transport._ws = DuplexSocket()
    reader = threading.Thread(target=transport.receive)
    reader.start()
    try:
        assert entered.wait(1)
        assert transport.send({"op": "cancel_action_goal", "id": "goal"}).ok
        assert sent_during_receive == [True]
    finally:
        released.set()
        reader.join(2)
