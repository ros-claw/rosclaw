"""ROS Connector - rosbridge WebSocket transport.

Implements RosTransport over the rosbridge WebSocket protocol.
No ROS Python imports.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import socket
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

from rosclaw.connectors.ros.transport.base import (
    RosbridgeEndpoint,
    RosTransportResult,
)

logger = logging.getLogger("rosclaw.connectors.ros.transport.rosbridge")

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}
_DEADLINE_ERROR = "rosbridge request deadline expired"


class _RequestTransaction:
    def __init__(self, deadline: float) -> None:
        self.deadline = deadline
        self._lock = threading.Lock()
        self._cancelled = False
        self._finished = False
        self._socket: Any | None = None

    @property
    def remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    @property
    def attempted_write(self) -> bool:
        with self._lock:
            return self._socket is not None

    def begin_write(self, websocket: Any) -> bool:
        with self._lock:
            if self._cancelled or self.remaining == 0 or self._socket is not None:
                return False
            self._socket = websocket
            return True

    def owns_read(self, websocket: Any) -> bool:
        with self._lock:
            return not self._cancelled and self.remaining > 0 and websocket is self._socket

    def finish(self) -> None:
        with self._lock:
            self._finished = True

    def cancel(self, abort_socket: Callable[[Any], None]) -> None:
        with self._lock:
            if self._finished or self._cancelled:
                return
            self._cancelled = True
            if self._socket is not None:
                abort_socket(self._socket)

    def incomplete_result(self, request_id: str, error: str) -> RosTransportResult:
        if self.attempted_write:
            error += "; request may have been delivered"
        return RosTransportResult(ok=False, error=error, request_id=request_id)


class RosbridgeTransport:
    """Thread-safe WebSocket transport for rosbridge.

    Uses lazy connection: the first request triggers ``connect()``.
    All public methods return ``RosTransportResult`` so callers do not
    need to catch transport exceptions.
    """

    def __init__(
        self,
        endpoint: RosbridgeEndpoint | None = None,
        max_retries: int = 2,
        dry_run: bool = False,
    ):
        self.endpoint = endpoint or RosbridgeEndpoint()
        self._ws: Any | None = None
        self._lock = threading.RLock()
        self._dial_lock = threading.Lock()
        self._receive_lock = threading.Lock()
        self._request_slot = threading.Lock()
        self._max_retries = max(0, max_retries)
        self._dry_run = dry_run
        self._closed = False

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------
    def connect(self) -> RosTransportResult:
        if self._dry_run:
            return RosTransportResult(ok=True, data={"dry_run": True})

        with self._lock:
            if self._closed:
                return RosTransportResult(ok=False, error="transport is closed")
        with self._dial_lock:
            with self._lock:
                if self._closed:
                    return RosTransportResult(ok=False, error="transport is closed")
                if self._ws is not None and getattr(self._ws, "connected", False):
                    return RosTransportResult(ok=True)

            direct_socket: socket.socket | None = None
            try:
                import websocket

                connection_options: dict[str, Any] = {"enable_multithread": True}
                if self.endpoint.scheme == "ws" and self.endpoint.host.lower() in _LOOPBACK_HOSTS:
                    # websocket-client otherwise honors HTTP(S)_PROXY from the
                    # environment.  A local rosbridge endpoint must never be
                    # tunneled through an external proxy.  Supplying an already
                    # connected socket is the library's race-free proxy bypass;
                    # changing process-wide NO_PROXY here would affect peers.
                    direct_socket = socket.create_connection(
                        (self.endpoint.host.strip("[]"), self.endpoint.port),
                        timeout=self.endpoint.timeout_sec,
                    )
                    connection_options["socket"] = direct_socket
                connection = websocket.create_connection(
                    self.endpoint.url,
                    timeout=self.endpoint.timeout_sec,
                    **connection_options,
                )
                direct_socket = None  # websocket-client owns it after a successful handshake.
                with self._lock:
                    if self._closed:
                        connection.shutdown()
                        return RosTransportResult(ok=False, error="transport is closed")
                    self._ws = connection
                logger.info("Connected to rosbridge at %s", self.endpoint.url)
                return RosTransportResult(ok=True)
            except ImportError as exc:
                error = (
                    "websocket-client is required for rosbridge transport; "
                    "install with: pip install websocket-client"
                )
                logger.error(error)
                return RosTransportResult(ok=False, error=error, raw=str(exc))
            except Exception as exc:
                if direct_socket is not None:
                    direct_socket.close()
                error = f"Failed to connect to {self.endpoint.url}: {exc}"
                logger.error(error)
                return RosTransportResult(ok=False, error=error, raw=str(exc))

    def close(self) -> None:
        with self._lock:
            self._closed = True
            websocket = self._ws
            self._ws = None
        if websocket is not None:
            try:
                if websocket.connected:
                    websocket.close()
                    logger.info("Closed rosbridge connection")
            except Exception as exc:
                logger.warning("Error closing rosbridge connection: %s", exc)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    # ------------------------------------------------------------------
    # Low-level send / receive
    # ------------------------------------------------------------------
    def send(
        self, message: dict[str, Any], *, _transaction: _RequestTransaction | None = None
    ) -> RosTransportResult:
        if self._dry_run:
            return RosTransportResult(ok=True, data={"dry_run": True})

        conn = self.connect()
        if not conn.ok:
            return conn

        with self._lock:
            if self._closed or self._ws is None:
                return RosTransportResult(ok=False, error="transport is closed")
            websocket = self._ws
        try:
            payload = json.dumps(message)
        except (TypeError, ValueError) as exc:
            error = f"JSON serialization failed: {exc}"
            logger.error(error)
            return RosTransportResult(ok=False, error=error, raw=str(exc))

        if _transaction is not None and not _transaction.begin_write(websocket):
            return RosTransportResult(ok=False, error=_DEADLINE_ERROR)
        try:
            websocket.send(payload)
            return RosTransportResult(ok=True)
        except Exception as exc:
            error = f"Send failed: {exc}"
            logger.error(error)
            self._invalidate(websocket)
            return RosTransportResult(ok=False, error=error, raw=str(exc))

    def receive(
        self,
        timeout_sec: float | None = None,
        *,
        _transaction: _RequestTransaction | None = None,
    ) -> RosTransportResult:
        if self._dry_run:
            return RosTransportResult(ok=False, error="dry_run: no receive")

        if _transaction is None:
            conn = self.connect()
            if not conn.ok:
                return conn

        # A blocking read must not hold the connection/write lock: action
        # listeners otherwise starve goal dispatch and cancellation. The
        # websocket is full duplex; keep exactly one response reader instead.
        with self._receive_lock:
            actual_timeout = timeout_sec if timeout_sec is not None else self.endpoint.timeout_sec
            with self._lock:
                if self._closed or self._ws is None:
                    return RosTransportResult(ok=False, error="transport is closed")
                websocket = self._ws
            if _transaction is not None:
                if not _transaction.owns_read(websocket):
                    return RosTransportResult(
                        ok=False, error="rosbridge request socket unavailable"
                    )
                actual_timeout = min(actual_timeout, _transaction.remaining)
            try:
                websocket.settimeout(actual_timeout)
                raw = websocket.recv()
            except Exception as exc:
                import websocket as _ws_lib

                if isinstance(exc, _ws_lib.WebSocketTimeoutException):
                    # 推送通道空闲超时——正常（非连接故障，不 invalidate；
                    # P1-B3 action listener 轮询依赖语义级空闲返回）。
                    return RosTransportResult(ok=True, data=None, raw=None)
                error = f"Receive failed after {actual_timeout}s: {exc}"
                logger.warning(error)
                self._invalidate(websocket)
                return RosTransportResult(ok=False, error=error, raw=str(exc))

            try:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                data = json.loads(raw)
                if not isinstance(data, dict):
                    return RosTransportResult(
                        ok=False, error="malformed rosbridge envelope", raw=raw
                    )
                return RosTransportResult(ok=True, data=data, raw=raw)
            except (json.JSONDecodeError, TypeError) as exc:
                error = f"Invalid JSON from rosbridge: {exc}"
                logger.warning(error)
                return RosTransportResult(ok=False, error=error, raw=raw)

    # ------------------------------------------------------------------
    # Request/response helper
    # ------------------------------------------------------------------
    def request(
        self,
        message: dict[str, Any],
        timeout_sec: float | None = None,
    ) -> RosTransportResult:
        """Send a message and wait for a matching response by id.

        The message is augmented with a generated ``id`` if it does not
        already contain one. Responses are matched on ``id`` to avoid interleaving
        with unsolicited messages. The budget includes the request slot,
        dial, write, and response. Only failures before writing can be retried.
        """
        request_id = message.get("id") or f"rosclaw_{uuid.uuid4().hex[:12]}"
        message = {**message, "id": request_id}

        if self._dry_run:
            return RosTransportResult(
                ok=True,
                data={"dry_run": True, "op": message.get("op")},
                request_id=request_id,
            )

        with self._lock:
            if self._closed:
                return RosTransportResult(
                    ok=False, error="transport is closed", request_id=request_id
                )
        budget = timeout_sec if timeout_sec is not None else self.endpoint.timeout_sec
        if not math.isfinite(budget) or budget <= 0:
            return RosTransportResult(ok=False, error=_DEADLINE_ERROR, request_id=request_id)
        transaction = _RequestTransaction(time.monotonic() + min(budget, threading.TIMEOUT_MAX))
        if not self._request_slot.acquire(
            timeout=min(transaction.remaining, threading.TIMEOUT_MAX)
        ):
            return RosTransportResult(ok=False, error=_DEADLINE_ERROR, request_id=request_id)
        result: Future[RosTransportResult] = Future()

        def run() -> None:
            try:
                try:
                    response = self._perform_request(message, request_id, transaction)
                except Exception as exc:
                    logger.exception("rosbridge request worker failed")
                    transaction.cancel(self._invalidate)
                    response = transaction.incomplete_result(request_id, str(exc))
                transaction.finish()
                result.set_result(response)
            finally:
                self._request_slot.release()

        # DNS/handshake can block inside the library. Keep at most one owned
        # transaction per transport and prevent a late dial from sending.
        worker = threading.Thread(target=run, daemon=True, name="rosbridge-request")
        try:
            worker.start()
        except RuntimeError as exc:
            self._request_slot.release()
            return RosTransportResult(ok=False, error=str(exc), request_id=request_id)
        try:
            return result.result(timeout=min(transaction.remaining, threading.TIMEOUT_MAX))
        except TimeoutError:
            transaction.cancel(self._invalidate)
            return transaction.incomplete_result(request_id, _DEADLINE_ERROR)

    def _perform_request(
        self, message: dict[str, Any], request_id: str, transaction: _RequestTransaction
    ) -> RosTransportResult:
        last_error: str | None = None
        for _attempt in range(self._max_retries + 1):
            if transaction.remaining == 0:
                break
            send_result = self.send(message, _transaction=transaction)
            if not send_result.ok:
                last_error = send_result.error
                if transaction.attempted_write:
                    break
                continue

            while transaction.remaining > 0:
                recv_result = self.receive(
                    timeout_sec=transaction.remaining, _transaction=transaction
                )
                if transaction.remaining == 0:
                    break
                if not recv_result.ok:
                    last_error = recv_result.error
                    break
                data = recv_result.data or {}
                if data.get("id") == request_id:
                    op = data.get("op")
                    service_call = message.get("op") == "call_service"
                    error = None
                    if op == "status" and data.get("level") == "error":
                        error = str(data.get("msg") or "rosbridge rejected request")
                    elif service_call and op != "service_response":
                        # Status updates and notifications cannot acknowledge a service.
                        continue
                    elif service_call and data.get("service") != message.get("service"):
                        error = "mismatched service response"
                    elif data.get("result") is False:
                        error = str(data.get("values") or "ROS service failed")
                    elif service_call and data.get("result") is not True:
                        error = "malformed service response result"
                    elif (
                        service_call
                        and "values" in data
                        and not isinstance(data["values"], (dict, list))
                    ):
                        error = "malformed service response values"
                    return RosTransportResult(
                        ok=error is None,
                        data=data,
                        error=error,
                        raw=recv_result.raw,
                        request_id=request_id,
                    )
                # Unsolicited message (publish, service response for another id)
                logger.debug("Ignoring unsolicited rosbridge message: %s", data.get("op"))
            # Once a write was attempted, losing the reply leaves the result unknown.
            break

        error = _DEADLINE_ERROR if transaction.remaining == 0 else (last_error or "request failed")
        transaction.cancel(self._invalidate)
        return transaction.incomplete_result(request_id, error)

    # ------------------------------------------------------------------
    # Convenience wrappers around rosbridge ops
    # ------------------------------------------------------------------
    def call_service(
        self,
        service: str,
        args: dict[str, Any],
        service_type: str | None = None,
        timeout_sec: float | None = None,
    ) -> RosTransportResult:
        message = {
            "op": "call_service",
            "service": service,
            "args": args,
        }
        if service_type:
            message["type"] = service_type
        return self.request(message, timeout_sec=timeout_sec)

    def advertise(
        self,
        topic: str,
        msg_type: str,
        latch: bool = False,
        queue_size: int = 1,
    ) -> RosTransportResult:
        return self.request(
            {
                "op": "advertise",
                "topic": topic,
                "type": msg_type,
                "latch": latch,
                "queue_size": queue_size,
            },
        )

    def unadvertise(self, topic: str) -> RosTransportResult:
        return self.request({"op": "unadvertise", "topic": topic})

    def publish(
        self,
        topic: str,
        msg: dict[str, Any],
    ) -> RosTransportResult:
        return self.send({"op": "publish", "topic": topic, "msg": msg})

    def subscribe_once(
        self,
        topic: str,
        msg_type: str | None = None,
        timeout_sec: float = 5.0,
        throttle_rate_ms: int = 0,
    ) -> RosTransportResult:
        request_id = f"rosclaw_sub_{uuid.uuid4().hex[:12]}"
        subscribe_msg: dict[str, Any] = {
            "op": "subscribe",
            "id": request_id,
            "topic": topic,
            "throttle_rate": throttle_rate_ms,
        }
        if msg_type:
            subscribe_msg["type"] = msg_type

        send_result = self.send(subscribe_msg)
        if not send_result.ok:
            return send_result

        deadline = time.time() + timeout_sec
        last_error: str | None = None
        while time.time() < deadline:
            remaining = deadline - time.time()
            result = self.receive(timeout_sec=max(remaining, 0.1))
            if not result.ok:
                last_error = result.error
                break
            data = result.data or {}
            if data.get("op") == "publish" and data.get("topic") == topic:
                # Best-effort unsubscribe; do not block result on it.
                import contextlib

                with contextlib.suppress(Exception):
                    self.send({"op": "unsubscribe", "id": request_id, "topic": topic})
                return RosTransportResult(ok=True, data=data, raw=result.raw, request_id=request_id)

        # Best-effort unsubscribe; do not block result on it.
        import contextlib

        with contextlib.suppress(Exception):
            self.send({"op": "unsubscribe", "id": request_id, "topic": topic})
        return RosTransportResult(
            ok=False,
            error=last_error or f"No message received on {topic} within {timeout_sec}s",
        )

    def subscribe_for_duration(
        self,
        topic: str,
        msg_type: str | None = None,
        duration_sec: float = 1.0,
        throttle_rate_ms: int = 0,
    ) -> RosTransportResult:
        """Subscribe to a topic and collect messages for a fixed duration."""
        import time

        request_id = f"rosclaw_sub_{uuid.uuid4().hex[:12]}"
        subscribe_msg: dict[str, Any] = {
            "op": "subscribe",
            "id": request_id,
            "topic": topic,
            "throttle_rate": throttle_rate_ms,
        }
        if msg_type:
            subscribe_msg["type"] = msg_type

        send_result = self.send(subscribe_msg)
        if not send_result.ok:
            return send_result

        messages: list[dict[str, Any]] = []
        deadline = time.time() + duration_sec
        while time.time() < deadline:
            result = self.receive(timeout_sec=0.2)
            if result.ok and result.data:
                data = result.data
                if data.get("op") == "publish" and data.get("topic") == topic:
                    messages.append(data.get("msg", {}))

        import contextlib

        with contextlib.suppress(Exception):
            self.send({"op": "unsubscribe", "id": request_id, "topic": topic})

        return RosTransportResult(
            ok=True,
            data={"topic": topic, "messages": messages, "count": len(messages)},
            request_id=request_id,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _invalidate(self, websocket: Any) -> None:
        with self._lock:
            if websocket is not self._ws:
                return
            self._ws = None
        # Detach first so newly started I/O cannot reuse the failed connection.
        with contextlib.suppress(OSError, AttributeError):
            websocket.abort()
        with contextlib.suppress(OSError, AttributeError):
            websocket.shutdown()
