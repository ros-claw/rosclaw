"""Bounded emergency-stop dispatch independent of scheduling and telemetry."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from copy import deepcopy
from datetime import datetime
from typing import Any

from rosclaw.core.event_bus import Event, EventBus, EventPriority
from rosclaw.kernel.contracts import EmergencyStopReceipt, EmergencyStopStatus, utc_now
from rosclaw.kernel.stop_evidence import valid_stop_sample, witnessed_stop


def _failure(code: str) -> dict[str, Any]:
    return {"code": code, "acknowledged": False, "physical_stop_observed": False}


class StopDispatcher:
    """Never call a driver, subscriber or wait on a Future under the state lock."""

    def __init__(self, bus: EventBus) -> None:
        self._bus = bus
        self._lock = threading.Lock()
        self._pending: dict[str, Future[EmergencyStopReceipt]] = {}
        self._recent: dict[str, EmergencyStopReceipt] = {}
        self._explicit: dict[str, EmergencyStopReceipt] = {}
        self._busy: set[str] = set()
        self._retired = False
        self._release: Callable[[], None] | None = None
        self._notifications: deque[tuple[EmergencyStopReceipt, str]] = deque()
        self._publishing = False
        self.notifications_dropped = 0
        self.generation = 0

    def register(self, drivers: dict[str, Any], name: str, driver: Any) -> None:
        if type(name) is not str or not name.strip() or not name.isprintable():
            raise ValueError("A stop target requires a printable driver name")
        with self._lock:
            if self._retired or name in self._busy:
                raise RuntimeError("Cannot register a retired or busy stop target")
            drivers[name] = driver

    def retire(self, release: Callable[[], None]) -> None:
        """Keep exclusive ownership until the last driver exits or the process dies."""
        with self._lock:
            if self._retired:
                return
            self._retired = True
            if self._busy:
                self._release = release
                return
        release()

    def _finished(self, name: str) -> None:
        with self._lock:
            self._busy.remove(name)
            if self._busy or self._release is None:
                return
            release, self._release = self._release, None
        release()

    def request(
        self,
        drivers: dict[str, Any],
        reason: str,
        request_id: str | None,
        timeout_sec: float,
        source: str,
    ) -> EmergencyStopReceipt:
        stop_id = request_id or f"estop_{uuid.uuid4().hex}"
        deadline = time.monotonic() + max(0.0, timeout_sec)
        with self._lock:
            recent = self._recent.get(stop_id) or self._explicit.get(stop_id)
            pending = self._pending.get(stop_id)
            if recent is None and pending is None:
                self.generation += 1
                done: Future[EmergencyStopReceipt] = Future()
                self._pending[stop_id] = done
        if recent is not None:
            return deepcopy(recent)
        if pending is not None:
            return deepcopy(pending.result(timeout=max(0.0, deadline - time.monotonic())))
        try:
            receipt = self._dispatch(drivers.copy(), stop_id, reason, deadline, timeout_sec)
        except BaseException as exc:
            with self._lock:
                self._pending.pop(stop_id)
            done.set_exception(exc)
            raise
        with self._lock:
            self._pending.pop(stop_id)
            cache = self._explicit if request_id else self._recent
            if len(cache) >= 256:
                del cache[next(iter(cache))]
            cache[stop_id] = receipt
        done.set_result(receipt)
        self._notify(receipt, source)
        return deepcopy(receipt)

    def _call(
        self,
        name: str,
        driver: Any,
        result: Future[dict[str, Any]],
        deadline: float,
        attempted: threading.Event,
    ) -> None:
        evidence = _failure("DRIVER_STOP_FAILED")
        try:
            stop = getattr(driver, "emergency_stop", None)
            if not callable(stop):
                evidence = _failure("STOP_UNSUPPORTED")
            else:
                started = utc_now()
                attempted.set()
                response = stop()
                received = utc_now()
                if not isinstance(response, dict) and hasattr(response, "to_dict"):
                    response = response.to_dict()
                evidence = _snapshot(response)
                if evidence.get("execution_mode") == "REAL":
                    evidence["driver_called_at"] = started.isoformat()
                    evidence["driver_returned_at"] = received.isoformat()
        except Exception:
            pass
        finally:
            if time.monotonic() > deadline or evidence.get("timeout") is True:
                evidence = _failure("DRIVER_ACK_TIMEOUT")
            try:
                self._finished(name)
            finally:
                result.set_result(evidence)

    def _dispatch(
        self,
        drivers: dict[str, Any],
        stop_id: str,
        reason: str,
        deadline: float,
        timeout_sec: float,
    ) -> EmergencyStopReceipt:
        requested_at = utc_now()
        targets = sorted(drivers)
        calls: dict[str, tuple[Future[dict[str, Any]], threading.Event]] = {}
        results: dict[str, dict[str, Any]] = {}
        for name in targets:
            with self._lock:
                if self._retired:
                    results[name] = _failure("STOP_TARGET_RETIRED")
                    continue
                if name in self._busy:
                    results[name] = _failure("STOP_IN_FLIGHT")
                    continue
                self._busy.add(name)
            # A wedged adapter must not prevent interpreter exit, consume a
            # shared pool, or spawn more writers for the same target.
            future: Future[dict[str, Any]] = Future()
            attempted = threading.Event()
            try:
                threading.Thread(
                    target=self._call,
                    args=(name, drivers[name], future, deadline, attempted),
                    name="rosclaw-estop",
                    daemon=True,
                ).start()
                calls[name] = future, attempted
            except RuntimeError:
                self._finished(name)
                results[name] = _failure("DRIVER_STOP_FAILED")

        for name, (future, attempted) in calls.items():
            try:
                results[name] = future.result(timeout=max(0.0, deadline - time.monotonic()))
            except TimeoutError:
                results[name] = _failure("DRIVER_ACK_TIMEOUT")
            results[name]["driver_called"] = attempted.is_set()
        return _receipt(stop_id, reason, requested_at, targets, results, timeout_sec)

    def _notify(self, receipt: EmergencyStopReceipt, source: str) -> None:
        # One best-effort ordered mirror per runtime. The private receipt and
        # driver deadlines never depend on an event sink making progress.
        with self._lock:
            if len(self._notifications) >= 64:
                self.notifications_dropped += 1
                return
            self._notifications.append((receipt, source))
            if self._publishing:
                return
            self._publishing = True
        try:
            threading.Thread(target=self._drain, name="rosclaw-stop-events", daemon=True).start()
        except RuntimeError:
            with self._lock:
                self.notifications_dropped += len(self._notifications)
                self._notifications.clear()
                self._publishing = False

    def _drain(self) -> None:
        while True:
            with self._lock:
                if not self._notifications:
                    self._publishing = False
                    return
                receipt, source = self._notifications.popleft()
            try:
                payload = {
                    "request_id": receipt.request_id,
                    "reason": receipt.reason,
                    "source": source,
                    "targets": list(receipt.targets),
                    "runtime_managed": True,
                }
                self._bus.publish(
                    Event(
                        topic="robot.emergency_stop",
                        payload=payload,
                        source="runtime",
                        priority=EventPriority.CRITICAL,
                    )
                )
                self._bus.publish(
                    Event(
                        topic="robot.emergency_stop.receipt",
                        payload=deepcopy(receipt.to_dict()),
                        source="runtime",
                        priority=EventPriority.CRITICAL,
                    )
                )
            except Exception:
                with self._lock:
                    self.notifications_dropped += 1


def _snapshot(response: Any) -> dict[str, Any]:
    if response is None:
        return _failure("STOP_NO_EVIDENCE")
    if isinstance(response, dict):
        try:
            encoded = json.dumps(response, allow_nan=False, ensure_ascii=False).encode()
            if len(encoded) <= 16384:
                snapshot = json.loads(encoded)
                if valid_stop_sample(snapshot) and _bounded_depth(snapshot):
                    return snapshot
        except (TypeError, ValueError, RecursionError):
            pass
    return _failure("INVALID_STOP_EVIDENCE")


def _bounded_depth(value: Any, remaining: int = 16) -> bool:
    if remaining == 0:
        return False
    if isinstance(value, dict):
        value = list(value.values())
    return not isinstance(value, list) or all(_bounded_depth(v, remaining - 1) for v in value)


def _receipt(
    stop_id: str,
    reason: str,
    requested_at: datetime,
    targets: list[str],
    driver_results: dict[str, dict[str, Any]],
    timeout_sec: float,
) -> EmergencyStopReceipt:
    finished_at = utc_now()
    errors = []
    dispatched = False
    any_timeout = False
    if not targets:
        errors.append({"code": "NO_STOP_TARGETS", "message": "No registered stop driver."})
    for name in targets:
        code = driver_results[name].get("code")
        if driver_results[name].get("driver_called") is True:
            dispatched = True
        if code == "DRIVER_ACK_TIMEOUT":
            driver_results[name]["timeout"] = any_timeout = True
        if code:
            errors.append({"code": code, "driver": name})
    acknowledged = [name for name in targets if driver_results[name].get("acknowledged") is True]
    unacknowledged = [name for name in targets if name not in acknowledged]
    all_acknowledged = bool(targets) and not unacknowledged
    results = list(driver_results.values())
    modes = {item.get("execution_mode") for item in results}
    mode = modes.pop() if len(modes) == 1 else None
    if mode not in ("REAL", "SIMULATION", "SHADOW", "FIXTURE"):
        mode = "UNKNOWN"
    witnessed = (
        all_acknowledged
        and not errors
        and all(
            witnessed_stop(result, mode, requested_at.isoformat(), finished_at.isoformat())
            for result in results
        )
    )
    all_physically_observed = witnessed and mode == "REAL"
    sources = {item["verification_source"] for item in results if item.get("verification_source")}
    # A single velocity summary cannot describe unrelated bodies or axes.
    summary = results[0] if len(results) == 1 else {}
    if not targets:
        final_status = EmergencyStopStatus.FAILED
    elif all_physically_observed:
        final_status = EmergencyStopStatus.PHYSICALLY_VERIFIED
    elif witnessed:
        final_status = EmergencyStopStatus.SIMULATION_VERIFIED
    elif all_acknowledged:
        final_status = EmergencyStopStatus.ACKNOWLEDGED
    elif acknowledged:
        final_status = EmergencyStopStatus.PARTIALLY_ACKNOWLEDGED
    else:
        final_status = EmergencyStopStatus.UNVERIFIED

    return EmergencyStopReceipt(
        request_id=stop_id,
        reason=reason,
        requested_at=requested_at,
        finished_at=finished_at,
        targets=targets,
        request_dispatched=dispatched,
        driver_acknowledged=all_acknowledged,
        acknowledged_drivers=acknowledged,
        unacknowledged_drivers=unacknowledged,
        physical_stop_observed=all_physically_observed,
        observed_velocity=summary.get("observed_velocity"),
        observed_joint_velocity=summary.get("observed_joint_velocity"),
        verification_source=(",".join(sorted(sources)) if sources else None),
        timeout=any_timeout,
        timeout_sec=timeout_sec,
        final_status=final_status,
        execution_mode=mode,
        driver_results=driver_results,
        errors=errors,
    )
