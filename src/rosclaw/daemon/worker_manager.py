"""Supervise isolated Adapter worker processes with bounded restart policy."""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

logger = logging.getLogger("rosclaw.daemon.worker_manager")

WORKER_PROTOCOL_VERSION = "rosclaw.adapter.worker.v1"
MAX_WORKER_LINE_BYTES = 64 * 1024


def _check_timeout(name: str, value: float) -> None:
    if type(value) not in (float, int) or not 0 < value <= threading.TIMEOUT_MAX:
        raise ValueError(f"{name} must be a positive finite timeout")


class WorkerError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class WorkerState(StrEnum):
    STOPPED = "STOPPED"
    STARTING = "STARTING"
    READY = "READY"
    DEGRADED = "DEGRADED"
    FAILED = "FAILED"
    STOPPING = "STOPPING"


@dataclass(frozen=True)
class WorkerSpec:
    worker_id: str
    command: tuple[str, ...]
    cwd: str | Path | None = None
    env: dict[str, str] = field(default_factory=dict)
    startup_timeout_sec: float = 5.0
    heartbeat_timeout_sec: float = 2.0
    stop_timeout_sec: float = 1.0
    restart_limit: int = 3
    restart_window_sec: float = 60.0

    def __post_init__(self) -> None:
        if (
            not self.worker_id
            or len(self.worker_id) > 128
            or any(ord(character) < 0x20 for character in self.worker_id)
        ):
            raise ValueError("worker_id must contain 1..128 printable characters")
        if not self.command or any(not item for item in self.command):
            raise ValueError("worker command must contain at least one non-empty argument")
        for name in (
            "startup_timeout_sec",
            "heartbeat_timeout_sec",
            "stop_timeout_sec",
            "restart_window_sec",
        ):
            _check_timeout(name, getattr(self, name))
        if (
            isinstance(self.restart_limit, bool)
            or not isinstance(self.restart_limit, int)
            or self.restart_limit < 0
        ):
            raise ValueError("restart_limit must be a non-negative integer")


@dataclass
class _Worker:
    spec: WorkerSpec
    state: WorkerState = WorkerState.STOPPED
    process: subprocess.Popen[str] | None = None
    generation: int = 0
    connection_id: str | None = None
    started_at_monotonic: float | None = None
    last_heartbeat_monotonic: float | None = None
    last_error: str | None = None
    restart_times: deque[float] = field(default_factory=deque)
    desired_running: bool = False
    startup: Future[dict[str, Any]] = field(default_factory=Future)
    retired: threading.Event = field(default_factory=threading.Event)
    invalidated: bool = False
    stderr_tail: deque[str] = field(default_factory=lambda: deque(maxlen=20))

    def to_dict(self) -> dict[str, Any]:
        process = self.process
        now = time.monotonic()
        heartbeat_age_ms = (
            None
            if self.last_heartbeat_monotonic is None
            else max(0.0, (now - self.last_heartbeat_monotonic) * 1000.0)
        )
        return {
            "worker_id": self.spec.worker_id,
            "state": self.state.value,
            "pid": process.pid if process is not None and process.poll() is None else None,
            "generation": self.generation,
            "connection_id": self.connection_id,
            "desired_running": self.desired_running,
            "heartbeat_age_ms": (
                round(heartbeat_age_ms, 3) if heartbeat_age_ms is not None else None
            ),
            "restart_count_window": len(self.restart_times),
            "restart_limit": self.spec.restart_limit,
            "last_error": self.last_error,
            "stderr_tail": list(self.stderr_tail),
        }


class WorkerManager:
    """Own worker process lifecycles; never resumes an old worker connection."""

    def __init__(
        self,
        *,
        monitor_interval_sec: float = 0.05,
        on_generation_change: Callable[[str, str | None, str], None] | None = None,
    ) -> None:
        _check_timeout("monitor_interval_sec", monitor_interval_sec)
        self.monitor_interval_sec = max(0.01, monitor_interval_sec)
        self._on_generation_change = on_generation_change
        self._on_disconnect: Callable[[str, str, str], None] | None = None
        self._workers: dict[str, _Worker] = {}
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._started = False

    def bind_disconnect(self, callback: Callable[[str, str, str], None]) -> None:
        """Give one daemon ownership of connection-loss handling before startup."""
        with self._lock:
            if self._on_disconnect is not None or self._started:
                raise WorkerError("WORKER_ALREADY_BOUND", "Worker manager is already in use")
            self._on_disconnect = callback

    def register(self, spec: WorkerSpec) -> None:
        with self._lock:
            if spec.worker_id in self._workers:
                raise WorkerError("WORKER_EXISTS", f"Worker {spec.worker_id!r} already exists")
            self._workers[spec.worker_id] = _Worker(spec=spec)

    def start(self) -> None:
        with self._lock:
            if self._stop.is_set():
                raise WorkerError("WORKER_CLOSED", "Worker manager is closed")
            self._started = True

    def start_worker(self, worker_id: str, *, wait_ready: bool = True) -> dict[str, Any]:
        generation_change: tuple[str, str | None, str] | None = None
        with self._lock:
            self.start()
            worker = self._get(worker_id)
            if worker.process is None:
                generation_change = self._spawn_locked(
                    worker,
                    is_restart=worker.generation > 0,
                )
            elif (
                worker.state in (WorkerState.STOPPING, WorkerState.FAILED)
                or worker.process.poll() is not None
            ):
                raise WorkerError("WORKER_STOPPING", "Previous connection is being retired")
            elif worker.state is not WorkerState.STARTING:
                return worker.to_dict()
            process = worker.process
            startup = worker.startup
            snapshot = worker.to_dict()
            deadline = (worker.started_at_monotonic or 0.0) + worker.spec.startup_timeout_sec
        if generation_change is not None:
            self._notify_generation_change(*generation_change)
        if not wait_ready:
            return snapshot
        # The result belongs to this launch even when the waiting caller is
        # descheduled through a complete failure and replacement.
        try:
            reply = startup.result(timeout=max(0, deadline - time.monotonic()))
        except TimeoutError:
            self._retire(worker, process, "worker startup heartbeat timed out", timeout=True)
            reply = startup.result(timeout=0)
        return {**reply, "stderr_tail": list(reply["stderr_tail"])}

    def stop_worker(self, worker_id: str) -> dict[str, Any]:
        with self._lock:
            worker = self._get(worker_id)
            worker.desired_running = False
            process = worker.process
            retired = worker.retired
        self._retire(worker, process, "worker stopped by supervisor")
        if process is not None and not retired.wait(
            min(threading.TIMEOUT_MAX, 2 * worker.spec.stop_timeout_sec + 1)
        ):
            raise WorkerError("WORKER_STOP_PENDING", "Worker termination is still pending")
        with self._lock:
            if worker.process is not None and worker.process is not process:
                raise WorkerError("WORKER_REPLACED", "Worker changed while stop was pending")
            if process is not None and worker.process is process:
                raise WorkerError("WORKER_STOP_FAILED", "Worker termination is unconfirmed")
            worker.state = WorkerState.STOPPED
            worker.connection_id = None
            return worker.to_dict()

    def restart_worker(self, worker_id: str) -> dict[str, Any]:
        self.stop_worker(worker_id)
        return self.start_worker(worker_id)

    def get_status(self, worker_id: str) -> dict[str, Any]:
        with self._lock:
            return self._get(worker_id).to_dict()

    def status(self) -> dict[str, Any]:
        with self._lock:
            workers = [worker.to_dict() for worker in self._workers.values()]
        return {
            "registered": len(workers),
            "ready": sum(item["state"] == WorkerState.READY.value for item in workers),
            "failed": sum(item["state"] == WorkerState.FAILED.value for item in workers),
            "workers": workers,
        }

    def close(self) -> None:
        with self._lock:
            self._stop.set()
            worker_ids = list(self._workers)
        for worker_id in worker_ids:
            try:
                self.stop_worker(worker_id)
            except Exception:  # noqa: BLE001
                logger.exception("failed to stop Adapter worker %s", worker_id)

    def _spawn_locked(
        self,
        worker: _Worker,
        *,
        is_restart: bool,
    ) -> tuple[str, str | None, str]:
        now = time.monotonic()
        self._prune_restart_times(worker, now)
        if is_restart:
            if len(worker.restart_times) >= worker.spec.restart_limit:
                worker.state = WorkerState.FAILED
                worker.desired_running = False
                worker.last_error = "restart budget exhausted"
                raise WorkerError(
                    "WORKER_RESTART_EXHAUSTED",
                    f"Worker {worker.spec.worker_id!r} exhausted its restart budget",
                )
            worker.restart_times.append(now)
        old_connection_id = worker.connection_id
        environment = os.environ.copy()
        environment.update(worker.spec.env)
        try:
            process = subprocess.Popen(
                worker.spec.command,
                cwd=str(worker.spec.cwd) if worker.spec.cwd is not None else None,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                close_fds=True,
                start_new_session=True,
            )
        except OSError as exc:
            worker.state = WorkerState.FAILED
            worker.desired_running = False
            worker.last_error = f"spawn failed: {exc}"[:512]
            raise WorkerError("WORKER_SPAWN_FAILED", worker.last_error) from exc
        worker.process = process
        worker.desired_running = True
        worker.generation += 1
        new_connection_id = f"worker_{uuid.uuid4().hex}"
        worker.connection_id = new_connection_id
        worker.started_at_monotonic = time.monotonic()
        worker.last_heartbeat_monotonic = None
        worker.last_error = None
        worker.state = WorkerState.STARTING
        worker.startup = Future()
        worker.retired = threading.Event()
        worker.invalidated = False
        worker.stderr_tail.clear()
        # Independent retirement waits isolate slow process groups.
        for role, target in (
            ("stdout", self._read_stdout),
            ("stderr", self._read_stderr),
            ("monitor", self._monitor_loop),
        ):
            threading.Thread(
                target=target,
                args=(worker, process),
                name=f"rosclawd-{worker.spec.worker_id}-{role}",
                daemon=True,
            ).start()
        return worker.spec.worker_id, old_connection_id, new_connection_id

    def _read_stdout(self, worker: _Worker, process: subprocess.Popen[str]) -> None:
        stream = process.stdout
        assert stream is not None
        reason = "worker health channel closed"
        while line := stream.readline(MAX_WORKER_LINE_BYTES + 1):
            if len(line.encode("utf-8")) > MAX_WORKER_LINE_BYTES or not line.endswith("\n"):
                reason = "worker protocol line exceeded size limit"
                break
            try:
                message = json.loads(line)
            except (ValueError, RecursionError):
                reason = "worker emitted invalid JSON protocol message"
                break
            if (
                not isinstance(message, dict)
                or message.get("protocol_version") != WORKER_PROTOCOL_VERSION
                or message.get("type") not in ("ready", "heartbeat", "degraded")
            ):
                reason = "worker emitted unsupported protocol message"
                break
            with self._lock:
                if worker.process is not process or worker.state in (
                    WorkerState.STOPPING,
                    WorkerState.FAILED,
                ):
                    return
                now = time.monotonic()
                if now >= self._deadline(worker):
                    reason = "worker heartbeat timed out"
                    break
                worker.last_heartbeat_monotonic = now
                if worker.invalidated:
                    continue
                if message["type"] == "degraded":
                    worker.state = WorkerState.DEGRADED
                    worker.last_error = str(message.get("reason", "worker degraded"))[:512]
                    reason = worker.last_error
                    connection = self._invalidate_locked(worker)
                elif message["type"] == "ready" or worker.state is WorkerState.STARTING:
                    worker.state = WorkerState.READY
                    worker.last_error = None
                    if not worker.startup.done():
                        worker.startup.set_result(worker.to_dict())
                    continue
                else:
                    continue
            self._notify_loss(worker, connection, reason)
            reason = "worker health channel closed"
        self._retire(worker, process, reason)

    def _read_stderr(self, worker: _Worker, process: subprocess.Popen[str]) -> None:
        stream = process.stderr
        if stream is None:
            return
        while line := stream.readline(512):
            with self._lock:
                if worker.process is not process:
                    return
                worker.stderr_tail.append(line.rstrip()[:512])

    def _monitor_loop(self, worker: _Worker, process: subprocess.Popen[str]) -> None:
        while not self._stop.wait(self.monitor_interval_sec):
            with self._lock:
                if (
                    worker.process is not process
                    or not worker.desired_running
                    or worker.state is WorkerState.STOPPING
                ):
                    return
                code = process.poll()
                if code is None and time.monotonic() < self._deadline(worker):
                    continue
            reason = (
                f"worker exited with status {code}"
                if code is not None
                else "worker heartbeat timed out"
            )
            self._retire(worker, process, reason)
            return

    @staticmethod
    def _deadline(worker: _Worker) -> float:
        if not worker.startup.done():
            return (worker.started_at_monotonic or 0.0) + worker.spec.startup_timeout_sec
        return (worker.last_heartbeat_monotonic or 0.0) + worker.spec.heartbeat_timeout_sec

    def _invalidate_locked(self, worker: _Worker) -> str | None:
        if worker.invalidated or self._stop.is_set():
            return None
        worker.invalidated = True
        return worker.connection_id

    def _notify_loss(self, worker: _Worker, connection: str | None, reason: str) -> None:
        if connection is not None and self._on_disconnect is not None:
            try:
                self._on_disconnect(worker.spec.worker_id, connection, reason)
            except Exception:
                logger.exception("Adapter disconnect callback failed for %s", worker.spec.worker_id)
                with self._lock:
                    if worker.connection_id == connection:
                        worker.desired_running = False

    def _retire(
        self,
        worker: _Worker,
        process: subprocess.Popen[str] | None,
        reason: str,
        *,
        timeout: bool = False,
    ) -> None:
        """Claim exactly one generation before callbacks or process I/O."""
        with self._lock:
            if (
                process is None
                or worker.process is not process
                or worker.state is WorkerState.STOPPING
            ):
                return
            if timeout and worker.startup.done():
                return
            worker.retired.clear()
            worker.state = WorkerState.STOPPING
            worker.last_error = reason
            if not worker.startup.done():
                expired = time.monotonic() >= self._deadline(worker)
                code = "WORKER_START_TIMEOUT" if expired else "WORKER_START_INTERRUPTED"
                worker.startup.set_exception(WorkerError(code, reason))
            connection = self._invalidate_locked(worker)
        # Notify on loss even if no replacement can be started. The daemon stop
        # path must run outside this lock and before potentially blocking reap.
        self._notify_loss(worker, connection, reason)
        try:
            self._terminate(worker, process)
        except (OSError, subprocess.TimeoutExpired) as exc:
            # Keep the handle for manual stop. A second writer cannot be launched.
            with self._lock:
                worker.state = WorkerState.FAILED
                worker.desired_running = False
                worker.last_error = f"worker termination not confirmed: {exc}"[:512]
                worker.retired.set()
            return
        with self._lock:
            worker.retired.set()
            worker.process = None
            if not worker.desired_running or self._stop.is_set():
                worker.desired_running = False
                worker.state = WorkerState.STOPPED
                worker.connection_id = None
                return
            try:
                change = self._spawn_locked(worker, is_restart=True)
            except WorkerError:
                return
        self._notify_generation_change(*change)

    @staticmethod
    def _terminate(worker: _Worker, process: subprocess.Popen[str] | None) -> None:
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=worker.spec.stop_timeout_sec)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            process.wait(timeout=worker.spec.stop_timeout_sec)

    def _notify_generation_change(
        self,
        worker_id: str,
        old_connection_id: str | None,
        new_connection_id: str,
    ) -> None:
        callback = self._on_generation_change
        if callback is None:
            return
        try:
            callback(worker_id, old_connection_id, new_connection_id)
        except Exception:  # noqa: BLE001
            logger.exception("Adapter worker generation callback failed for %s", worker_id)

    @staticmethod
    def _prune_restart_times(worker: _Worker, now: float) -> None:
        cutoff = now - worker.spec.restart_window_sec
        while worker.restart_times and worker.restart_times[0] < cutoff:
            worker.restart_times.popleft()

    def _get(self, worker_id: str) -> _Worker:
        worker = self._workers.get(worker_id)
        if worker is None:
            raise WorkerError("WORKER_NOT_FOUND", f"Worker {worker_id!r} is not registered")
        return worker


__all__ = [
    "MAX_WORKER_LINE_BYTES",
    "WORKER_PROTOCOL_VERSION",
    "WorkerError",
    "WorkerManager",
    "WorkerSpec",
    "WorkerState",
]
