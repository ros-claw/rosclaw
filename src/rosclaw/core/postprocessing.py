"""Bounded worker for optional, process-local postprocessing."""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable
from typing import Any, Generic, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")


class PostprocessingWorker(Generic[T]):
    """Run one optional job at a time, dropping overflow without caller I/O."""

    def __init__(self, name: str, process: Callable[[T], None], *, queue_capacity: int):
        if queue_capacity < 1:
            raise ValueError("queue_capacity must be positive")
        self._name = name
        self._process = process
        self._capacity = queue_capacity
        self._condition = threading.Condition()
        self._queue: deque[tuple[str, T]] = deque()
        self._worker: threading.Thread | None = None
        self._accepting = False
        self._active = False
        self._completed = 0
        self._failed = 0
        self._last_failure: dict[str, str] | None = None

    def start(self) -> None:
        with self._condition:
            if self._accepting:
                return
            if self._worker is not None and self._worker.is_alive():
                raise RuntimeError(f"{self._name} is still stopping")
            worker = threading.Thread(target=self._run, name=self._name, daemon=True)
            worker.start()
            self._worker = worker
            self._accepting = True

    def submit(self, job_id: str, payload: T) -> bool:
        with self._condition:
            if not self._accepting:
                self._record_failure(job_id, "shutdown")
                return False
            if len(self._queue) >= self._capacity:
                self._record_failure(job_id, "queue_full")
                return False
            self._queue.append((job_id, payload))
            self._condition.notify_all()
            return True

    def drain(self, timeout: float) -> bool:
        """Wait at most timeout seconds for jobs already queued or running."""
        with self._condition:
            return self._condition.wait_for(
                lambda: not self._queue and not self._active, timeout=timeout
            )

    def stop(self, timeout: float) -> bool:
        """Bound the drain, mark abandoned jobs failed, and keep any live worker owned."""
        with self._condition:
            self._accepting = False
            self._condition.notify_all()
            worker = self._worker
        if worker is None:
            return True
        worker.join(timeout=timeout)
        with self._condition:
            if self._worker is not worker:
                return True
            if not worker.is_alive():
                self._worker = None
                return True
            while self._queue:
                job_id, _ = self._queue.popleft()
                self._record_failure(job_id, "shutdown")
            return False

    def status(self) -> dict[str, Any]:
        """Return process-local counters and the most recent failure."""
        with self._condition:
            return {
                "accepting": self._accepting,
                "queue_capacity": self._capacity,
                "queued": len(self._queue),
                "pending": len(self._queue) + int(self._active),
                "completed": self._completed,
                "failed": self._failed,
                "last_failure": self._last_failure.copy() if self._last_failure else None,
            }

    def _record_failure(self, job_id: str, reason: str) -> None:
        self._failed += 1
        self._last_failure = {"job_id": job_id, "reason": reason}

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: bool(self._queue) or not self._accepting)
                if not self._queue:
                    return
                job_id, payload = self._queue.popleft()
                self._active = True
            error = "worker_interrupted"
            try:
                self._process(payload)
                error = None
            except Exception as exc:
                error = type(exc).__name__
            finally:
                with self._condition:
                    if error is None:
                        self._completed += 1
                    else:
                        self._record_failure(job_id, error)
                    self._active = False
                    self._condition.notify_all()
            if error is not None:
                logger.warning("%s failed for %s (%s)", self._name, job_id, error)
