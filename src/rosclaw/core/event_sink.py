"""Persistent JSONL event sink for the ROSClaw EventBus.

Projects published events into ``<ROSCLAW_HOME>/events/live.jsonl`` for
cross-process dashboard consumers. The stream is best-effort.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

from rosclaw.core.event_bus import Event, EventBus
from rosclaw.core.immutable import freeze
from rosclaw.core.postprocessing import PostprocessingWorker
from rosclaw.firstboot.workspace import resolve_home

logger = logging.getLogger("rosclaw.core.event_sink")


def _summary_text(value: Any, limit: int = 256) -> str | int | float | bool | None:
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return str(value)[:limit]


class JsonlEventSink:
    """Subscribe to all EventBus topics and append events to a JSONL file.

    Args:
        home: ROSClaw workspace root. Defaults to ``ROSCLAW_HOME`` or ``~/.rosclaw``.
        filename: Name of the JSONL file inside ``home/events/``.
        rotate_mb: Rotate the file when it exceeds this size.
        max_archives: Number of recent rotated files to retain.
        queue_capacity: Maximum waiting records in addition to one active write.
    """

    def __init__(
        self,
        home: str | Path | None = None,
        filename: str = "live.jsonl",
        rotate_mb: float = 64.0,
        max_record_mb: float = 1.0,
        *,
        max_archives: int = 4,
        queue_capacity: int = 128,
    ):
        from filelock import FileLock

        filename_value = str(filename)
        if not filename_value or Path(filename_value).name != filename_value:
            raise ValueError("Event sink filename must be a plain file name")
        for name, value in (("rotate_mb", rotate_mb), ("max_record_mb", max_record_mb)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise ValueError(f"{name} must be a finite non-negative number")
        if max_archives < 1:
            raise ValueError("max_archives must be positive")
        self._home = resolve_home(str(home) if home else None)
        self._events_dir = self._home / "events"
        self._path = self._events_dir / filename_value
        self._archive_prefix = self._path.with_suffix(".jsonl").name + "."
        self._write_lock = FileLock(self._events_dir / f".{self._archive_prefix}lock", timeout=0.25)
        self._rotate_bytes = int(rotate_mb * 1024 * 1024)
        self._max_record_bytes = int(max_record_mb * 1024 * 1024)
        self._max_archives = max_archives
        self._needs_record_separator = False
        self._subscription: Any | None = None
        self._worker = PostprocessingWorker(
            "dashboard-event-writer", self._write, queue_capacity=queue_capacity
        )

    def _rotate(self) -> None:
        archives = []
        for path in self._events_dir.iterdir():
            suffix = path.name.removeprefix(self._archive_prefix)
            if suffix != path.name and suffix.isascii() and suffix.isdecimal():
                archives.append((int(suffix), path))
        archives.sort()
        sequence = archives[-1][0] + 1 if archives else 1
        excess = max(0, len(archives) - self._max_archives + 1)
        for _, oldest in archives[:excess]:
            oldest.unlink()
        self._path.rename(self._events_dir / f"{self._archive_prefix}{sequence:03d}")

    def _write(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, default=str)
        encoded_size = len((line + "\n").encode("utf-8"))
        if self._max_record_bytes and encoded_size > self._max_record_bytes:
            payload = record.get("payload")
            original_size = encoded_size
            line = json.dumps(
                {
                    "timestamp": _summary_text(record.get("timestamp")),
                    "topic": _summary_text(record.get("topic")),
                    "source": _summary_text(record.get("source")),
                    "event_id": _summary_text(record.get("event_id")),
                    "trace_id": _summary_text(record.get("trace_id")),
                    "span_id": _summary_text(record.get("span_id")),
                    "parent_span_id": _summary_text(record.get("parent_span_id")),
                    "priority": _summary_text(record.get("priority")),
                    "metadata": {
                        "persistence_truncated": True,
                        "original_size_bytes": original_size,
                    },
                    "payload": {
                        "persistence_truncated": True,
                        "original_size_bytes": original_size,
                        "keys": (
                            [str(key)[:128] for key in list(payload)[:50]]
                            if isinstance(payload, dict)
                            else []
                        ),
                    },
                },
                ensure_ascii=False,
                default=str,
            )
            encoded_size = len((line + "\n").encode("utf-8"))
            if encoded_size > self._max_record_bytes:
                line = json.dumps(
                    {
                        "persistence_truncated": True,
                        "original_size_bytes": original_size,
                    },
                    separators=(",", ":"),
                )
                encoded_size = len((line + "\n").encode("utf-8"))
            logger.warning(
                "Event persistence record exceeded %s bytes and was summarized",
                self._max_record_bytes,
            )

        self._events_dir.mkdir(parents=True, exist_ok=True)
        with self._write_lock:
            self._append(line, encoded_size)

    def _append(self, line: str, encoded_size: int) -> None:
        if self._rotate_bytes and self._path.exists():
            size = self._path.stat().st_size
            encoded_size += int(self._needs_record_separator)
            if size and size + encoded_size > self._rotate_bytes:
                self._rotate()
        try:
            with self._path.open("a", encoding="utf-8") as stream:
                if self._needs_record_separator:
                    # A failed append may have left a fragment. A separator
                    # keeps the next good record readable without rewriting history.
                    stream.write("\n")
                stream.write(line + "\n")
        except OSError:
            self._needs_record_separator = True
            raise
        self._needs_record_separator = False

    def _on_event(self, event: Event) -> None:
        record = {
            "timestamp": getattr(event, "timestamp", None),
            "topic": getattr(event, "topic", None),
            "source": getattr(event, "source", None),
            "event_id": getattr(event, "event_id", None),
            "trace_id": getattr(event, "trace_id", None),
            "span_id": getattr(event, "span_id", None),
            "parent_span_id": getattr(event, "parent_span_id", None),
            "priority": getattr(event, "priority", None),
            "metadata": freeze(event.metadata),
            "payload": freeze(event.payload),
        }
        self._worker.submit(event.event_id, record)

    def attach(self, event_bus: EventBus) -> None:
        """Subscribe to all topics on the given bus."""
        self.detach()
        self._worker.start()
        try:
            event_bus.subscribe("#", self._on_event)
        except Exception:
            self._worker.stop(timeout=0.25)
            raise
        self._subscription = (event_bus, self._on_event)
        logger.info("JsonlEventSink attached to %s", self._path)

    def detach(self) -> None:
        """Unsubscribe from the bus."""
        if self._subscription is not None:
            event_bus, callback = self._subscription
            try:
                event_bus.unsubscribe("#", callback)
            except Exception as exc:  # noqa: BLE001
                logger.debug("EventSink unsubscribe failed: %s", exc)
            self._subscription = None

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait up to timeout seconds for queued writes to finish."""
        return self._worker.drain(timeout)

    def status(self) -> dict[str, Any]:
        return self._worker.status()

    def close(self, timeout: float = 0.25) -> bool:
        self.detach()
        return self._worker.stop(timeout)

    def __enter__(self) -> JsonlEventSink:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
