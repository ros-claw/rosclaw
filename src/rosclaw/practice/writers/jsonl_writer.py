"""JSONL writer for practice events.

Appends ``PracticeEventEnvelope`` records as one JSON object per line.
Supports optional rotation by file size and atomic-ish writes via a temporary
file rename.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, TextIO

from rosclaw.utils.files import check_json_fields


def _encode(record: dict[str, Any]) -> str:
    if not isinstance(record, dict):
        raise ValueError("Practice records must be JSON objects")
    check_json_fields(record)
    return json.dumps(record, ensure_ascii=False, allow_nan=False)


class JsonlWriter:
    """Append-only JSONL writer with optional size-based rotation."""

    def __init__(
        self,
        path: Path | str,
        rotate_mb: float | None = None,
    ):
        self._path = Path(path)
        self._rotate_bytes = int(rotate_mb * 1024 * 1024) if rotate_mb else None
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._file: TextIO | None = None
        self._bytes_written = 0
        self._open()

    @property
    def bytes_written(self) -> int:
        """Total bytes written to the active JSONL file."""
        with self._lock:
            return self._bytes_written

    def _open(self) -> None:
        self._file = open(self._path, "a", encoding="utf-8", newline="")  # noqa: SIM115
        self._bytes_written = self._path.stat().st_size if self._path.exists() else 0

    def write(self, record: dict[str, Any]) -> int:
        """Append one JSON line and return its starting byte offset under the write lock."""
        line = _encode(record) + "\n"
        with self._lock:
            if self._file is None:
                self._open()
            assert self._file is not None
            offset = self._bytes_written
            self._file.write(line)
            self._file.flush()
            self._bytes_written += len(line.encode("utf-8"))
            if self._rotate_bytes and self._bytes_written >= self._rotate_bytes:
                self._rotate()
            return offset

    def _rotate(self) -> None:
        assert self._file is not None
        self._file.close()
        suffix = 1
        while True:
            rotated = self._path.with_suffix(f".jsonl.{suffix:03d}")
            if not rotated.exists():
                self._path.rename(rotated)
                break
            suffix += 1
        self._open()

    def flush(self) -> None:
        with self._lock:
            if self._file is not None:
                self._file.flush()
                os.fsync(self._file.fileno())

    def close(self) -> None:
        with self._lock:
            if self._file is not None:
                try:
                    self.flush()
                finally:
                    self._file.close()
                    self._file = None

    def write_atomic(self, record: dict[str, Any]) -> None:
        """Write a single record atomically using a temp file + rename.

        Useful for small metadata files where rotation is not needed.
        """
        line = _encode(record)
        fd, tmp = tempfile.mkstemp(
            dir=self._path.parent,
            prefix=self._path.name + ".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self._path)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    def __enter__(self) -> JsonlWriter:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
