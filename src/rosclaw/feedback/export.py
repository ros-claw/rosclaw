"""Export local events or prepare a restricted, redacted manual submission."""

from __future__ import annotations

import io
import json
import os
import re
import stat
import tarfile
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, BinaryIO

from rosclaw.utils.files import open_directory

from .config import FeedbackConfig
from .redactor.text_redactor import TextRedactor
from .store import directory_size_mb, event_file_for_date

_CATEGORIES = {
    "failure_stats": "failure_stats",
    "skill_performance": "skill_performance",
    "crash_summary": "crash_reports",
    "human_feedback": "human_feedback",
    "sandbox_block": "sandbox_blocks",
    "provider_performance": "provider_performance",
}
_PRIVATE = re.compile(
    r"pass(word|wd)?|secret|api.?key|token|authorization|credential|cookie|private.?key"
    r"|prompt|attachment|media|mcap|serial|installation.?id|local.?salt",
    re.I,
)
_MAX_INPUT = 64 * 1024 * 1024


class FeedbackExporter:
    """Local export can include raw events. Network submissions never do."""

    def __init__(self, home: Path) -> None:
        self.home = Path(home).absolute()
        self.text_redactor = TextRedactor()

    def export(
        self,
        *,
        days: int = 30,
        redact: bool = False,
        output_path: Path | str | None = None,
    ) -> Path:
        return self.save(self._archive(days, redact)[0], output_path)

    def save(self, data: bytes, output_path: Path | str | None = None) -> Path:
        path = (
            Path(output_path).absolute()
            if output_path is not None
            else self.home / "feedback" / "bundles" / f"feedback_export_{uuid.uuid4().hex}.tar.gz"
        )
        with open_directory(path.parent, create=True) as parent:
            fd = os.open(path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
            except BaseException:
                os.unlink(path.name, dir_fd=parent)
                raise
        return path

    def submission(self, days: int, config: FeedbackConfig) -> tuple[bytes, int]:
        return self._archive(days, True, config)

    def _archive(
        self, days: int, redact: bool, policy: FeedbackConfig | None = None
    ) -> tuple[bytes, int]:
        if type(days) is not int or not 1 <= days <= 366:
            raise ValueError("choose between 1 and 366 days")
        remaining = _MAX_INPUT
        today = datetime.now(UTC)
        manifest = {
            "schema_version": "rosclaw.feedback.export.v1",
            "exported_at": today.isoformat().replace("+00:00", "Z"),
            "days": days,
            "redacted": redact,
        }
        if policy is None:
            manifest["local_size_mb"] = directory_size_mb(
                self.home / "telemetry"
            ) + directory_size_mb(self.home / "feedback")
        result = io.BytesIO()
        feedback_count = 0
        with tarfile.open(fileobj=result, mode="w:gz") as tar:
            for kind in ("telemetry", "feedback"):
                count = 0
                records = io.BytesIO()
                if policy is None or kind == "feedback":
                    for offset in range(days):
                        path = event_file_for_date(self.home, kind, today - timedelta(days=offset))
                        if not path.exists():
                            continue
                        with open_directory(path.parent) as parent:
                            fd = os.open(
                                path.name,
                                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                                dir_fd=parent,
                            )
                        with os.fdopen(fd, "rb") as stream:
                            remaining, n = self._collect(stream, records, remaining, policy, redact)
                            count += n
                if count:
                    self._member(tar, f"{kind}.jsonl", records.getvalue())
                manifest[f"{kind}_event_count"] = count
                if kind == "feedback":
                    feedback_count = count
            self._member(tar, "manifest.json", json.dumps(manifest).encode())
        return result.getvalue(), feedback_count

    def _collect(
        self,
        stream: BinaryIO,
        records: io.BytesIO,
        remaining: int,
        policy: FeedbackConfig | None,
        redact: bool,
    ) -> tuple[int, int]:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("expected a single regular events file")
        count = 0
        while line := stream.readline(remaining + 1):
            remaining -= len(line)
            if remaining < 0:
                raise OverflowError("feedback input too large")
            if not line.strip():
                continue
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError("invalid feedback event")
            if policy is not None:
                event = self._permitted(event, policy)
                if not event:
                    continue
            if redact:
                event = self._redact(event)
            records.write(json.dumps(event, ensure_ascii=False, allow_nan=False).encode() + b"\n")
            count += 1
        return remaining, count

    @staticmethod
    def _permitted(event: dict, config: FeedbackConfig) -> dict:
        category = event.get("category")
        if not isinstance(category, str) or category not in _CATEGORIES:
            return {}
        settings = config.collect.get(_CATEGORIES[category])
        if (
            not isinstance(settings, dict)
            or settings.get("enabled") is not True
            or settings.get("local_only") is not False
            or event.get("local_only", False) is not False
        ):
            return {}
        record = {"category": category}
        if category == "human_feedback" and isinstance(event.get("message"), str):
            record["message"] = event["message"]
        for key in ("count", "success_count", "failure_count", "duration_ms", "rating"):
            if type(event.get(key)) is int and 0 <= event[key] < 2**63:
                record[key] = event[key]
        return record

    def _redact(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text_redactor.redact(value)
        if isinstance(value, list):
            return [self._redact(item) for item in value]
        if isinstance(value, dict):
            return {
                self.text_redactor.redact(k): "[REDACTED]"
                if _PRIVATE.search(k)
                else self._redact(v)
                for k, v in value.items()
            }
        return value

    @staticmethod
    def _member(tar: tarfile.TarFile, name: str, data: bytes) -> None:
        info = tarfile.TarInfo(name=name)
        info.size = len(data)
        info.mode = 0o600
        tar.addfile(info, io.BytesIO(data))
