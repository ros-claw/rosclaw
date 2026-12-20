"""Maintenance log — structured JSONL notes and events."""

from __future__ import annotations

import fcntl
import json
import os
import stat
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from itertools import chain
from pathlib import Path
from typing import Any, BinaryIO, Never

from rosclaw.body.registry import BodyRegistryError
from rosclaw.body.safety import FAULT_EVENTS, project_faults
from rosclaw.body.schema import BodyYaml, MaintenanceEvent
from rosclaw.utils.files import open_directory


def _unique(pairs: list[tuple[str, Any]]) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate event field")
    return fields


def _invalid_number(token: str) -> Never:
    raise ValueError("Invalid maintenance number")


def _decode(raw: bytes) -> MaintenanceEvent:
    data = json.loads(raw, object_pairs_hook=_unique, parse_constant=_invalid_number)
    if (
        not isinstance(data, dict)
        or data.get("type")
        not in (
            "note",
            "maintenance",
            "calibration",
            "incident",
            "repair",
            "resolution",
            "inspection",
            "safety",
            "fault",
            "capability_update",
            "render",
            "validation",
            "init",
        )
        or not all(
            isinstance(data.get(k), str) and data[k].strip()
            for k in ("event_id", "time", "body_instance_id", "severity")
        )
        or not all(isinstance(data.get(k, ""), str) for k in ("component", "summary", "message"))
        or not all(isinstance(data.get(k, {}), dict) for k in ("before", "after", "result"))
        or not isinstance(data.get("affects", []), list)
        or not all(isinstance(k, str) and k.strip() for k in data.get("affects", []))
    ):
        raise ValueError("Invalid maintenance record")
    return MaintenanceEvent.from_dict(data)


def _records(stream: BinaryIO, *, strict: bool) -> Iterator[MaintenanceEvent]:
    for number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            if strict and not line.endswith(b"\n"):
                raise ValueError("Torn record")
            yield _decode(line)
        except (TypeError, ValueError, RecursionError) as exc:
            if strict:
                raise BodyRegistryError(f"Invalid maintenance.log record at line {number}") from exc


class MaintenanceLog:
    """Append/read structured maintenance events as JSONL."""

    def __init__(self, log_path: Path):
        self.log_path = log_path

    @contextmanager
    def _locked(self, write: bool) -> Iterator[BinaryIO]:
        path = self.log_path.absolute()
        try:
            with open_directory(path.parent, create=write) as directory:
                flags = os.O_RDWR | os.O_APPEND | os.O_CREAT if write else os.O_RDONLY
                fd = os.open(
                    path.name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=directory
                )
                with os.fdopen(fd, "a+b" if write else "rb") as stream:
                    meta = os.fstat(fd)
                    if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
                        raise BodyRegistryError("Expected a private, regular maintenance.log")
                    # Serialize appenders. A daemon checking a grant must not
                    # wait for a stalled writer or act on a partial record.
                    fcntl.flock(fd, fcntl.LOCK_EX if write else fcntl.LOCK_SH | fcntl.LOCK_NB)
                    yield stream
        except (OSError, ValueError) as exc:
            raise BodyRegistryError("Cannot open or update Body maintenance.log") from exc

    def append(self, event: MaintenanceEvent) -> None:
        """Persist one complete JSON line. Never join it onto a torn tail."""
        try:
            raw = json.dumps(event.to_dict(), allow_nan=False).encode() + b"\n"
            candidate = _decode(raw)
        except (TypeError, ValueError, RecursionError) as exc:
            raise BodyRegistryError("Invalid maintenance event") from exc
        with self._locked(write=True) as stream:
            stream.seek(0, os.SEEK_END)
            if stream.tell():
                stream.seek(-1, os.SEEK_END)
                if stream.read(1) != b"\n":
                    raise BodyRegistryError("Incomplete last line in maintenance.log")
                stream.seek(0)
                first = next(_records(stream, strict=True), None)
                if first and first.body_instance_id != candidate.body_instance_id:
                    raise BodyRegistryError("Maintenance log belongs to another Body")
            if candidate.type in FAULT_EVENTS:
                # Check the exact bytes about to be appended while holding the writer lock.
                stream.seek(0)
                project_faults(
                    BodyYaml(body_instance={"id": candidate.body_instance_id}),
                    chain(_records(stream, strict=True), [candidate]),
                )
            stream.seek(0, os.SEEK_END)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())

    def read_events(
        self,
        limit: int = 1000,
        type_filter: str | None = None,
        *,
        strict: bool = False,
    ) -> list[MaintenanceEvent]:
        """Bound display results. Compilation requests complete, strict history."""
        if not self.log_path.is_symlink() and not self.log_path.exists():
            return []
        events: deque[MaintenanceEvent] = deque(maxlen=limit if limit > 0 else None)
        with self._locked(write=False) as stream:
            for event in _records(stream, strict=strict):
                if type_filter is None or event.type == type_filter:
                    events.append(event)
        return list(events)

    def events_affecting_skills(self) -> list[MaintenanceEvent]:
        """Return all events relevant to a skill recheck."""
        return [e for e in self.read_events(limit=0, strict=True) if e.requires_skill_recheck]

    def write_init_event(
        self,
        body_instance_id: str,
        eurdf_uri: str,
        author: str = "rosclaw",
    ) -> MaintenanceEvent:
        """Write the initial link-eurdf event."""
        event = MaintenanceEvent(
            ts=_utc_now(),
            type="maintenance",
            severity="info",
            author=author,
            body_instance_id=body_instance_id,
            message=f"Initial e-URDF linked: {eurdf_uri}",
            affects=["body"],
            tags=["init"],
            requires_skill_recheck=True,
        )
        self.append(event)
        return event

    def write_update_event(
        self,
        body_instance_id: str,
        change_summary: str,
        affects: list[str],
        author: str = "human",
        reason: str = "",
        event_type: str = "maintenance",
    ) -> MaintenanceEvent:
        """Write a body state update event."""
        event = MaintenanceEvent(
            ts=_utc_now(),
            type=event_type,
            severity="info",
            author=author,
            body_instance_id=body_instance_id,
            message=change_summary + (f" — reason: {reason}" if reason else ""),
            component=affects[0] if affects else "",
            affects=affects,
            tags=["update-state"],
            requires_skill_recheck=_should_recheck(affects),
        )
        self.append(event)
        return event

    def write_fault_event(
        self,
        body_instance_id: str,
        component: str,
        severity: str,
        summary: str,
        fault_id: str,
        author: str = "human",
    ) -> MaintenanceEvent:
        """Write a new fault event."""
        event = MaintenanceEvent(
            ts=_utc_now(),
            type="fault",
            severity=severity,
            author=author,
            body_instance_id=body_instance_id,
            message=f"Fault opened: {summary}",
            summary=summary,
            component=component,
            affects=[component],
            tags=["fault", severity],
            requires_skill_recheck=True,
            before={"status": "ok"},
            after={"status": "fault", "fault_id": fault_id, "severity": severity},
            result={"fault_id": fault_id, "status": "open"},
        )
        self.append(event)
        return event

    def write_resolution_event(
        self,
        body_instance_id: str,
        fault_id: str,
        component: str,
        summary: str,
        author: str = "human",
    ) -> MaintenanceEvent:
        """Write a fault resolution event."""
        event = MaintenanceEvent(
            ts=_utc_now(),
            type="repair",
            severity="info",
            author=author,
            body_instance_id=body_instance_id,
            message=f"Fault resolved: {summary}",
            summary=summary,
            component=component,
            affects=[component],
            tags=["fault", "resolution"],
            requires_skill_recheck=True,
            before={"status": "fault", "fault_id": fault_id},
            after={"status": "ok"},
            result={"fault_id": fault_id, "status": "resolved"},
        )
        self.append(event)
        return event

    def write_render_event(
        self,
        body_instance_id: str,
        reason: str = "",
        author: str = "rosclaw",
    ) -> MaintenanceEvent:
        """Write an EMBODIMENT.md render event."""
        event = MaintenanceEvent(
            ts=_utc_now(),
            type="render",
            severity="info",
            author=author,
            body_instance_id=body_instance_id,
            message="EMBODIMENT.md rendered" + (f": {reason}" if reason else ""),
            summary=reason or "EMBODIMENT.md rendered",
            component="embodiment",
            affects=["embodiment"],
            tags=["render"],
            requires_skill_recheck=False,
            requires_render=True,
            before={},
            after={},
            result={"status": "rendered"},
        )
        self.append(event)
        return event

    def write_calibration_event(
        self,
        body_instance_id: str,
        summary: str,
        before: dict[str, Any] | None = None,
        after: dict[str, Any] | None = None,
        author: str = "human",
    ) -> MaintenanceEvent:
        """Write a calibration update event."""
        event = MaintenanceEvent(
            ts=_utc_now(),
            type="calibration",
            severity="info",
            author=author,
            body_instance_id=body_instance_id,
            message=f"Calibration updated: {summary}",
            summary=summary,
            component="calibration",
            affects=["calibration"],
            tags=["calibration"],
            requires_skill_recheck=True,
            before=before or {},
            after=after or {},
            result={"status": "updated"},
        )
        self.append(event)
        return event

    def write_retrofit_event(
        self,
        body_instance_id: str,
        component: str,
        retrofit_type: str,
        summary: str,
        author: str = "human",
    ) -> MaintenanceEvent:
        """Write a retrofit (hardware modification) event."""
        event = MaintenanceEvent(
            ts=_utc_now(),
            type="maintenance",
            severity="info",
            author=author,
            body_instance_id=body_instance_id,
            message=f"Retrofit ({retrofit_type}): {summary}",
            summary=summary,
            component=component,
            affects=[component],
            tags=["retrofit", retrofit_type],
            requires_skill_recheck=True,
            before={"installed": False},
            after={"installed": True, "retrofit_type": retrofit_type},
            result={"status": "installed"},
        )
        self.append(event)
        return event

    def write_capability_event(
        self,
        body_instance_id: str,
        capability: str,
        action: str,
        reason: str,
        author: str = "human",
    ) -> MaintenanceEvent:
        """Write a capability disable/degrade/enable event."""
        event = MaintenanceEvent(
            ts=_utc_now(),
            type="capability_update",
            severity="warning" if action in ("disable", "degrade") else "info",
            author=author,
            body_instance_id=body_instance_id,
            message=f"Capability {action}d: {capability} — {reason}",
            summary=f"Capability {action}d: {capability}",
            component=capability,
            affects=[capability],
            tags=["capability", action],
            requires_skill_recheck=True,
            before={"capability_state": "unknown"},
            after={"capability_state": action},
            result={"capability": capability, "action": action, "reason": reason},
        )
        self.append(event)
        return event


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _should_recheck(affects: list[str]) -> bool:
    """Heuristic: does this affect list warrant a skill recheck?"""
    if not affects:
        return False
    recheck_keywords = {
        "sensor",
        "camera",
        "actuator",
        "arm",
        "leg",
        "motor",
        "gripper",
        "capability",
        "safety",
        "calibration",
    }
    for affect in affects:
        low = affect.lower()
        if any(kw in low for kw in recheck_keywords):
            return True
    return False
