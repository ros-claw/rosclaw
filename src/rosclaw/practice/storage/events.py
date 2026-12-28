"""Read one logical recording in JsonlWriter order, including its active tail."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rosclaw.utils.files import check_json_fields, parse_json_value, unique_json_fields

if TYPE_CHECKING:
    from rosclaw.practice.config import PracticeSession
    from rosclaw.practice.schemas import PracticeEventEnvelope


def recording_parts(path: Path) -> list[Path]:
    """Check segment numbering before yielding the first line."""
    parts = [part for part in path.parent.glob(path.name + ".*") if part.suffix[1:].isdigit()]
    parts.sort(key=lambda part: int(part.suffix[1:]))
    for index, part in enumerate(parts, start=1):
        if part.name != f"{path.name}.{index:03d}":
            raise ValueError(f"missing or misnumbered recording segment {index:03d}")
    return [*parts, path]


def recording_lines(path: Path) -> Iterator[tuple[Path, int, str]]:
    for part in recording_parts(path):
        with part.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                yield part, number, line


# Quality diagnostics must see NaN/Inf to count them, but must never choose
# between two declarations of the same task, event or measurement.
_DIAGNOSTIC_DECODER = json.JSONDecoder(object_pairs_hook=unique_json_fields)


def iter_recording_events(
    path: Path, *, on_line: Callable[[bytes], object] | None = None, strict_numbers: bool = True
) -> Iterator[dict[str, Any]]:
    """Optionally hash the input as it is read, independent of segment boundaries."""
    decode = parse_json_value if strict_numbers else _DIAGNOSTIC_DECODER.decode
    for part, number, line in recording_lines(path):
        if on_line is not None:
            on_line(line.encode())
        try:
            event = decode(line)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"{part.name} line {number}: invalid JSON") from exc
        if not isinstance(event, dict):
            raise ValueError(f"{part.name} line {number}: event is not an object")
        yield event


class RecordingIdentityError(ValueError):
    """Automatic retries must not erase the recording scope of a failed notification."""


RECORDING_FIELDS = (
    "practice_id",
    "robot_id",
    "session_id",
    "episode_id",
    "task_id",
    "skill_id",
    "tenant_id",
    "project_id",
    "site_id",
    "policy_id",
)


def recording_identity(
    expected: dict[str, Any], events: Iterable[Mapping[str, Any]]
) -> dict[str, str | None]:
    """Merge sparse declarations without letting a later event switch scope."""
    identity = {key: expected.get(key) for key in RECORDING_FIELDS}
    for event in events:
        for key in RECORDING_FIELDS:
            value = event.get(key)
            if value is None:
                continue
            if identity[key] is not None and identity[key] != value:
                raise RecordingIdentityError(f"mixed {key} in recording")
            identity[key] = value
    for key, value in identity.items():
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise RecordingIdentityError(f"invalid {key} in recording")
    return identity


def session_identity(session: PracticeSession) -> dict[str, str | None]:
    """Initialize the same sparse identity used when the closed recording is read."""
    return recording_identity(
        {
            **vars(session),
            "task_id": session.task_id or session.task_name,
            "policy_id": session.metadata.get("policy_id"),
        },
        [],
    )


def bind_recorded_event(
    identity: dict[str, str | None],
    event: PracticeEventEnvelope,
    seen: set[str],
    *declarations: dict[str, Any],
) -> None:
    """Reject conflicting scope before assigning a sequence or changing the event."""
    from rosclaw.practice.schemas import SCHEMA_VERSION

    if event.schema_version != SCHEMA_VERSION:
        raise RecordingIdentityError("invalid practice event schema")
    try:
        check_json_fields(vars(event))
        if (
            type(event.timestamp_ns) is not int
            or not 0 <= event.timestamp_ns < 2**64
            or not isinstance(event.timestamp_utc, str)
            or event.timestamp_ns != event.utc_nanoseconds()
        ):
            raise ValueError("inconsistent event log time")
    except (ValueError, RecursionError) as exc:
        raise RecordingIdentityError("invalid Practice event data or log time") from exc
    resolved = recording_identity(identity, [*declarations, vars(event)])
    check_event_id(event.event_id, seen)
    for key in ("session_id", "episode_id", "task_id", "skill_id", "policy_id"):
        if getattr(event, key) is None:
            setattr(event, key, resolved[key])
    identity.update(resolved)


def manifest_digest(directory: Path) -> str:
    """Use the same exact bytes for practice close and every recovery path."""
    path = directory / "manifest.yaml"
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def manifest_identity(manifest: dict[str, Any]) -> dict[str, str | None]:
    """Interpret legacy nested task fields just once for JSONL and MCAP."""
    task = manifest.get("task") or {}
    if not isinstance(task, dict):
        raise RecordingIdentityError("invalid task in recording manifest")
    declared = dict(manifest)
    for key in ("task_id", "skill_id"):
        if task.get(key) is not None:
            if declared.get(key) not in (None, task[key]):
                raise RecordingIdentityError(f"mixed {key} in manifest")
            declared[key] = task[key]
    if declared.get("task_id") is None and task.get("task_name"):
        name = task["task_name"]
        if not isinstance(name, str) or not name.strip():
            raise RecordingIdentityError("invalid task_name in recording")
        declared["task_id"] = name
    return recording_identity(declared, [])


def check_event_id(value: Any, seen: set[str]) -> None:
    if not isinstance(value, str) or not value.strip() or value in seen:
        raise RecordingIdentityError("invalid or repeated event_id in recording")
    seen.add(value)


def read_session(directory: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return one recording's verified identity and unmodified, ordered events."""
    directory = Path(directory)
    path = directory / "manifest.yaml"
    manifest: dict[str, Any] = {}
    digest = ""
    if path.exists():
        import yaml

        from rosclaw.utils.yaml import load_unique_yaml

        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        try:
            manifest = load_unique_yaml(raw, plain=True)
        except (yaml.YAMLError, TypeError, RecursionError) as exc:
            raise RecordingIdentityError("malformed recording manifest") from exc
        if not isinstance(manifest, dict):
            raise RecordingIdentityError("invalid recording manifest")
    events = list(iter_recording_events(directory / "raw" / "events.jsonl"))
    if not events:
        raise RecordingIdentityError("no events in recording")
    seen: set[str] = set()
    for event in events:
        if "event_id" in event:
            check_event_id(event["event_id"], seen)
    identity = recording_identity(manifest_identity(manifest), events)
    # A composite recording can have telemetry from more than one body.
    body = manifest.get("body_id") or events[0].get("body_id")
    if manifest.get("body_id") and events[0].get("body_id") not in (None, body):
        raise RecordingIdentityError("mixed body_id in recording header")
    return {
        **identity,
        "body_id": body,
        "manifest_hash": digest,
        "fact_verify": manifest.get("fact_verify"),
    }, events
