"""Read one logical recording in JsonlWriter order, including its active tail."""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rosclaw.contracts.common import recording_domain
from rosclaw.utils.files import (
    check_json_fields,
    parse_json_value,
    read_regular_file,
    regular_file,
    unique_json_fields,
)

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
        with regular_file(part.absolute(), None) as (handle, _):
            # Keep the descriptor open for the stability check on exit.
            stream = io.TextIOWrapper(handle, encoding="utf-8")
            try:
                for number, line in enumerate(stream, 1):
                    if line.strip():
                        yield part, number, line
            finally:
                stream.detach()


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


OWNER_FIELDS = ("tenant_id", "project_id", "site_id", "policy_id")
RECORDING_FIELDS = (
    "practice_id",
    "robot_id",
    "session_id",
    "episode_id",
    "task_id",
    "skill_id",
    *OWNER_FIELDS,
)


def owner_fields(source: Mapping[str, Any]) -> dict[str, str]:
    """Keep unscoped v1 recordings sparse, including their historical digests."""
    return {key: source[key] for key in OWNER_FIELDS if source.get(key) is not None}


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
        {**vars(session), "task_id": session.task_id or session.task_name},
        [session.metadata],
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
    for key in ("event_type", "trace_id", "body_id", "action_id", "frame_id", "parent_event_id"):
        value = getattr(event, key, None)
        if value is None and key != "event_type":
            continue
        if not isinstance(value, str) or not value.strip():
            raise RecordingIdentityError(f"invalid {key} on observation")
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
    for key in ("session_id", "episode_id", "task_id", "skill_id", *OWNER_FIELDS):
        if getattr(event, key) is None:
            setattr(event, key, resolved[key])
    identity.update(resolved)


def _manifest_bytes(path: Path) -> bytes:
    return read_regular_file(path.absolute(), max_bytes=8 * 1024 * 1024)


def _parse_manifest(raw: bytes) -> dict[str, Any]:
    import yaml

    from rosclaw.utils.yaml import load_unique_yaml

    try:
        manifest = load_unique_yaml(raw, plain=True)
    except (yaml.YAMLError, TypeError, RecursionError) as exc:
        raise RecordingIdentityError("malformed recording manifest") from exc
    if not isinstance(manifest, dict):
        raise RecordingIdentityError("invalid recording manifest")
    return manifest


def read_recording_manifest(path: Path) -> dict[str, Any]:
    return _parse_manifest(_manifest_bytes(path))


def manifest_digest(directory: Path) -> str:
    """Use the same exact bytes for practice close and every recovery path."""
    path = directory / "manifest.yaml"
    return hashlib.sha256(_manifest_bytes(path)).hexdigest() if path.exists() else ""


def manifest_identity(manifest: dict[str, Any]) -> dict[str, str | None]:
    """Interpret legacy nested task fields just once for JSONL and MCAP."""
    task = manifest.get("task")
    if task is None:
        task = {}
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


def validate_recording_domain(
    header: dict[str, Any], events: list[dict[str, Any]], *documents: dict[str, Any],
) -> str:
    """An event or a derived header cannot promote a fixture to hardware evidence."""
    domain = recording_domain(header, *documents)
    for event in events:
        recording_domain(header, event.get("quality", {}))
    return domain


def validate_recording_scope(
    header: dict[str, Any], events: list[dict[str, Any]], *sources: dict[str, Any],
) -> dict[str, str | None]:
    """One event stream may fill sparse identity fields, never switch their values."""
    seen: set[str] = set()
    for event in events:
        if not isinstance(event, dict):
            raise RecordingIdentityError("expected an event object")
        if "event_id" in event:
            check_event_id(event["event_id"], seen)
    # Multi-body recordings are supported, but there is only one primary body.
    primary = None
    for source in (header, *sources):
        body = source.get("body_id")
        if body is not None:
            if not isinstance(body, str) or not body.strip() or primary not in (None, body):
                raise RecordingIdentityError("invalid or mixed recording body_id")
            primary = body
    identity = recording_identity(manifest_identity(header), (manifest_identity(s) for s in sources))
    return recording_identity(identity, events)


def read_session(directory: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return one recording's verified identity and unmodified, ordered events."""
    directory = Path(directory)
    path = directory / "manifest.yaml"
    manifest: dict[str, Any] = {}
    digest = ""
    if path.exists():
        raw = _manifest_bytes(path)
        digest = hashlib.sha256(raw).hexdigest()
        manifest = _parse_manifest(raw)
    events = list(iter_recording_events(directory / "raw" / "events.jsonl"))
    if not events:
        raise RecordingIdentityError("no events in recording")
    identity = validate_recording_scope(manifest, events)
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
