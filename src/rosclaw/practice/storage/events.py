"""Read one logical recording in JsonlWriter order, including its active tail."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NoReturn


def recording_lines(path: Path) -> Iterator[tuple[Path, int, str]]:
    """Check segment numbering before yielding the first line."""
    parts = [part for part in path.parent.glob(path.name + ".*") if part.suffix[1:].isdigit()]
    parts.sort(key=lambda part: int(part.suffix[1:]))
    for index, part in enumerate(parts, start=1):
        if part.name != f"{path.name}.{index:03d}":
            raise ValueError(f"missing or misnumbered recording segment {index:03d}")
    for part in [*parts, path]:
        with part.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                yield part, number, line


def _reject_nonfinite(value: str) -> NoReturn:
    raise ValueError(f"non-finite JSON number {value}")


_STRICT_DECODER = json.JSONDecoder(parse_constant=_reject_nonfinite)


def iter_recording_events(
    path: Path, *, on_line: Callable[[bytes], object] | None = None, strict_numbers: bool = True
) -> Iterator[dict[str, Any]]:
    """Optionally hash the input as it is read, independent of segment boundaries."""
    decode = _STRICT_DECODER.decode if strict_numbers else json.loads
    for part, number, line in recording_lines(path):
        if on_line is not None:
            on_line(line.encode())
        try:
            event = decode(line)
        except json.JSONDecodeError as exc:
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
    expected: dict[str, Any], events: list[dict[str, Any]]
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


def manifest_digest(directory: Path) -> str:
    """Use the same exact bytes for practice close and every recovery path."""
    path = directory / "manifest.yaml"
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def read_session(directory: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return one recording's verified identity and unmodified, ordered events."""
    directory = Path(directory)
    path = directory / "manifest.yaml"
    manifest: dict[str, Any] = {}
    digest = ""
    if path.exists():
        import yaml

        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        try:
            manifest = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise RecordingIdentityError("malformed recording manifest") from exc
        if not isinstance(manifest, dict):
            raise RecordingIdentityError("invalid recording manifest")
    task = manifest.get("task") or {}
    if not isinstance(task, dict):
        raise RecordingIdentityError("invalid task in recording manifest")
    events = list(iter_recording_events(directory / "raw" / "events.jsonl"))
    if not events:
        raise RecordingIdentityError("no events in recording")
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
    identity = recording_identity(declared, events)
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
