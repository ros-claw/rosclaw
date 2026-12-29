"""Read one logical recording in JsonlWriter order, including its active tail."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rosclaw.contracts.common import recording_domain
from rosclaw.utils.files import (
    check_json_fields,
    parse_json_object,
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


def recording_fingerprint(path: Path) -> tuple[str, int]:
    """Hash all bytes in writer order, including rotated parts and any empty tail."""
    digest = hashlib.sha256()
    size = 0
    parts = recording_parts(path)
    for part in parts:
        with regular_file(part.absolute(), None) as (handle, length):
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
            size += length
    if parts != recording_parts(path):
        raise ValueError("recording changed while hashing")
    return digest.hexdigest(), size


def recording_lines(
    path: Path, *, on_line: Callable[[bytes], object] | None = None,
) -> Iterator[tuple[Path, int, str]]:
    parts = recording_parts(path)
    for part in parts:
        with regular_file(part.absolute(), None) as (handle, _):
            for number, raw in enumerate(handle, 1):
                if on_line is not None:
                    on_line(raw)
                line = raw.decode("utf-8")
                if line.strip():
                    yield part, number, line
    if parts != recording_parts(path):
        raise ValueError("recording changed while reading")


# Quality diagnostics must see NaN/Inf to count them, but must never choose
# between two declarations of the same task, event or measurement.
_DIAGNOSTIC_DECODER = json.JSONDecoder(object_pairs_hook=unique_json_fields)


def iter_recording_events(
    path: Path, *, on_line: Callable[[bytes], object] | None = None, strict_numbers: bool = True
) -> Iterator[dict[str, Any]]:
    """Optionally hash the input as it is read, independent of segment boundaries."""
    decode = parse_json_value if strict_numbers else _DIAGNOSTIC_DECODER.decode
    for part, number, line in recording_lines(path, on_line=on_line):
        try:
            event = decode(line)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"{part.name} line {number}: invalid JSON") from exc
        if not isinstance(event, dict):
            raise ValueError(f"{part.name} line {number}: event is not an object")
        yield event


class RecordingIdentityError(ValueError):
    """Automatic retries must not erase the recording scope of a failed notification."""


MIGRATION_FORMAT = "practice.migration.1.3.v1"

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
    resolved = event_identity(recording_identity(identity, declarations), vars(event), seen)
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


def event_identity(
    identity: dict[str, str | None], event: Mapping[str, Any], seen: set[str],
) -> dict[str, str | None]:
    """Claims inside a failure or response must identify the same observation."""
    if not isinstance(event, dict):
        raise RecordingIdentityError("expected an event object")
    declarations = [event]
    if event.get("event_type") in ("failure_event", "how_intervention_event"):
        payload = event.get("payload")
        if not isinstance(payload, dict):
            raise RecordingIdentityError("missing failure or intervention payload")
        declarations.append(payload)
        for key in ("body_id", "trace_id", "action_id"):
            value = payload.get(key)
            if value is not None and (
                not isinstance(value, str) or not value.strip() or event.get(key) not in (None, value)
            ):
                raise RecordingIdentityError(f"conflicting {key} on observation")
    resolved = recording_identity(identity, declarations)
    if "event_id" in event:
        check_event_id(event["event_id"], seen)
    return resolved


def _identifier(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("invalid recording identifier")
    return value


@dataclass
class IncidentLinks:
    """Remember compact provenance only. Never retain sensor payloads in this index."""

    origins: dict[str, tuple[str | None, str | None, int | None]] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    responses: set[str] = field(default_factory=set)

    def observe(self, event: dict[str, Any], primary: str | None) -> str | None:
        payload = event.get("payload", {})
        trace = event.get("trace_id")
        when = event.get("timestamp_ns")
        eid = event.get("event_id")
        kind = event.get("event_type")
        body = event.get("body_id")
        if body is not None:
            _identifier(body)
        if trace is not None:
            _identifier(trace)
        if when is not None and type(when) is not int:
            raise ValueError("invalid incident timestamp")
        if kind in ("physical_feedback_event", "contact_event", "failure_event", "how_intervention_event"):
            if not isinstance(payload, dict):
                raise ValueError("invalid observation payload")
            for key, expected in (("body_id", body), ("trace_id", trace)):
                declared = payload.get(key)
                if declared is not None and expected not in (None, _identifier(declared)):
                    raise ValueError("inconsistent observation identity")
            body = body or payload.get("body_id")
            trace = trace or payload.get("trace_id")
        body = body or primary
        if kind in ("failure_event", "how_intervention_event"):
            refs = payload.get("evidence_refs", [])
            if not isinstance(refs, list) or len({_identifier(r) for r in refs}) != len(refs):
                raise ValueError("invalid incident references")
            fid = payload.get("failure_id")
            if kind == "failure_event":
                # Older anonymous observations have a deterministic SQL ID but cannot
                # serve as the named antecedent of an intervention.
                if fid is not None:
                    if _identifier(fid) in self.failures:
                        raise ValueError("ambiguous failure identifier")
                    self.failures[fid] = _identifier(eid)
            else:
                response = _identifier(payload.get("intervention_id"))
                origin = self.failures.get(_identifier(fid))
                if not origin or response in self.responses or (refs and origin not in refs):
                    raise ValueError("unlinked or duplicated intervention")
                self.responses.add(response)
                refs = refs or [origin]
            for ref in refs:
                prior = self.origins.get(ref)
                if not prior or prior[:2] != (body, trace) or (
                    prior[2] is not None and when is not None and prior[2] > when
                ):
                    raise ValueError("invalid incident evidence origin")
        if eid:
            self.origins[eid] = (body, trace, when)
        return body


def check_wire_event(
    event: dict[str, Any], *, legacy_clocks: bool = False, sequence: int | None = None,
) -> None:
    """Validate declared v1 wire data without generating missing IDs or clocks."""
    from rosclaw.practice.schemas import SCHEMA_VERSION, PracticeEventEnvelope

    if sequence is None and "schema_version" not in event:
        return
    if event.get("schema_version") != SCHEMA_VERSION:
        raise RecordingIdentityError("invalid practice event schema")
    if not {"event_id", "timestamp_utc", "timestamp_ns"} <= event.keys():
        raise RecordingIdentityError("incomplete practice event")
    try:
        frame = PracticeEventEnvelope.model_validate(event, strict=True)
        if sequence is not None and frame.sequence_id != sequence:
            raise ValueError("inconsistent event sequence")
        if not legacy_clocks and frame.utc_nanoseconds() != frame.timestamp_ns:
            raise ValueError("inconsistent log time")
    except ValueError as exc:
        raise RecordingIdentityError("invalid practice event or clock") from exc


def migrated_clocks(manifest: dict[str, Any]) -> bool:
    # The migration descriptor is never a switch on an arbitrary event/fixture.
    legacy = manifest.get("legacy_source")
    if legacy is None:
        return False
    if (
        not isinstance(legacy, dict)
        or legacy.get("format") != MIGRATION_FORMAT
        or "evidence_domain" in manifest
        or not isinstance(legacy.get("stream"), dict)
    ):
        raise RecordingIdentityError("invalid legacy recording descriptor")
    return True


def validate_recording_scope(
    header: dict[str, Any], events: list[dict[str, Any]], *sources: dict[str, Any],
) -> dict[str, str | None]:
    """One event stream may fill sparse identity fields, never switch their values."""
    seen: set[str] = set()
    # Multi-body recordings are supported, but there is only one primary body.
    primary = None
    for source in (header, *sources):
        body = source.get("body_id")
        if body is not None:
            if not isinstance(body, str) or not body.strip() or primary not in (None, body):
                raise RecordingIdentityError("invalid or mixed recording body_id")
            primary = body
    identity = recording_identity(manifest_identity(header), (manifest_identity(s) for s in sources))
    for event in events:
        identity = event_identity(identity, event, seen)
    return identity


def recording_outcome(outcome: str | None) -> str:
    """Return a canonical outcome string for storage and schema validation.

    Unknown or empty values are preserved as ``unknown``.  ``FAILED`` is
    mapped to ``failure`` because :class:`EpisodeSummaryPayload` expects the
    latter literal.
    """
    if not outcome:
        return "unknown"
    upper = outcome.upper()
    if upper == "SUCCESS":
        return "success"
    if upper == "FAILED":
        return "failure"
    if upper == "PARTIAL":
        return "partial"
    if upper == "UNKNOWN":
        return "unknown"
    return outcome.lower()


def validate_outcome(
    practice: dict[str, Any], session: dict[str, Any], episode: dict[str, Any],
) -> None:
    """Accept the recorder and coordinator spellings, never an inconsistent result."""
    outcome = practice.get("outcome")
    if not isinstance(outcome, str):
        raise RecordingIdentityError("missing recording outcome")
    expected = recording_outcome(outcome)
    if expected not in {"success", "failure", "partial", "unknown"} or any(
        not isinstance(value, str) or recording_outcome(value) != expected
        for value in (session.get("outcome"), episode.get("outcome"))
    ) or episode.get("success") is not (expected == "success"):
        raise RecordingIdentityError("recording outcome disagrees with session or episode")


def _check_result(
    practice: dict[str, Any], manifest: dict[str, Any], episode: dict[str, Any],
) -> None:
    status = manifest.get("status")
    if (
        manifest.get("schema_version") != "practice.manifest.v1"
        or episode.get("schema_version") != "practice.episode.v1"
        or not isinstance(status, dict)
        or any(
            "outcome" not in doc or "reward" not in doc
            or doc["outcome"] != practice["outcome"]
            or isinstance(doc["reward"], bool) or doc["reward"] != practice.get("reward")
            for doc in (status, episode)
        )
        or status.get("failure_labels") != episode.get("failure_labels")
    ):
        raise RecordingIdentityError("inconsistent or missing recording result")


class RecordingStream:
    """Validate a single logical stream against the locally bound headers.

    Callers must exhaust the iterator before using or publishing derived results.
    Rotated segments and the active tail share the same identity and event IDs.
    """

    def __init__(self, practice: dict[str, Any], *, expect_manifest: bool = True):
        self.path = Path(practice["events_jsonl_path"])
        directory = self.path.parent.parent
        docs = [practice]
        self.legacy = False
        manifest_path = directory / "manifest.yaml"
        episode_path = directory / "episode.json"
        seals = practice.get("seals", {})
        self.manifest: dict[str, Any] = {}
        self.episode: dict[str, Any] = {}
        raw: dict[str, bytes] = {}
        if expect_manifest and (manifest_path.exists() or manifest_path.is_symlink()):
            raw["manifest"] = _manifest_bytes(manifest_path)
            self.manifest = _parse_manifest(raw["manifest"])
            docs.append(self.manifest)
            self.legacy = migrated_clocks(self.manifest)
        if episode_path.exists() or episode_path.is_symlink():
            raw["episode_json"] = _manifest_bytes(episode_path)
            self.episode = parse_json_object(raw["episode_json"])
            docs.append(self.episode)
        self.identity = validate_recording_scope(practice, [], *docs[1:])
        self.header = practice if practice.get("session_id") else docs[-1]
        self.domain = recording_domain(self.header, *docs[1:])
        self.seal = seals.get("events_jsonl")
        # A missing catalog cannot turn a recorder session into a loose legacy export.
        if not practice.get("session_id") and (
            self.manifest.get("session_id") or self.episode.get("session_id")
        ):
            raise RecordingIdentityError("missing recording session in catalog")
        if self.seal and expect_manifest:
            _check_result(practice, self.manifest, self.episode)
            for key, content in raw.items():
                if (hashlib.sha256(content).hexdigest(), len(content)) != seals.get(key):
                    raise RecordingIdentityError(f"{key} disagrees with recording seal")
        self.events_sha256 = ""
        self.expected = None
        for doc in docs:
            count = doc.get("event_count")
            if count is None:
                continue
            if type(count) is not int or count < 0 or self.expected not in (None, count):
                raise RecordingIdentityError("inconsistent recording event count")
            self.expected = count

    def events(
        self, *, on_line: Callable[[bytes], object] | None = None,
    ) -> Iterator[dict[str, Any]]:
        count = 0
        seen: set[str] = set()
        digest = hashlib.sha256()
        size = 0

        def account(line: bytes) -> None:
            nonlocal size
            digest.update(line)
            size += len(line)
            if on_line is not None:
                on_line(line)

        for event in iter_recording_events(self.path, on_line=account):
            count += 1
            recording_domain(self.header, event.get("quality", {}))
            self.identity = event_identity(self.identity, event, seen)
            check_wire_event(
                event, legacy_clocks=self.legacy, sequence=count if self.seal else None,
            )
            yield event
        if self.expected is not None and count != self.expected:
            raise RecordingIdentityError("recording event count mismatch")
        self.events_sha256 = digest.hexdigest()
        if self.seal is not None and (self.events_sha256, size) != self.seal:
            raise RecordingIdentityError("recording does not match sealed event stream")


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
