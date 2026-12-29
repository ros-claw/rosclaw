"""Helpers for loading recorded Practice episode evidence.

Practice v1 callers addressed episodes by ``sessions/{episode_id}``.  The v2
recorder stores raw events under ``sessions/{practice_id}`` and links
``episode_id`` through the SQLite catalog.  This module keeps that compatibility
logic in one place for Memory, Know, and How.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rosclaw.contracts.common import recording_domain
from rosclaw.practice.config import resolve_data_root
from rosclaw.practice.schemas import (
    SCHEMA_VERSION,
    FailureEventPayload,
    HowInterventionPayload,
    PracticeEventEnvelope,
)
from rosclaw.practice.storage.catalog import PracticeCatalog
from rosclaw.practice.storage.events import (
    IncidentLinks,
    RecordingStream,
    check_wire_event,
    iter_recording_events,
    migrated_clocks,
    read_recording_manifest,
    recording_identity,
    validate_recording_domain,
    validate_recording_scope,
)
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.utils.files import read_json_object


@dataclass
class PracticeEpisodeEvidence:
    """Resolved episode evidence and source paths."""

    data_root: Path
    query_episode_id: str
    session_dir: Path | None = None
    episode_path: Path | None = None
    manifest_path: Path | None = None
    events_path: Path | None = None
    provider_path: Path | None = None
    episode: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    provider: dict[str, Any] | None = None
    session: dict[str, Any] | None = None
    practice: dict[str, Any] | None = None
    found: bool = True
    reason: str | None = None
    errors: list[str] = field(default_factory=list)
    scope: dict[str, str | None] = field(default_factory=dict)
    evidence_domain: str = "UNKNOWN"

    def body_events(self, body_id: str) -> list[dict[str, Any]]:
        """Validate references before filtering. A second body may own a different incident."""
        if not self.found or not body_id:
            return []
        primary = self.episode.get("body_id") or self.episode.get("robot_id")
        links = IncidentLinks()
        try:
            return [ev for ev in self.events if links.observe(ev, primary) == body_id]
        except ValueError:
            return []

    @property
    def event_count(self) -> int:
        return len(self.events)

    @property
    def sources(self) -> list[str]:
        sources: set[str] = set()
        for event in self.events:
            source = event.get("source")
            if isinstance(source, str) and source:
                sources.add(source)
        return sorted(sources)


def load_episode_evidence(
    episode_id: str,
    data_root: str | Path | None = None,
) -> PracticeEpisodeEvidence:
    """Load episode summary, raw events, and provider result by episode id."""

    root = resolve_data_root(data_root).absolute()
    layout = PracticeLayout(root)

    try:
        directory = layout.session_dir(episode_id)
        result = _load_from_catalog(layout, episode_id)
        if result is None and directory.exists():
            result = _load_from_paths(layout, episode_id, session_dir=directory)
        if result is None:
            return _unavailable(layout, episode_id, f"session not found: {directory}")
        return result
    except (ValueError, OSError, sqlite3.Error, RecursionError) as exc:
        return _unavailable(layout, episode_id, str(exc))


def _unavailable(
    layout: PracticeLayout, episode_id: str, *errors: str
) -> PracticeEpisodeEvidence:
    # Never expose partial input to How or Know, even when a header parsed successfully.
    return PracticeEpisodeEvidence(
        data_root=layout.data_root,
        query_episode_id=episode_id,
        found=False,
        reason=errors[0],
        errors=list(errors),
    )


def _load_from_paths(
    layout: PracticeLayout,
    query_episode_id: str,
    *,
    session_dir: Path,
    episode_path: Path | None = None,
    manifest_path: Path | None = None,
    events_path: Path | None = None,
    provider_path: Path | None = None,
    session: dict[str, Any] | None = None,
    practice: dict[str, Any] | None = None,
    catalog_episode: dict[str, Any] | None = None,
) -> PracticeEpisodeEvidence:
    episode_path = episode_path or session_dir / "episode.json"
    manifest_path = manifest_path or session_dir / "manifest.yaml"
    events_path = events_path or session_dir / "raw" / "events.jsonl"
    provider_path = provider_path or session_dir / "provider" / "provider_result.json"

    if not session_dir.is_dir():
        raise ValueError(f"session not found: {session_dir}")

    recording = RecordingStream(practice) if practice else None
    if recording:
        manifest = recording.manifest
        has_manifest = bool(manifest)
        episode = recording.episode or manifest
    else:
        has_manifest = manifest_path.exists() or manifest_path.is_symlink()
        manifest = read_recording_manifest(manifest_path) if has_manifest else {}
        episode = (
            read_json_object(episode_path)
            if episode_path.exists() or episode_path.is_symlink() else manifest
        )
    if not episode:
        raise ValueError("missing recording header")
    if episode.get("task") is not None and not isinstance(episode["task"], dict):
        raise ValueError("invalid recording task")

    episode = _merge_catalog_fields(
        episode,
        query_episode_id=query_episode_id,
        catalog_episode=catalog_episode,
        session=session,
        practice=practice,
    )

    events = list(recording.events() if recording else iter_recording_events(events_path))
    if not events:
        raise ValueError("no events in recording")
    provider = (
        read_json_object(provider_path) if provider_path.exists() or provider_path.is_symlink() else None
    )
    if query_episode_id not in (episode["episode_id"], episode.get("practice_id")):
        raise ValueError("episode_id does not match the requested recording")
    documents = [manifest] if has_manifest or session else []
    metadata = session.get("metadata_json") if session else None
    if session:
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("invalid session metadata")
        documents.append(metadata or {})
    domain = validate_recording_domain(episode, events, *documents)
    scope = validate_recording_scope(
        episode, events, manifest, catalog_episode or {}, practice or {}, session or {}, metadata or {},
    )
    if not practice:
        legacy_clocks = migrated_clocks(manifest)
        for event in events:
            check_wire_event(event, legacy_clocks=legacy_clocks)
    if scope["practice_id"] not in (None, session_dir.name):
        raise ValueError("practice_id does not match the recording directory")
    if provider is not None:
        # Model output cannot declare a new owner for the recording.
        recording_identity(scope, [provider])
    for source in (episode, manifest, session or {}):
        count = source.get("event_count")
        if count is not None and (type(count) is not int or count != len(events)):
            raise ValueError("recording event count mismatch")

    return PracticeEpisodeEvidence(
        data_root=layout.data_root,
        query_episode_id=query_episode_id,
        session_dir=session_dir,
        episode_path=episode_path,
        manifest_path=manifest_path,
        events_path=events_path,
        provider_path=provider_path,
        episode=episode,
        events=events,
        provider=provider,
        session=session,
        practice=practice,
        scope=scope,
        evidence_domain=domain,
    )


def _load_from_catalog(
    layout: PracticeLayout,
    episode_id: str,
) -> PracticeEpisodeEvidence | None:
    path = layout.catalog_db_path
    if not path.exists() and not path.is_symlink():
        return None

    with PracticeCatalog.recording_snapshot(layout.data_root, path) as catalog:
        # A practice ID and its episode ID must select the very same record,
        # even when a caller supplies the directory name as the lookup key.
        direct = catalog.get_practice(episode_id)
        target = _as_nonempty_str(direct.get("episode_id")) if direct else None
        target = target or episode_id
        if target != episode_id and (
            catalog.get_episode(episode_id) or catalog.list_practices(episode_id=episode_id, limit=1)
        ):
            raise ValueError("ambiguous practice and episode IDs")
        matches = catalog.list_practices(episode_id=target, limit=2)
        if len(matches) > 1:
            raise ValueError("ambiguous recording for episode")
        practice = direct or (matches[0] if matches else None)
        catalog_episode = catalog.get_episode(target)
        if not practice and not catalog_episode:
            return None
        session_id = _first_present(practice, catalog_episode, key="session_id")
        session = catalog.get_session(session_id) if session_id else None
        if session and not practice:
            practice = catalog.get_practice(session["practice_id"])
        if not practice or (session_id and not session):
            raise ValueError("incomplete recording catalog entry")
        practice_id = practice["practice_id"]
        practice = layout.snapshot_record(catalog, practice_id)
        if practice is None:
            raise ValueError("incomplete recording catalog entry")

    session_dir = layout.session_dir(practice_id)
    directory = layout.session_dir(episode_id)
    if session_dir != directory and (directory.exists() or directory.is_symlink()):
        raise ValueError("ambiguous recording directory")
    episode_path = Path(practice["episode_json_path"])
    manifest_path = Path(practice["manifest_path"])
    events_path = Path(practice["events_jsonl_path"])
    provider_path = layout.provider_dir(practice_id) / "provider_result.json"

    return _load_from_paths(
        layout,
        episode_id,
        session_dir=session_dir,
        episode_path=episode_path,
        manifest_path=manifest_path,
        events_path=events_path,
        provider_path=provider_path,
        session=session,
        practice=practice,
        catalog_episode=catalog_episode,
    )


def _merge_catalog_fields(
    episode: dict[str, Any],
    *,
    query_episode_id: str,
    catalog_episode: dict[str, Any] | None,
    session: dict[str, Any] | None,
    practice: dict[str, Any] | None,
) -> dict[str, Any]:
    merged = dict(episode)
    merged.setdefault("episode_id", query_episode_id)

    for key in ("practice_id", "session_id", "robot_id", "robot_type", "outcome", "reward"):
        value = _first_present(practice, session, catalog_episode, key=key)
        if value is not None and merged.get(key) in (None, ""):
            merged[key] = value

    body_id = _first_present(session, catalog_episode, practice, key="body_id")
    if body_id is not None and merged.get("body_id") in (None, ""):
        merged["body_id"] = body_id

    duration_ms = _first_present(practice, session, catalog_episode, key="duration_ms")
    if duration_ms is not None and merged.get("duration_ms") in (None, ""):
        merged["duration_ms"] = duration_ms

    task = {} if not isinstance(merged.get("task"), dict) else dict(merged["task"])

    for key in ("task_id", "task_name", "skill_id"):
        value = _first_present(practice, catalog_episode, session, key=key)
        if value is not None and task.get(key) in (None, ""):
            task[key] = value
    if task:
        merged["task"] = task

    if catalog_episode and "practice_episode" not in merged:
        merged["practice_episode"] = catalog_episode
    if session and "practice_session" not in merged:
        merged["practice_session"] = session

    return merged


def _as_nonempty_str(value: Any) -> str | None:
    if isinstance(value, str) and value:
        return value
    return None


def _first_present(*records: dict[str, Any] | None, key: str) -> Any:
    for record in records:
        if not record:
            continue
        value = record.get(key)
        if value is not None and value != "":
            return value
    return None


def _failure_key(label: Any) -> str:
    return "_".join(label.casefold().split()) if isinstance(label, str) else ""


def resolved_intervention(
    failure: str, events: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], HowInterventionPayload, str] | None:
    """Resolve one unambiguous, ordered failure and response in the same trace.

    The untyped legacy stream remains available for inspection. It cannot prove
    a recorded recovery without identifiers, timestamps and a direct reference.
    """
    key = _failure_key(failure)
    if not key:
        return None
    incidents = []
    responses = []
    for index, event in enumerate(events):
        kind = event.get("event_type")
        data = event.get("payload")
        if not isinstance(data, dict):
            continue
        if kind == "failure_event":
            incidents.append((index, event, data))
        elif kind == "how_intervention_event":
            responses.append((index, event, data))
    matches = [row for row in incidents if _failure_key(row[2].get("failure_type")) == key]
    if len(matches) != 1:
        return None
    first, observation, observed = matches[0]
    try:
        incident = FailureEventPayload.model_validate(observed, strict=True)
        if not incident.failure_id.strip() or sum(
            row[2].get("failure_id") == incident.failure_id for row in incidents
        ) != 1:
            return None
        linked = [row for row in responses if row[2].get("failure_id") == incident.failure_id]
        if len(linked) != 1:
            return None
        last, response, raw = linked[0]
        action = HowInterventionPayload.model_validate(raw, strict=True)
        if (
            last <= first or action.outcome != "resolved" or not action.intervention_id.strip()
            or not action.description.strip()
            or sum(row[2].get("intervention_id") == action.intervention_id for row in responses) != 1
        ):
            return None
        # Validate wire declarations before Pydantic can supply a new event ID or clock.
        for event in (observation, response):
            if event.get("schema_version") != SCHEMA_VERSION or not all(
                name in event for name in ("event_id", "timestamp_ns", "timestamp_utc")
            ):
                return None
            envelope = PracticeEventEnvelope.model_validate(event, strict=True)
            if envelope.utc_nanoseconds() != envelope.timestamp_ns or not envelope.event_id.strip():
                return None
        if observation["timestamp_ns"] > response["timestamp_ns"]:
            return None
        if observation.get("sequence_id") is not None or response.get("sequence_id") is not None:
            start, end = observation.get("sequence_id"), response.get("sequence_id")
            if type(start) is not int or type(end) is not int or not 0 < start < end:
                return None
        domain = recording_domain(observation.get("quality", {}), response.get("quality", {}))
        recording_identity(observation, [response, observed, raw])
        validate_recording_scope({}, events)
    except ValueError:
        return None

    refs = set(action.evidence_refs)
    if (
        observation["event_id"] not in refs or len(refs) != len(action.evidence_refs)
        or not all(ref.strip() for ref in refs)
    ):
        return None
    cited = [event for event in events[:last] if event.get("event_id") in refs]
    if len(cited) != len(refs):
        return None
    for name in ("practice_id", "session_id", "episode_id", "task_id", "robot_id", "body_id", "trace_id"):
        expected = observation.get(name)
        if not isinstance(expected, str) or not expected.strip():
            return None
        if any(row.get(name) != expected for row in (*cited, response)):
            return None
        if any(row.get(name, expected) != expected for row in (observed, raw)):
            return None
    return observation, response, action, domain
