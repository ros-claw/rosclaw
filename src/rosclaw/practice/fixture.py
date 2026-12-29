"""Admit a complete fixture before starting a writer, then verify the closed recording."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from rosclaw.contracts.common import fact_json
from rosclaw.practice.evidence import load_episode_evidence
from rosclaw.practice.ids import generate_episode_id
from rosclaw.practice.recorder import PracticeRecorder
from rosclaw.practice.schemas import PracticeEventEnvelope, utc_from_ns
from rosclaw.practice.storage.events import bind_recorded_event, validate_recording_scope
from rosclaw.practice.storage.layout import generate_practice_id
from rosclaw.runtime.bus import RuntimeBus
from rosclaw.runtime.event import RuntimeEvent
from rosclaw.storage.snapshot_files import _token
from rosclaw.utils.files import read_json_object


class _FixtureSettings(BaseModel):
    model_config = ConfigDict(strict=True)

    robot_type: str | None = None
    body_id: str | None = None
    task_name: str | None = None
    outcome: str = "SUCCESS"
    reward: float | None = 0.0
    failure_labels: list[str] = []
    sources: dict[str, bool] | None = None


def _prepare(path: Path) -> tuple[dict[str, Any], _FixtureSettings, list[PracticeEventEnvelope]]:
    doc = read_json_object(path, max_bytes=64 * 1024 * 1024)
    raw = doc.pop("events", None)
    if not isinstance(raw, list) or not raw:
        raise ValueError("Fixture must contain a non-empty events list")
    options = _FixtureSettings.model_validate(doc)
    required = ("event_id", "event_type", "trace_id", "timestamp_ns", "timestamp_utc")
    for index, row in enumerate(raw, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Fixture event {index} is not an object")
        missing = [field for field in required if row.get(field) in (None, "")]
        if missing:
            raise ValueError(f"Fixture event {index} missing required fields: {', '.join(missing)}")
        if row.keys() - PracticeEventEnvelope.model_fields.keys():
            raise ValueError(f"Fixture event {index} has unsupported fields")
        if row["event_type"] in ("practice.start", "practice.stop"):
            raise ValueError(f"Fixture event {index} contains a recording command")
    scope: dict[str, Any] = validate_recording_scope(doc, raw)
    scope["practice_id"] = _token(scope["practice_id"] or generate_practice_id(), "practice ID")
    scope["session_id"] = _token(scope["session_id"] or scope["practice_id"], "session ID")
    scope["episode_id"] = _token(scope["episode_id"] or generate_episode_id(), "episode ID")
    scope["robot_id"] = scope["robot_id"] or "fixture_robot"
    scope["task_id"] = scope["task_id"] or options.task_name
    if options.body_id and raw[0].get("body_id") not in (None, options.body_id):
        raise ValueError("Inconsistent primary fixture body")
    seen: set[str] = set()
    frames = []
    for row in raw:
        row.setdefault("body_id", options.body_id)
        frame = PracticeEventEnvelope.model_validate({**scope, **row}, strict=True)
        bind_recorded_event(scope, frame, seen)
        frames.append(frame)
    return scope, options, frames


def _instant(event: PracticeEventEnvelope) -> datetime:
    # Runtime boundaries use datetime, but the frame retains both original clocks.
    return datetime.fromisoformat(utc_from_ns(event.timestamp_ns))


def record_fixture(path: Path, data_root: Path) -> dict[str, Any]:
    scope, options, frames = _prepare(path)
    practice_id = scope["practice_id"]
    episode_id = scope["episode_id"]
    robot = scope["robot_id"]
    recorder = PracticeRecorder(RuntimeBus(), data_root=data_root, publish_to_event_bus=False)
    start = RuntimeEvent(
        id=scope["session_id"],
        timestamp=_instant(frames[0]),
        source="practice_fixture",
        robot=robot,
        body_id=options.body_id,
        type="practice.start",
        payload={
            **scope,
            "robot_type": options.robot_type,
            "task_name": options.task_name or scope["task_id"],
            "sources": options.sources or dict.fromkeys(sorted({f.source for f in frames}), True),
        },
        metadata={"session_metadata": {"fixture": str(path), "evidence_domain": "FIXTURE"}},
    )
    recorder.initialize()
    recorder.start()
    try:
        recorder.on_event(start)
        for sequence, frame in enumerate(frames, 1):
            frame.sequence_id = sequence
            frame.quality["evidence_domain"] = "FIXTURE"
            recorder.record_sample(
                RuntimeEvent(
                    id=frame.event_id,
                    timestamp=_instant(frame),
                    source=frame.source,
                    robot=robot,
                    body_id=frame.body_id,
                    type=frame.event_type,
                    payload=frame.model_dump(mode="json"),
                )
            )
        recorder.on_event(
            RuntimeEvent(
                timestamp=_instant(frames[-1]),
                source="practice_fixture",
                robot=robot,
                type="practice.stop",
                payload={
                    **scope,
                    "outcome": options.outcome,
                    "reward": options.reward,
                    "failure_labels": options.failure_labels,
                },
            )
        )
    finally:
        recorder.stop()

    barrier = recorder.last_flush_barrier
    if not barrier or not barrier["ok"] or barrier["target"] != len(frames):
        raise ValueError("Incomplete fixture write")
    proof = load_episode_evidence(episode_id, data_root)
    if (
        not proof.found
        or proof.evidence_domain != "FIXTURE"
        or proof.scope != scope
        or proof.event_count != len(frames)
        or any(
            fact_json(event) != fact_json(frame.model_dump(mode="json"))
            for event, frame in zip(proof.events, frames, strict=True)
        )
    ):
        raise ValueError("Closed recording differs from the fixture")
    return {
        "practice_id": practice_id,
        "session_id": scope["session_id"],
        "episode_id": episode_id,
        "event_count": proof.event_count,
        "data_root": str(data_root),
        "events_jsonl": str(proof.events_path),
    }
