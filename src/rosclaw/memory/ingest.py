"""Prepare a traceable episode summary without copying raw sensor or model payloads."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from rosclaw.memory.gate import MemoryWriteGate
from rosclaw.memory.models import GateDecision, MemoryItem
from rosclaw.memory.types import camera_artifacts, recording_time
from rosclaw.practice.evidence import PracticeEpisodeEvidence
from rosclaw.practice.storage.events import (
    recording_identity,
    validate_recording_domain,
    validate_recording_scope,
)


def prepare_episode(
    evidence: PracticeEpisodeEvidence,
    robot_id: str,
) -> tuple[MemoryItem, dict[str, Any], list[dict]]:
    if not evidence.found:
        raise ValueError(evidence.reason or "session not found")
    if evidence.errors:
        raise ValueError(evidence.errors[0])
    episode = evidence.episode
    episode_id = episode.get("episode_id")
    if not isinstance(episode_id, str) or not episode_id.strip():
        raise ValueError("missing episode_id")
    if not robot_id.strip() or episode.get("robot_id") != robot_id:
        raise ValueError("recording robot_id mismatch")
    if evidence.query_episode_id not in (episode_id, episode.get("practice_id")):
        raise ValueError("episode_id does not match the requested recording")
    scope = validate_recording_scope(
        episode, evidence.events, evidence.scope, evidence.practice or {}, evidence.session or {},
    )
    recording_identity(scope, [evidence.provider or {}])
    domain = validate_recording_domain(episode, evidence.events)
    if domain != evidence.evidence_domain:
        raise ValueError("recording evidence domain changed")
    task = episode.get("task") or {}
    label = scope["skill_id"] or task.get("task_name") or scope["task_id"] or "unknown"
    title = f"Practice episode {episode_id}: {label}"
    status = episode.get("status")
    outcome = str(
        episode.get("outcome")
        or (status.get("outcome") if isinstance(status, dict) else status)
        or "unknown"
    ).lower()
    # Keep the v1 canonical bytes without allocating the full recording twice.
    hasher = hashlib.sha256()
    encoder = json.JSONEncoder(sort_keys=True, allow_nan=False)
    for chunk in encoder.iterencode([episode, evidence.events, evidence.provider]):
        hasher.update(chunk.encode())
    digest = hasher.hexdigest()
    artifacts = []
    events = []
    event_time = None
    for index, event in enumerate(evidence.events):
        if any(
            event.get(k) and episode.get(k) and event[k] != episode[k]
            for k in ("episode_id", "robot_id", "body_id")
        ):
            raise ValueError("event identity conflicts with the recording")
        if (observed := recording_time(event)) is not None:
            event_time = observed
        payload = event.get("payload")
        if isinstance(payload, dict):
            for ref in camera_artifacts(episode_id, str(index), payload):
                artifacts.append(ref.to_seekdb_record())
        events.append(
            {k: event[k] for k in ("event_id", "event_type", "timestamp_utc") if k in event}
        )

    tags = ["practice", str(episode.get("robot_type") or "unknown"), robot_id]
    if skill_id := scope["skill_id"]:
        tags.append(skill_id)
    item = MemoryItem(
        memory_id="mem_episode_" + hashlib.sha256(episode_id.encode()).hexdigest(),
        memory_type="episodic",
        event_time=event_time,
        robot_id=robot_id,
        body_id=episode.get("body_id"),
        tenant_id=scope["tenant_id"],
        project_id=scope["project_id"],
        site_id=scope["site_id"],
        policy_id=scope["policy_id"],
        episode_id=episode_id,
        practice_id=scope["practice_id"],
        session_id=scope["session_id"],
        task_id=scope["task_id"],
        task_name=task.get("task_name"),
        skill_id=scope["skill_id"],
        title=title,
        document=f"{title}. Outcome {outcome}. {len(events)} events.",
        outcome=outcome,
        tags=tags,
        evidence_refs=[episode_id],
        artifact_refs=list(dict.fromkeys(row["uri"] for row in artifacts)),
        metadata={"recording_sha256": digest, "event_count": len(events), "evidence_domain": domain},
    )
    decision = MemoryWriteGate().evaluate(item)
    if decision.decision != GateDecision.STORE:
        raise ValueError(decision.reason)

    duration = episode.get("duration_ms")
    summary: dict[str, Any] = {key: value for key, value in scope.items() if value is not None}
    summary.update({key: episode[key] for key in ("robot_type", "body_id") if key in episode})
    experience = {
        "id": episode_id,
        "event_type": "practice_episode",
        "robot_id": robot_id,
        # The legacy summary table requires a numeric sort key. Preserve
        # the missing measurement explicitly across migration and readback.
        "timestamp": item.event_time if item.event_time is not None else 0.0,
        "instruction": title,
        "outcome": outcome,
        "tags": tags,
        "duration_sec": duration / 1000 if isinstance(duration, (int, float)) else 0.0,
        "metadata": {
            "evidence_domain": domain,
            "event_time_observed": item.event_time is not None,
            "episode": summary,
            "events": events,
            "memory_id": item.memory_id,
        },
    }
    return item, experience, artifacts
