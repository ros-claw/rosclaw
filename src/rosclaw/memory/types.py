"""Sprint 8 types for ROSClaw Knowledge Plane.

PraxisEvent  — unified spatiotemporal event for practice/sandbox/runtime.
FailureMemory — structured failure case with root cause and recovery hint.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field


@dataclass
class PraxisEvent:
    """Unified practice event for the Knowledge Plane.

    Captures events from sandbox, provider, runtime, and practice modules
    in a single normalized format.
    """

    event_id: str
    robot_id: str
    event_type: str
    timestamp: float = field(default_factory=time.time)
    episode_id: str | None = None
    task_id: str | None = None
    payload: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def to_seekdb_record(self) -> dict:
        """Serialize to SeekDB praxis_events row."""
        return {
            "id": self.event_id,
            "episode_id": self.episode_id,
            "robot_id": self.robot_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "payload": self.payload,
            "metadata": self.metadata,
        }

    @classmethod
    def from_seekdb_record(cls, record: dict) -> PraxisEvent:
        """Deserialize from SeekDB praxis_events row."""
        return cls(
            event_id=record.get("id", ""),
            robot_id=record.get("robot_id", ""),
            event_type=record.get("event_type", ""),
            timestamp=record.get("timestamp", 0.0),
            episode_id=record.get("episode_id"),
            task_id=record.get("task_id"),
            payload=record.get("payload") or {},
            metadata=record.get("metadata") or {},
        )


@dataclass
class FailureMemory:
    """Structured failure case for root-cause analysis and recovery.

    Written when sandbox episodes fail, provider calls error out,
    or practice records a negative outcome.
    """

    failure_id: str
    robot_id: str
    episode_id: str | None = None
    task_id: str | None = None
    failure_type: str = "unknown"
    root_cause: str = ""
    timestamp: float = field(default_factory=time.time)
    recovery_hint: str = ""
    sandbox_intervened: bool = False
    category: str = ""
    metadata: dict = field(default_factory=dict)

    def to_seekdb_record(self) -> dict:
        """Serialize to SeekDB failures row."""
        return {
            "id": self.failure_id,
            "episode_id": self.episode_id,
            "task_id": self.task_id,
            "robot_id": self.robot_id,
            "failure_type": self.failure_type,
            "root_cause": self.root_cause,
            "timestamp": self.timestamp,
            "recovery_hint": self.recovery_hint,
            "metadata": {
                **self.metadata,
                "sandbox_intervened": self.sandbox_intervened,
                "category": self.category,
            },
        }

    @classmethod
    def from_seekdb_record(cls, record: dict) -> FailureMemory:
        """Deserialize from SeekDB failures row."""
        meta = record.get("metadata") or {}
        return cls(
            failure_id=record.get("id", ""),
            robot_id=record.get("robot_id", ""),
            episode_id=record.get("episode_id"),
            task_id=record.get("task_id"),
            failure_type=record.get("failure_type", "unknown"),
            root_cause=record.get("root_cause", ""),
            timestamp=record.get("timestamp", 0.0),
            recovery_hint=record.get("recovery_hint", ""),
            sandbox_intervened=meta.get("sandbox_intervened", False),
            category=meta.get("category", ""),
            metadata=meta,
        )


@dataclass
class ArtifactRef:
    """Reference to a large artifact stored outside SeekDB.

    Artifacts (MCAP, video, replay) live in the local object store
    at ``./.rosclaw/artifacts/``.  SeekDB only keeps the URI and
    lightweight metadata.
    """

    artifact_id: str
    artifact_type: str
    uri: str
    episode_id: str | None = None
    size_bytes: int | None = None
    created_at: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)

    @staticmethod
    def build_uri(
        artifact_type: str,
        date_str: str,
        episode_id: str,
        filename: str,
    ) -> str:
        """Build a canonical artifact URI.

        Example:
            artifact://episodes/2026-05-29/ep_0001/episode.mcap
        """
        return f"artifact://{artifact_type}/{date_str}/{episode_id}/{filename}"

    def to_seekdb_record(self) -> dict:
        return {
            "id": self.artifact_id,
            "episode_id": self.episode_id,
            "artifact_type": self.artifact_type,
            "uri": self.uri,
            "size_bytes": self.size_bytes,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }


def camera_artifacts(episode_id: str | None, frame_id: str, payload: dict) -> list[ArtifactRef]:
    """Keep frame identity separate from the camera stream and modality."""
    refs = []
    for kind, key in (
        ("rgb_frame", "rgb_ref"),
        ("depth_frame", "depth_ref"),
        ("camera_info", "camera_info_ref"),
        ("extrinsics", "extrinsics_ref"),
    ):
        uri = payload.get(key)
        if isinstance(uri, str) and uri.strip():
            identity = json.dumps([episode_id, frame_id, kind])
            refs.append(
                ArtifactRef(
                    artifact_id="frame_" + hashlib.sha256(identity.encode()).hexdigest(),
                    artifact_type=kind,
                    uri=uri,
                    episode_id=episode_id,
                    metadata={
                        "camera_id": payload.get("camera_id"),
                        "event_type": "camera.rgbd_frame",
                        "frame_id": frame_id,
                    },
                )
            )
    return refs


def recording_time_ns(event: dict) -> int | None:
    """Read an exact recorder instant. Omitted times cannot place an event in a window."""
    ns, utc = event.get("timestamp_ns"), event.get("timestamp_utc")
    if ns is not None and (type(ns) is not int or not 0 <= ns < 2**64):
        return None
    if utc is None:
        return ns
    from rosclaw.practice.schemas import utc_to_ns
    from rosclaw.practice.storage.events import RecordingIdentityError

    try:
        clock = utc_to_ns(utc)
    except (ValueError, TypeError) as exc:
        if ns is None:
            return None
        raise RecordingIdentityError("invalid recorder timestamp_utc") from exc
    if ns is not None and clock != ns:
        raise RecordingIdentityError("conflicting recorder timestamp_utc")
    return clock if 0 <= clock < 2**64 else None


def recording_time(event: dict) -> float | None:
    ns = recording_time_ns(event)
    return None if ns is None else ns / 1_000_000_000
