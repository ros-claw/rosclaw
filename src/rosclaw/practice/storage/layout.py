"""Filesystem layout and manifest helpers for rosclaw-practice."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import yaml

from rosclaw.contracts.common import recording_domain
from rosclaw.practice.config import PracticeSession, PracticeSummary
from rosclaw.practice.storage.events import iter_recording_events
from rosclaw.storage.snapshot_files import _token
from rosclaw.utils.files import open_directory
from rosclaw.utils.yaml import load_unique_yaml

logger = logging.getLogger("rosclaw.practice.storage.layout")


class PracticeLayout:
    """Manages directory layout for a practice data root."""

    def __init__(self, data_root: Path | str):
        self._data_root = Path(data_root)

    @property
    def data_root(self) -> Path:
        return self._data_root

    @property
    def sessions_dir(self) -> Path:
        return self._data_root / "sessions"

    @property
    def indexes_dir(self) -> Path:
        return self._data_root / "indexes"

    @property
    def fallback_dir(self) -> Path:
        return self._data_root / "fallback"

    @property
    def catalog_db_path(self) -> Path:
        return self.indexes_dir / "practice_catalog.sqlite"

    def recorded_practice(self, practice_id: str) -> dict[str, Any] | None:
        """Inspect a recording without creating, migrating or starting its writers."""
        from rosclaw.practice.storage.catalog import PracticeCatalog

        if not self.catalog_db_path.is_file():
            return None
        with PracticeCatalog(self.catalog_db_path, read_only=True) as catalog:
            practice = catalog.get_practice(practice_id)
            if practice and practice.get("session_id"):
                session = catalog.get_session(practice["session_id"])
                if session:
                    practice["event_count"] = session.get("event_count")
                    practice["body_id"] = session.get("body_id")
                    metadata = session.get("metadata_json")
                    if metadata is not None and not isinstance(metadata, dict):
                        raise ValueError("invalid session domain metadata")
                    metadata = metadata or {}
                    if "evidence_domain" in metadata:
                        practice["evidence_domain"] = recording_domain(metadata)
            return practice

    def recorded_events_path(self, practice_id: str) -> Path:
        path = self.events_jsonl_path(practice_id)
        if not path.exists():
            record = self.recorded_practice(practice_id)
            if record and record.get("events_jsonl_path"):
                return Path(record["events_jsonl_path"])
        return path

    def load_export_events(self, practice_id: str) -> list[dict[str, Any]]:
        jsonl_path = self.recorded_events_path(practice_id)
        if not jsonl_path.exists():
            return []

        return list(iter_recording_events(jsonl_path))

    def ensure_directories(self) -> None:
        for sub in (
            "sessions",
            "fallback",
            "fallback/archived",
            "indexes",
            "datasets/rlds",
            "datasets/lerobot",
        ):
            (self._data_root / sub).mkdir(parents=True, exist_ok=True)

    def session_dir(self, practice_id: str) -> Path:
        return self.sessions_dir / _token(practice_id, "practice ID")

    def raw_dir(self, practice_id: str) -> Path:
        return self.session_dir(practice_id) / "raw"

    def index_dir(self, practice_id: str) -> Path:
        return self.session_dir(practice_id) / "index"

    def reports_dir(self, practice_id: str) -> Path:
        return self.session_dir(practice_id) / "reports"

    def events_jsonl_path(self, practice_id: str) -> Path:
        return self.raw_dir(practice_id) / "events.jsonl"

    def timeline_jsonl_path(self, practice_id: str) -> Path:
        return self.session_dir(practice_id) / "timeline.jsonl"

    def mcap_path(self, practice_id: str) -> Path:
        return self.raw_dir(practice_id) / "events.mcap"

    def episode_json_path(self, practice_id: str) -> Path:
        return self.session_dir(practice_id) / "episode.json"

    def manifest_path(self, practice_id: str) -> Path:
        return self.session_dir(practice_id) / "manifest.yaml"

    def artifacts_dir(self, practice_id: str) -> Path:
        return self.session_dir(practice_id) / "artifacts"

    def provider_dir(self, practice_id: str) -> Path:
        return self.session_dir(practice_id) / "provider"

    def sandbox_dir(self, practice_id: str) -> Path:
        return self.session_dir(practice_id) / "sandbox"

    def runtime_dir(self, practice_id: str) -> Path:
        return self.session_dir(practice_id) / "runtime"

    def metrics_dir(self, practice_id: str) -> Path:
        return self.session_dir(practice_id) / "metrics"

    def claim_recording(self, practice_id: str) -> Path:
        """Reserve one fresh directory, including when an earlier writer crashed."""
        path = self.session_dir(practice_id)
        with open_directory(self.sessions_dir.absolute(), create=True) as parent:
            os.mkdir(path.name, mode=0o700, dir_fd=parent)
        return self.create_session_dirs(practice_id)

    def create_session_dirs(self, practice_id: str) -> Path:
        session = self.session_dir(practice_id)
        for sub in (
            "raw",
            "frames/rgb",
            "frames/depth",
            "artifacts/frames",
            "artifacts/skill",
            "provider",
            "sandbox",
            "runtime",
            "metrics",
            "derived",
            "exports",
            "replay",
            "reports",
            "index",
        ):
            (session / sub).mkdir(parents=True, exist_ok=True)
        return session

    def write_manifest(
        self,
        session: PracticeSession,
        summary: PracticeSummary | None = None,
        sources: dict[str, bool] | None = None,
        seekdb_enabled: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> None:
        body_id = session.metadata.get("body_id") if session.metadata else None
        manifest: dict[str, Any] = {
            "schema_version": "practice.manifest.v1",
            "practice_id": session.practice_id,
            "session_id": session.session_id,
            "episode_id": session.episode_id,
            "robot_id": session.robot_id,
            "robot_type": session.robot_type,
            "body_id": body_id,
            "task": {
                "task_id": session.task_id,
                "task_name": session.task_name,
                "skill_id": session.skill_id,
            },
            "start_time": session.start_time_utc,
            "end_time": None,
            "duration_ms": None,
            "event_count": None,
            "sources": sources or {},
            "artifacts": {
                "events_jsonl": str(self.events_jsonl_path(session.practice_id)),
                "mcap": None,
                "timeline_jsonl": str(self.timeline_jsonl_path(session.practice_id)),
                "episode_json": str(self.episode_json_path(session.practice_id)),
                "frames": str(self.session_dir(session.practice_id) / "frames"),
                "artifacts": str(self.artifacts_dir(session.practice_id)),
                "provider": str(self.provider_dir(session.practice_id)),
                "sandbox": str(self.sandbox_dir(session.practice_id)),
                "runtime": str(self.runtime_dir(session.practice_id)),
                "metrics": str(self.metrics_dir(session.practice_id)),
            },
            "seekdb": {
                "enabled": seekdb_enabled,
                "committed": None,
                "table": "episodes" if seekdb_enabled else None,
            },
            "status": {
                "outcome": "running",
                "failure_labels": [],
                "reward": None,
            },
        }
        if extra:
            manifest.update(extra)
        manifest["evidence_domain"] = recording_domain(session.metadata)
        if summary is not None:
            manifest["end_time"] = summary.end_time_utc or _utc_now_iso()
            manifest["duration_ms"] = summary.duration_ms
            manifest["event_count"] = summary.event_count
            manifest["status"]["outcome"] = summary.outcome
            manifest["status"]["reward"] = summary.reward
            manifest["status"]["failure_labels"] = summary.failure_labels
            manifest["seekdb"]["committed"] = summary.seekdb_committed
            if summary.seekdb_reconciled is not None:
                manifest["seekdb"]["reconciled"] = summary.seekdb_reconciled
            # PR-DF-04: session-close fact-pipeline observation (verify step)
            if getattr(summary, "fact_verify", None) is not None:
                manifest["fact_verify"] = summary.fact_verify
            if summary.mcap_path is not None:
                manifest["artifacts"]["mcap"] = str(summary.mcap_path)
        path = self.manifest_path(session.practice_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(manifest, f, sort_keys=False, allow_unicode=True)

    def read_manifest(self, practice_id: str) -> dict[str, Any] | None:
        path = self.manifest_path(practice_id)
        if not path.exists():
            return None
        try:
            manifest = load_unique_yaml(path.read_bytes(), plain=True)
            return manifest if isinstance(manifest, dict) else None
        except Exception as e:
            logger.warning("Failed to read manifest %s: %s", path, e)
            return None

    def write_episode_json(
        self,
        practice_id: str,
        session: PracticeSession,
        summary: PracticeSummary,
        sources: dict[str, bool] | None = None,
    ) -> None:
        """Write a top-level episode.json summary for dashboards and exports."""
        path = self.episode_json_path(practice_id)
        payload: dict[str, Any] = {
            "schema_version": "practice.episode.v1",
            "evidence_domain": recording_domain(session.metadata),
            "practice_id": practice_id,
            "session_id": session.session_id,
            "episode_id": session.episode_id,
            "body_id": session.metadata.get("body_id"),
            "robot_id": session.robot_id,
            "robot_type": session.robot_type,
            "task": {
                "task_id": session.task_id,
                "task_name": session.task_name,
                "skill_id": session.skill_id,
            },
            "sources": sources or {},
            "start_time": session.start_time_utc,
            "end_time": (summary.end_time_utc or _utc_now_iso()) if summary else None,
            "duration_ms": summary.duration_ms if summary else None,
            "outcome": summary.outcome if summary else "UNKNOWN",
            "reward": summary.reward if summary else None,
            "event_count": summary.event_count if summary else 0,
            "failure_labels": summary.failure_labels if summary else [],
            "artifacts": {
                "events_jsonl": str(self.events_jsonl_path(practice_id)),
                "mcap": None,
                "timeline_jsonl": str(self.timeline_jsonl_path(practice_id)),
                "manifest": str(self.manifest_path(practice_id)),
                "frames": str(self.session_dir(practice_id) / "frames"),
                "artifacts": str(self.artifacts_dir(practice_id)),
                "provider": str(self.provider_dir(practice_id)),
                "sandbox": str(self.sandbox_dir(practice_id)),
                "runtime": str(self.runtime_dir(practice_id)),
                "metrics": str(self.metrics_dir(practice_id)),
            },
        }
        if summary is not None and summary.mcap_path is not None:
            payload["artifacts"]["mcap"] = str(summary.mcap_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def write_timeline_jsonl(self, practice_id: str, events: list[dict[str, Any]]) -> None:
        """Write the ordered timeline JSONL derived from raw events."""
        path = self.timeline_jsonl_path(practice_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for ev in events:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    def finalize_session(
        self,
        practice_id: str,
        session: PracticeSession,
        summary: PracticeSummary,
        sources: dict[str, bool] | None = None,
        write_timeline: bool = False,
    ) -> None:
        """Write episode.json and, if requested, timeline.jsonl from raw events.

        The ``timeline.jsonl`` file is a duplicate of ``events.jsonl`` that was
        kept for dashboard compatibility.  It is now opt-in (``write_timeline``)
        because it doubles event storage.  New sessions should consume
        ``events.jsonl`` directly.
        """
        self.write_episode_json(practice_id, session, summary, sources=sources)
        if write_timeline:
            self.write_timeline_jsonl(practice_id, self.load_export_events(practice_id))


def _utc_now_iso() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def generate_practice_id() -> str:
    """Generate a unique practice id: prac_<utc_time>_<short_hash>."""
    from datetime import UTC, datetime
    from uuid import uuid4

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    short_hash = uuid4().hex[:6]
    return f"prac_{ts}_{short_hash}"
