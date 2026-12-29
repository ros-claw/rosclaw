"""Practice verification logic for the ROSClaw data closed-loop.

``PracticeVerifier`` validates that a recorded practice session is complete,
consistent, and ready for distillation/export. It checks both the catalog
(SQLite) and the filesystem artifacts against their registered checksums.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from rosclaw.contracts.common import recording_domain
from rosclaw.practice.artifact_store import ArtifactStore
from rosclaw.practice.storage.catalog import PracticeCatalog
from rosclaw.practice.storage.events import (
    RecordingStream,
    check_wire_event,
    event_identity,
    iter_recording_events,
    recording_fingerprint,
)
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.storage.snapshot_files import _file_fingerprint, _read, _token
from rosclaw.utils.files import parse_json_object

logger = logging.getLogger("rosclaw.practice.verifier")


@dataclass
class VerificationIssue:
    level: str  # "error" or "warning"
    scope: str
    message: str


@dataclass
class VerificationReport:
    practice_id: str
    passed: bool
    strict: bool
    issues: list[VerificationIssue] = field(default_factory=list)
    checked: list[str] = field(default_factory=list)

    def add(self, level: str, scope: str, message: str) -> None:
        self.issues.append(VerificationIssue(level=level, scope=scope, message=message))

    def has_errors(self) -> bool:
        return any(i.level == "error" for i in self.issues)

    def has_warnings(self) -> bool:
        return any(i.level == "warning" for i in self.issues)


class PracticeVerifier:
    """Validate a practice session and its artifacts."""

    def __init__(self, data_root: Path | str):
        self._data_root = Path(data_root).absolute()
        self._layout = PracticeLayout(self._data_root)
        self._artifact_store = ArtifactStore(self._data_root, layout=self._layout)
        self._expect_manifest = True

    def verify(
        self,
        practice_id: str,
        *,
        strict: bool = False,
        required_event_types: list[str] | None = None,
        expect_manifest: bool = True,
    ) -> VerificationReport:
        """Verify a practice session by id.

        ``expect_manifest=False`` is for the coordinator's close-time pass:
        the manifest is written *after* verification precisely so it can
        embed this report, so requiring it there would be a guaranteed
        false-positive error.  Post-hoc verification (CLI, reconciler,
        doctor) keeps the default strictness.
        """
        self._expect_manifest = expect_manifest
        report = VerificationReport(practice_id=practice_id, passed=False, strict=strict)

        catalog_path = self._layout.catalog_db_path
        if not catalog_path.exists():
            report.add("error", "catalog", f"catalog sqlite missing: {catalog_path}")
            return report

        report.checked.append("catalog_exists")
        try:
            with PracticeCatalog.recording_snapshot(self._data_root, catalog_path) as catalog:
                self._verify_practice(catalog, practice_id, report, required_event_types)
                self._verify_episodes(catalog, practice_id, report)
                self._verify_artifacts(catalog, practice_id, report)
                self._verify_episode_artifact_manifests(catalog, practice_id, report)
        except (ValueError, OSError, sqlite3.Error, RecursionError) as exc:
            report.add("error", "recording", f"invalid recording: {exc}")

        report.passed = not report.has_errors() and (not strict or not report.has_warnings())
        return report

    def _verify_practice(
        self,
        catalog: PracticeCatalog,
        practice_id: str,
        report: VerificationReport,
        required_event_types: list[str] | None,
    ) -> None:
        practice = catalog.get_practice(practice_id)
        report.checked.append("practice_record")
        if practice is None:
            report.add("error", "practice", f"practice {practice_id} not found in catalog")
            return

        practice = self._layout.local_practice(practice)
        metadata = self._verify_session(catalog, practice_id, practice.get("session_id"), report)
        manifest_path = Path(practice.get("manifest_path", ""))
        if not self._expect_manifest:
            report.checked.append("manifest_deferred")
        elif not manifest_path.exists():
            report.add("error", "manifest", f"manifest missing: {manifest_path}")
        else:
            report.checked.append("manifest_exists")
            manifest = self._layout.read_manifest(practice_id)
            if not isinstance(manifest, dict):
                report.add("error", "manifest", "invalid recording manifest")
                manifest = {}
            try:
                documents = [metadata, manifest]
                episode = self._layout.episode_json_path(practice_id)
                if episode.exists():
                    root = self._layout.data_root
                    raw = _read(root, episode.relative_to(root).as_posix(), limit=1024 * 1024)
                    documents.append(parse_json_object(raw))
                recording_domain(*documents)
            except (OSError, ValueError, RecursionError) as exc:
                report.add("error", "evidence_domain", f"cannot verify recording domain: {exc}")
            recording = manifest.get("mcap_recording")
            if isinstance(recording, dict) and recording.get("status") != "disabled":
                artifact = catalog.get_artifact_v2(f"{practice_id}_events_mcap")
                if not (
                    recording.get("status") == "sealed"
                    and artifact
                    and recording.get("artifact_id") == artifact.get("artifact_id")
                    and artifact.get("artifact_type") == "events_mcap"
                    and artifact.get("session_id") == practice.get("session_id")
                    and artifact.get("episode_id") == practice.get("episode_id")
                    and artifact.get("sha256")
                    and self._layout.local_reference(self._layout.mcap_path(practice_id), artifact.get("path"))
                ):
                    report.add("error", "mcap_recording", "MCAP recording lacks a valid seal")

        events_path = Path(practice.get("events_jsonl_path", ""))
        if not events_path.exists():
            report.add("error", "events_jsonl", f"events.jsonl missing: {events_path}")
        else:
            report.checked.append("events_jsonl_exists")
            try:
                snapshot = self._layout.snapshot_record(catalog, practice_id)
                stream = RecordingStream(snapshot or practice, expect_manifest=self._expect_manifest)
            except (ValueError, OSError, RecursionError) as exc:
                report.add("error", "recording", f"invalid recording header: {exc}")
                return
            self._verify_jsonl(
                stream,
                report,
                required_event_types or [],
                catalog.count_source_events(practice_id),
                metadata,
            )

    def _verify_session(
        self,
        catalog: PracticeCatalog,
        practice_id: str,
        session_id: str | None,
        report: VerificationReport,
    ) -> dict:
        if not session_id:
            report.add(
                "warning" if not report.strict else "error", "session", "practice has no session_id"
            )
            return {}

        session = catalog.get_session(session_id)
        report.checked.append("session_record")
        if session is None:
            report.add(
                "warning" if not report.strict else "error",
                "session",
                f"session {session_id} not found in catalog v2",
            )
            return {}

        if session.get("practice_id") != practice_id:
            report.add("error", "session", "session belongs to a different practice")
        session_dir = self._layout.session_dir(practice_id)
        if not session_dir.exists():
            report.add("error", "session_dir", f"session directory missing: {session_dir}")
        metadata = session.get("metadata_json")
        if metadata is not None and not isinstance(metadata, dict):
            report.add("error", "evidence_domain", "invalid session domain metadata")
            return {}
        return metadata or {}

    def _verify_episodes(
        self,
        catalog: PracticeCatalog,
        practice_id: str,
        report: VerificationReport,
    ) -> None:
        practice = catalog.get_practice(practice_id)
        if practice is None:
            return
        session_id = practice.get("session_id")
        if not session_id:
            return

        episodes = catalog.list_episodes(session_id=session_id)
        report.checked.append("episode_records")
        if not episodes:
            report.add(
                "warning" if not report.strict else "error", "episodes", "no episode records found"
            )
            return

        for episode in episodes:
            episode_id = episode.get("episode_id")
            if episode.get("outcome") is None:
                report.add("warning", "episode", f"episode {episode_id} has no outcome")

    def _verify_artifacts(
        self, catalog: PracticeCatalog, practice_id: str, report: VerificationReport
    ) -> None:
        practice = catalog.get_practice(practice_id)
        if practice is None:
            return
        session_id = practice.get("session_id")
        if not session_id:
            return

        report.checked.append("artifact_records")
        count = 0
        for artifact in catalog.session_artifacts(session_id):
            count += 1
            key = artifact.get("artifact_id")
            kind = artifact.get("artifact_type")
            try:
                if not isinstance(key, str) or not isinstance(kind, str):
                    raise ValueError("artifact record missing identity")
                if artifact.get("episode_id") != practice.get("episode_id"):
                    raise ValueError("artifact belongs to a different episode")
                primary = {
                    "events_jsonl": self._layout.events_jsonl_path,
                    "events_mcap": self._layout.mcap_path,
                    "timeline_jsonl": self._layout.timeline_jsonl_path,
                    "episode_json": self._layout.episode_json_path,
                    "manifest": self._layout.manifest_path,
                }
                if kind in primary:
                    if key != f"{practice_id}_{kind}":
                        raise ValueError("artifact belongs to a different practice")
                    path = self._layout.local_reference(primary[kind](practice_id), artifact.get("path"))
                else:
                    path = self._artifact_store.local_path(
                        artifact, session_id=session_id, episode_id=practice.get("episode_id"),
                    )
                self._verify_file(path, artifact, "artifact", report)
            except (OSError, ValueError) as exc:
                report.add("error", "artifact", f"{key}: {exc}")

        session = catalog.get_session(session_id)
        declared = (session or {}).get("artifact_count") or 0
        if type(declared) is not int or declared < 0 or count < declared:
            report.add("error", "artifacts", "catalog missing declared artifacts")
        if not count:
            report.add(
                "warning" if not report.strict else "error",
                "artifacts",
                "no v2 artifact records found",
            )

    def _verify_file(self, path: Path, entry: dict, scope: str, report: VerificationReport) -> None:
        key = entry.get("artifact_id")
        try:
            if entry.get("artifact_type") == "events_jsonl" and scope == "artifact":
                digest, size = recording_fingerprint(path)
            else:
                digest, size = _file_fingerprint(self._data_root, path)
        except FileNotFoundError:
            report.add("error", scope, f"{key}: file missing: {path}")
            return
        if digest != entry.get("sha256"):
            report.add("error", scope, f"{key}: sha256 mismatch")
        if size != entry.get("size_bytes") or type(entry.get("size_bytes")) is not int:
            report.add("error", scope, f"{key}: size mismatch")

    def _verify_episode_artifact_manifests(
        self, catalog: PracticeCatalog, practice_id: str, report: VerificationReport
    ) -> None:
        """Use the same local path and manifest parser as the artifact reader."""
        practice = catalog.get_practice(practice_id)
        if not practice or not practice.get("session_id"):
            return
        sid = _token(practice["session_id"], "session ID")
        root = self._layout.sessions_dir / sid
        episode_id = practice.get("episode_id")
        session = catalog.get_session(sid)
        summary_id = f"summary_{episode_id}"
        summary = catalog.get_artifact_v2(summary_id) if episode_id else None
        # The coordinator counts primary files. The recorder counts derived
        # artifacts and registers the summary both in the catalog and on disk.
        minimum = (session or {}).get("artifact_count") if summary else 0
        declared = minimum if type(minimum) is int else 0
        expected = self._artifact_store.manifest_path(sid, episode_id)
        paths = set(root.rglob("artifact_manifest.yaml")) if root.is_dir() else set()
        if summary:
            paths.add(expected)
        for path in sorted(paths):
            try:
                eid = None if path.parent == root else path.parent.name
                if path != self._artifact_store.manifest_path(sid, eid):
                    raise ValueError("unexpected artifact manifest location")
                if "episode_artifact_manifests" not in report.checked:
                    report.checked.append("episode_artifact_manifests")
                records = self._artifact_store.list_artifacts(sid, eid)
                if path == expected:
                    if len(records) < declared:
                        raise ValueError("manifest missing declared artifacts")
                    if summary and not any(
                        record.artifact_id == summary_id and record.sha256 == summary["sha256"]
                        and record.artifact_type == "summary" for record in records
                    ):
                        raise ValueError("missing or inconsistent episode summary")
                for record in records:
                    self._verify_file(Path(record.path), record.to_dict(), "artifact_manifest", report)
            except (ValueError, OSError, RecursionError) as exc:
                report.add("error", "artifact_manifest", f"{path.name}: unreadable: {exc}")

    @staticmethod
    def _verify_jsonl(
        stream: RecordingStream,
        report: VerificationReport,
        required: list[str],
        catalog_count: int,
        metadata: dict,
    ) -> None:
        level = "error" if report.strict else "warning"
        kinds: set[str] = set()
        count = 0
        seen: set[str] = set()
        total = 0
        try:
            for i, event in enumerate(iter_recording_events(stream.path), 1):
                total += 1
                try:
                    stream.identity = event_identity(stream.identity, event, seen)
                    check_wire_event(
                        event, legacy_clocks=stream.legacy, sequence=i if stream.seal else None,
                    )
                except ValueError as exc:
                    report.add("error", "event_envelope", f"line {i}: {exc}")
                try:
                    recording_domain(metadata, event.get("quality", {}))
                except ValueError as exc:
                    report.add("error", "evidence_domain", f"line {i}: {exc}")
                for field_name in (
                    "event_id",
                    "event_type",
                    "trace_id",
                    "timestamp_ns",
                    "timestamp_utc",
                ):
                    if event.get(field_name) in (None, ""):
                        report.add(
                            level,
                            "event_envelope",
                            f"line {i}: missing required field: {field_name}",
                        )
                if "timestamp_ns" in event and type(event["timestamp_ns"]) is not int:
                    report.add(
                        level, "event_envelope", f"line {i}: timestamp_ns must be an integer"
                    )
                kind = event.get("event_type")
                if not isinstance(kind, str):
                    report.add("error", "event_types", f"invalid event type at line {i}")
                    continue
                kinds.add(kind)
                if kind not in {"runtime.start", "runtime.stop"}:
                    count += 1
                if kind in {"failure_event", "how_intervention_event"}:
                    payload = event.get("payload")
                    if not isinstance(payload, dict):
                        report.add("error", "event_envelope", f"invalid payload at line {i}")
                        continue
                    scope = "failure_event" if kind == "failure_event" else "how_intervention"
                    if not payload.get("failure_id"):
                        report.add("error", scope, f"{kind} missing failure_id")
                    if kind == "how_intervention_event" and not payload.get("episode_id"):
                        report.add("warning", scope, f"{kind} missing episode_id")
        except (OSError, ValueError) as exc:
            report.add("error", "events_jsonl", str(exc))
            return

        report.checked.extend(["event_types", "event_count"])
        for kind in required:
            if kind not in kinds:
                report.add("error", "event_types", f"missing required event type: {kind}")
        if stream.expected not in (None, total):
            report.add("error", "event_count", "recording event count mismatch")
        if catalog_count != count:
            report.add(
                "error",
                "event_count",
                f"catalog event count ({catalog_count}) != jsonl line count ({count})",
            )


def format_report(report: VerificationReport) -> str:
    lines = [
        f"Practice: {report.practice_id}",
        f"Mode: {'strict' if report.strict else 'normal'}",
        f"Passed: {report.passed}",
        f"Checked: {', '.join(report.checked)}",
    ]
    if report.issues:
        lines.append("Issues:")
        for issue in report.issues:
            lines.append(f"  [{issue.level}] {issue.scope}: {issue.message}")
    else:
        lines.append("Issues: none")
    return "\n".join(lines)
