"""Practice verification logic for the ROSClaw data closed-loop.

``PracticeVerifier`` validates that a recorded practice session is complete,
consistent, and ready for distillation/export. It checks both the catalog
(SQLite) and the filesystem artifacts against their registered checksums.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from rosclaw.contracts.common import recording_domain
from rosclaw.practice.artifact_store import ArtifactStore
from rosclaw.practice.storage.catalog import PracticeCatalog
from rosclaw.practice.storage.events import iter_recording_events
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.storage.snapshot_files import _read
from rosclaw.utils.files import parse_json_object
from rosclaw.utils.yaml import load_unique_yaml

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
        self._data_root = Path(data_root)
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
        catalog = PracticeCatalog(catalog_path, read_only=True)
        try:
            self._verify_practice(catalog, practice_id, report, required_event_types)
            self._verify_episodes(catalog, practice_id, report)
            self._verify_artifacts(catalog, practice_id, report)
            self._verify_episode_artifact_manifests(catalog, practice_id, report)
        finally:
            catalog.close()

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
                    and artifact.get("path") == str(self._layout.mcap_path(practice_id))
                ):
                    report.add("error", "mcap_recording", "MCAP recording lacks a valid seal")

        events_path = Path(practice.get("events_jsonl_path", ""))
        if not events_path.exists():
            report.add("error", "events_jsonl", f"events.jsonl missing: {events_path}")
        else:
            report.checked.append("events_jsonl_exists")
            self._verify_jsonl(
                events_path,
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

        artifacts = catalog.list_artifacts_v2(session_id=session_id)
        report.checked.append("artifact_records")
        if not artifacts:
            report.add(
                "warning" if not report.strict else "error",
                "artifacts",
                "no v2 artifact records found",
            )
            return

        for artifact in artifacts:
            artifact_id = artifact.get("artifact_id")
            if not isinstance(artifact_id, str):
                report.add("error", "artifact", "artifact record missing artifact_id")
                continue
            artifact_path = Path(artifact.get("path") or "")
            expected_sha = artifact.get("sha256")
            if not artifact_path.exists():
                report.add("error", "artifact", f"{artifact_id}: file missing: {artifact_path}")
                continue
            actual_sha = ArtifactStore._compute_sha256(artifact_path)
            if expected_sha and actual_sha != expected_sha:
                report.add(
                    "error",
                    "artifact",
                    f"{artifact_id}: sha256 mismatch",
                )
                continue
            # size_bytes consistency
            expected_size = artifact.get("size_bytes")
            if expected_size is not None and artifact_path.stat().st_size != expected_size:
                report.add(
                    "warning",
                    "artifact",
                    f"{artifact_id}: size mismatch",
                )

    def _verify_episode_artifact_manifests(
        self, catalog: PracticeCatalog, practice_id: str, report: VerificationReport
    ) -> None:
        """Cross-check every episode ``artifact_manifest.yaml`` on disk.

        Distill products (failures, body cognition, How interventions,
        candidates, media, ...) are hash-registered by the ArtifactStore in
        the per-episode artifact manifest, not in the catalog.  Verify each
        listed artifact's path, sha256 and size so post-hoc tampering of
        distilled knowledge is detected.
        """
        practice = catalog.get_practice(practice_id)
        if practice is None:
            return
        session_id = practice.get("session_id")
        if not session_id:
            return

        session_root = self._layout.sessions_dir / str(session_id)
        if not session_root.exists():
            return
        manifests = sorted(session_root.rglob("artifact_manifest.yaml"))
        if not manifests:
            return
        report.checked.append("episode_artifact_manifests")

        for manifest_path in manifests:
            try:
                manifest = load_unique_yaml(manifest_path.read_bytes(), plain=True)
                if not isinstance(manifest, dict) or not isinstance(manifest.get("artifacts", {}), dict):
                    raise ValueError("invalid artifact manifest")
            except Exception as exc:  # noqa: BLE001
                report.add("error", "artifact_manifest", f"{manifest_path.name}: unreadable: {exc}")
                continue
            artifacts = manifest.get("artifacts") or {}
            for artifact_id, entry in artifacts.items():
                if not isinstance(entry, dict):
                    continue
                artifact_path = Path(entry.get("path") or "")
                if not artifact_path.exists():
                    report.add(
                        "error",
                        "artifact_manifest",
                        f"{artifact_id}: file missing: {artifact_path}",
                    )
                    continue
                expected_sha = entry.get("sha256")
                if expected_sha:
                    actual_sha = ArtifactStore._compute_sha256(artifact_path)
                    if actual_sha != expected_sha:
                        report.add("error", "artifact_manifest", f"{artifact_id}: sha256 mismatch")
                        continue
                expected_size = entry.get("size_bytes")
                if expected_size is not None and artifact_path.stat().st_size != expected_size:
                    report.add(
                        "warning" if not report.strict else "error",
                        "artifact_manifest",
                        f"{artifact_id}: size mismatch",
                    )

    @staticmethod
    def _verify_jsonl(
        path: Path,
        report: VerificationReport,
        required: list[str],
        catalog_count: int,
        metadata: dict,
    ) -> None:
        level = "error" if report.strict else "warning"
        kinds: set[str] = set()
        count = 0
        try:
            for i, event in enumerate(iter_recording_events(path), 1):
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
                if "timestamp_ns" in event and not isinstance(event["timestamp_ns"], int):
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
