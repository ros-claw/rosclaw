"""PracticeRecorder — runtime consumer + legacy DataFlywheel recorder.

In Runtime Kernel v2 the recorder is a first-class RuntimeBus consumer: it
subscribes to runtime events, builds a practice session on ``practice.start``,
writes events to the local filesystem layout, and finalizes the episode on
``practice.stop``.

The legacy EventBus/DataFlywheel API is preserved for existing callers and
tests. When constructed with a robot id string and an optional EventBus, the
recorder creates an internal RuntimeBus wrapper and continues to publish
``praxis.completed`` / ``praxis.failed`` / ``heuristic.recovery_executed`` on
that EventBus.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from concurrent.futures import Future
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from rosclaw.core.event_bus import Event, EventBus, EventPriority
from rosclaw.practice.artifact_store import ArtifactStore
from rosclaw.practice.config import (
    PracticeSession,
    PracticeSummary,
    RecorderConfig,
    resolve_data_root,
)
from rosclaw.practice.ids import generate_episode_id
from rosclaw.practice.schemas import (
    SCHEMA_VERSION,
    EpisodeSummaryPayload,
    PracticeCaptureMetadata,
    PracticeEventEnvelope,
    datetime_to_ns,
)
from rosclaw.practice.storage.catalog import PracticeCatalog
from rosclaw.practice.storage.events import (
    RecordingIdentityError,
    bind_recorded_event,
    owner_fields,
    recording_identity,
    session_identity,
)
from rosclaw.practice.storage.layout import PracticeLayout, generate_practice_id
from rosclaw.practice.writers.jsonl_writer import JsonlWriter
from rosclaw.practice.writers.mcap_writer import McapWriter
from rosclaw.runtime.bus import RuntimeBus
from rosclaw.runtime.component import RuntimeConsumer
from rosclaw.runtime.event import RuntimeEvent
from rosclaw.storage.snapshot_files import _token
from rosclaw.utils.files import parse_json_object

if TYPE_CHECKING:
    from rosclaw.data.flywheel import DataFlywheel, EventType

logger = logging.getLogger("rosclaw.practice.recorder")

_ALLOWED_SOURCES = {
    "dds",
    "ros2",
    "camera",
    "agent",
    "provider",
    "sandbox",
    "runtime",
    "human",
    "system",
}


def _normalize_outcome(outcome: str | None) -> str:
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


def _session_metadata(event: RuntimeEvent) -> dict[str, Any]:
    metadata = event.metadata.get("session_metadata", {})
    if not isinstance(metadata, dict):
        raise RecordingIdentityError("invalid session metadata")
    return metadata


class PracticeRecorder(RuntimeConsumer):
    """Records runtime events and preserves the legacy EventBus/DataFlywheel API.

    Two construction styles are supported:

    1. Runtime Kernel v2::

           bus = RuntimeBus()
           recorder = PracticeRecorder(bus, data_root="/data/rosclaw/practice")
           recorder.initialize(); recorder.start()

    2. Legacy style (preserved for compatibility)::

           recorder = PracticeRecorder("ur5e_01", joint_dof=6, event_bus=bus)
           recorder.initialize(); recorder.start_recording()
    """

    # Large file syncs may outlive a bus callback. Retain one owner until all
    # writes, hashes and the catalog commit have finished.
    _ASYNC_SEAL_BYTES = 64 * 1024 * 1024

    def __init__(
        self,
        runtime_bus_or_robot_id: RuntimeBus | str,
        joint_dof: int = 6,
        event_bus: EventBus | None = None,
        data_root: str | Path | None = None,
        publish_to_event_bus: bool = True,
        auto_start_on_skill: bool = True,
        config: RecorderConfig | None = None,
    ) -> None:
        # Resolve the RuntimeBus and robot id from the first argument.
        if isinstance(runtime_bus_or_robot_id, RuntimeBus):
            runtime_bus = runtime_bus_or_robot_id
            self.robot_id = getattr(runtime_bus, "robot_id", None) or "default_robot"
        else:
            self.robot_id = runtime_bus_or_robot_id
            runtime_bus = RuntimeBus(event_bus=event_bus or EventBus())

        super().__init__("practice_recorder", runtime_bus)
        self.joint_dof = joint_dof
        self._legacy_event_bus = event_bus
        self._publish_to_event_bus = publish_to_event_bus
        self._auto_start_on_skill = auto_start_on_skill
        self._config = config or RecorderConfig()

        # Runtime Kernel v2 recording state.
        self.layout = PracticeLayout(resolve_data_root(data_root))
        self._catalog: PracticeCatalog | None = None
        self._artifact_store: ArtifactStore | None = None
        self._writer: JsonlWriter | None = None
        self._mcap_writer: McapWriter | None = None
        self._mcap_path: Path | None = None
        self._session: PracticeSession | None = None
        self._summary: PracticeSummary | None = None
        self._deferred_index: tuple[int, int] | None = None
        self._event_count = 0
        self._source_event_count = 0
        self._capture_errors = 0
        self._failure_labels: list[str] = []
        self._lock = threading.RLock()
        # A bus timeout stops waiting, but its callback may still own the files.
        self._session_lock = threading.Lock()
        self._subscription: object | None = None
        self._interrupted = threading.Event()
        self._sealing: Future[None] | None = None
        # Durability watermarks: each counts the highest per-session sequence
        # number known to be persisted on that path.  ``_catalog_watermarks``
        # is delegated to PracticeCatalog.flush_until.
        self._jsonl_watermark = 0
        self._mcap_watermark = 0
        self._jsonl_completed: set[int] = set()
        self._mcap_completed: set[int] = set()
        self._last_flush_barrier: dict[str, Any] | None = None
        # Sequences that failed to persist on a given path.  The flush
        # barrier treats any failed sequence <= target as not-ok even when
        # later watermarks have advanced past it.
        self._failed_persist_sequences: dict[str, set[int]] = {
            "jsonl": set(),
            "mcap": set(),
            "catalog_events": set(),
            "catalog_event_index": set(),
        }

        # Legacy state.
        self._legacy_mode = isinstance(runtime_bus_or_robot_id, str)
        self._flywheel: DataFlywheel | None = None
        self._recording = False
        self._failure_context: dict[str, Any] = {
            "previous_scores": [],
            "current_iteration": 0,
            "last_error": "",
        }
        self._knowledge_ingest_log: list[dict] = []
        self._legacy_subscriptions: list[tuple[str, Any]] = []

    @property
    def config(self) -> RecorderConfig:
        """Return the recorder's active configuration."""
        return self._config

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _ensure_flywheel(self) -> None:
        """Only control-cycle callers need the NumPy ring buffers."""
        with self._lock:
            if self._flywheel is None:
                from rosclaw.data.flywheel import DataFlywheel

                self._flywheel = DataFlywheel(
                    robot_id=self.robot_id,
                    joint_dof=self.joint_dof,
                    storage_path=self.layout.data_root / "flywheel",
                )

    def _do_initialize(self) -> None:
        self.layout.ensure_directories()
        self._flywheel = None
        if self._legacy_mode or self._recording:
            self._ensure_flywheel()

        # Legacy subscriptions on the raw EventBus.
        if self._legacy_event_bus is not None:
            self._legacy_event_bus.subscribe("skill.execution.complete", self._on_skill_complete)
            self._legacy_event_bus.subscribe(
                "knowledge.ingest_complete", self._on_knowledge_ingest_complete
            )
            self._legacy_subscriptions = [
                ("skill.execution.complete", self._on_skill_complete),
                ("knowledge.ingest_complete", self._on_knowledge_ingest_complete),
            ]

        logger.info("Recorder initialized for %s", self.robot_id)

    def _do_start(self) -> None:
        """Start runtime subscriptions."""
        generation = object()
        self._subscription = generation
        self._interrupted = threading.Event()
        self.subscribe_prefix(
            "*", lambda event: self._consume(event, generation), interrupted=self._interrupted
        )

    def _do_stop(self) -> None:
        """Stop legacy and runtime subscriptions, finalize any open session."""
        # Unsubscribe legacy callbacks first.
        if self._legacy_event_bus is not None:
            for topic, callback in self._legacy_subscriptions:
                try:
                    self._legacy_event_bus.unsubscribe(topic, callback)
                except Exception as exc:
                    logger.debug("Legacy unsubscribe failed: %s", exc)
            self._legacy_subscriptions.clear()

        super()._do_stop()
        # Join any in-flight append or seal before deciding if a fallback is needed.
        with self._session_lock:
            self._subscription = None
            self.wait_for_seal()
            if self._session is not None:
                self._finalize_runtime_session("UNKNOWN")

    # ------------------------------------------------------------------
    # Runtime Kernel v2 consumer API
    # ------------------------------------------------------------------

    def on_event(self, event: RuntimeEvent) -> None:
        """Handle every runtime event.

        ``RuntimeBus`` canonicalizes legacy topic aliases (e.g.
        ``skill.execution.start`` -> ``skill.invoke``), so the recorder listens
        for both forms.
        """
        self._consume(event, self._subscription)

    def record_sample(self, event: RuntimeEvent) -> str:
        """Return the assigned Practice ID for a directly supplied observation.

        The caller must still check the session's final flush barrier.
        """
        if event.type in ("practice.start", "practice.stop"):
            raise ValueError("Expected an observation")
        identity = self._consume(event, self._subscription, direct=True)
        if identity is None:
            raise RuntimeError("No active recording accepted this observation")
        return identity

    def _consume(
        self, event: RuntimeEvent, generation: object | None, *, direct: bool = False
    ) -> str | None:
        if event.type == "practice.event" and event.source.startswith("practice_recorder:"):
            return None
        with self._session_lock:
            if generation is None or generation is not self._subscription or not self.is_running:
                return None
            if self._sealing is not None:
                if event.type == "practice.start" or (
                    self._auto_start_on_skill
                    and event.type in ("skill.execution.start", "skill.invoke")
                ):
                    self.wait_for_seal()
                    self._sealing = None
                else:
                    return None
            if event.type == "practice.start":
                self._on_practice_start(event)
                return None
            if event.type == "practice.stop":
                self._on_practice_stop(event)
                return None
            if (
                self._session is None
                and self._auto_start_on_skill
                and event.type in ("skill.execution.start", "skill.invoke")
            ):
                self._auto_start_session_from_skill(event)
            if self._session is None:
                return None
            # A complete envelope on the shared bus can belong to another recorder.
            # Conflicting declarations about *our* recording are not foreign traffic.
            if (
                not direct
                and event.payload.get("schema_version") == SCHEMA_VERSION
                and event.payload.get("practice_id")
                and event.payload["practice_id"] != self._session.practice_id
                and event.metadata.get("practice_id") in (None, event.payload["practice_id"])
            ):
                return None
            try:
                envelope = self._record_event(event)
            except RecordingIdentityError:
                self._capture_errors += 1
                if direct:
                    raise
                logger.error("Rejected inconsistent Practice event, recording incomplete")
                return None
            except Exception:
                # Conversion can fail before a sequence ID exists. Watermarks
                # alone cannot distinguish that gap from a shorter recording.
                self._capture_errors += 1
                raise

        # Never call external subscribers while holding the recording lock.
        if self._publish_to_event_bus and self._legacy_event_bus is not None:
            try:
                self._legacy_event_bus.publish(
                    Event(
                        topic="practice.event",
                        payload=envelope.model_dump(mode="json"),
                        source=f"practice_recorder:{envelope.source}",
                    )
                )
            except Exception as e:
                logger.error("Failed to publish practice.event: %s", e)
        return envelope.event_id

    def _auto_start_session_from_skill(self, event: RuntimeEvent) -> None:
        """Create a default practice session when a skill starts without one."""
        payload = event.payload or {}
        skill_id = (
            payload.get("skill_name")
            or payload.get("skill_id")
            or event.metadata.get("skill_id")
            or "unknown"
        )
        robot_id = event.robot or event.metadata.get("robot_id") or self.robot_id
        practice_id = generate_practice_id()
        logger.info(
            "Auto-starting practice session %s for skill %s (robot %s)",
            practice_id,
            skill_id,
            robot_id,
        )
        self._on_practice_start(
            RuntimeEvent(
                id=practice_id,
                timestamp=event.timestamp,
                source="practice_recorder",
                robot=robot_id,
                body_id=event.body_id,
                type="practice.start",
                payload={
                    "practice_id": practice_id,
                    "robot_id": robot_id,
                    "skill_id": skill_id,
                    "sources": {"runtime": True, "skill": True},
                    "auto_started": True,
                },
                metadata={"trigger_event_id": event.id},
            )
        )

    def owns_recording(self, expected: PracticeSession) -> bool:
        """Wait for a start already in progress, without trusting a bus delivery ACK."""
        with self._session_lock:
            active = self._session
            return (
                active is not None
                and self._sealing is None
                and active.session_dir.absolute() == expected.session_dir.absolute()
                and session_identity(active) == session_identity(expected)
            )

    def _on_practice_start(self, event: RuntimeEvent) -> None:
        if self._session is not None:
            logger.warning(
                "PracticeRecorder received practice.start while already recording %s; ignoring",
                self._session.practice_id,
            )
            return

        try:
            with ExitStack() as resources:
                self._open_recording(event, resources)
                resources.pop_all()
        except BaseException:
            self._session = None
            self._writer = None
            self._catalog = None
            self._mcap_writer = None
            self._artifact_store = None
            self._mcap_path = None
            raise

    def _open_recording(self, event: RuntimeEvent, resources: ExitStack) -> None:
        payload = event.payload or {}
        practice_id = _token(payload.get("practice_id", generate_practice_id()), "practice ID")
        robot_id = payload.get("robot_id") or event.robot or self.robot_id
        robot_type = payload.get("robot_type") or event.metadata.get("robot_type")
        task_id = payload.get("task_id") or event.metadata.get("task_id")
        task_name = payload.get("task_name") or event.metadata.get("task_name")
        skill_id = payload.get("skill_id") or event.metadata.get("skill_id")
        session_id = _token(payload.get("session_id", event.id), "session ID")
        episode_id = _token(payload.get("episode_id", generate_episode_id()), "episode ID")
        session_metadata = _session_metadata(event)
        if event.body_id is not None and session_metadata.get("body_id") not in (None, event.body_id):
            raise RecordingIdentityError("conflicting primary body_id")
        declared = recording_identity(
            {
                "practice_id": practice_id,
                "robot_id": robot_id,
                "session_id": session_id,
                "episode_id": episode_id,
                "task_id": task_id or task_name,
                "skill_id": skill_id,
            },
            [payload, event.metadata, session_metadata, {"robot_id": event.robot}],
        )
        session_dir = self.layout.session_dir(practice_id)
        if "session_dir" in payload and (
            not isinstance(payload["session_dir"], str)
            or Path(payload["session_dir"]).absolute() != session_dir.absolute()
        ):
            raise RecordingIdentityError("unexpected session_dir for recording")
        self.layout.claim_recording(practice_id)
        start_time_utc = _format_utc(event.timestamp)
        start_time_ns = datetime_to_ns(event.timestamp)

        self._session_start_monotonic_ns = time.monotonic_ns()
        self._session = PracticeSession(
            practice_id=practice_id,
            robot_id=robot_id,
            task_id=task_id,
            task_name=task_name,
            skill_id=skill_id,
            session_dir=session_dir,
            start_time_ns=start_time_ns,
            start_time_utc=start_time_utc,
            robot_type=robot_type,
            session_id=session_id,
            episode_id=episode_id,
            tags=list(event.metadata.get("tags", [])),
            metadata={**session_metadata, **owner_fields(declared)},
        )
        if event.body_id:
            self._session.metadata["body_id"] = event.body_id
        self._session.metadata["sources"] = payload.get("sources", {})
        # Do not take claims of real execution from a producer-supplied envelope.
        self._session.metadata["evidence_domain"] = (
            "FIXTURE" if self._session.metadata.get("evidence_domain") == "FIXTURE" else "UNKNOWN"
        )
        self._session.metadata["seekdb_enabled"] = payload.get("seekdb_enabled", False)
        self._identity = session_identity(self._session)
        self._event_ids: set[str] = set()

        self._event_count = 0
        self._source_event_count = 0
        self._capture_errors = 0
        self._failure_labels = []
        self._summary = None
        self._jsonl_watermark = 0
        self._mcap_watermark = 0
        self._jsonl_completed.clear()
        self._mcap_completed.clear()
        self._last_flush_barrier = None
        for failed_set in self._failed_persist_sequences.values():
            failed_set.clear()

        self._writer = JsonlWriter(self.layout.events_jsonl_path(practice_id), rotate_mb=None)
        resources.callback(self._writer.close)
        self._catalog = PracticeCatalog(self.layout.catalog_db_path)
        resources.callback(self._catalog.close)
        self._artifact_store = ArtifactStore(self.layout.data_root, layout=self.layout)

        if self._config.mcap_enabled:
            try:
                self._mcap_path = self.layout.mcap_path(practice_id)
                self._mcap_writer = McapWriter(
                    self._mcap_path,
                    compression=self._config.mcap_compression,
                    chunk_size_bytes=self._config.mcap_chunk_size_bytes,
                    split_large_events=self._config.mcap_split_large_events,
                )
                resources.callback(self._mcap_writer.close)
                logger.info("MCAP recording enabled: %s", self._mcap_path)
            except Exception as e:
                logger.warning("Failed to enable MCAP recording: %s", e)
                self._mcap_writer = None
                self._mcap_path = None

        self.layout.write_manifest(
            self._session,
            sources=payload.get("sources", {}),
            seekdb_enabled=payload.get("seekdb_enabled", False),
        )

        self._catalog.claim_practice(
            {
                "practice_id": practice_id,
                "session_id": session_id,
                "episode_id": episode_id,
                "robot_id": robot_id,
                "robot_type": robot_type,
                "task_id": task_id,
                "task_name": task_name,
                "skill_id": skill_id,
                "start_time": start_time_utc,
                "manifest_path": str(self.layout.manifest_path(practice_id)),
                "events_jsonl_path": str(self.layout.events_jsonl_path(practice_id)),
                "outcome": "running",
            }
        )

        logger.info("PracticeRecorder started session: %s", practice_id)

    def _on_practice_stop(self, event: RuntimeEvent) -> None:
        if self._session is None:
            logger.warning("PracticeRecorder received practice.stop with no active session")
            return

        payload = event.payload or {}
        try:
            recording_identity(
                self._identity,
                [payload, event.metadata, _session_metadata(event), {"robot_id": event.robot}],
            )
        except RecordingIdentityError:
            logger.warning("Ignoring practice.stop for a different recording")
            return
        duration_ms = payload.get("duration_ms")
        if duration_ms is None:
            duration_ms = (
                datetime_to_ns(event.timestamp) - self._session.start_time_ns
            ) / 1_000_000.0

        def finish() -> None:
            self._finalize_runtime_session(
                payload.get("outcome", "UNKNOWN"),
                reward=payload.get("reward"),
                duration_ms=duration_ms,
                failure_labels=payload.get("failure_labels"),
                ended_at=_format_utc(event.timestamp),
            )

        if self._deferred_index is None and (
            self._writer is None or self._writer.bytes_written < self._ASYNC_SEAL_BYTES
        ):
            finish()
            return

        pending: Future[None] = Future()
        self._sealing = pending

        def seal() -> None:
            try:
                finish()
            except BaseException as exc:
                logger.exception("Practice finalization failed")
                # Do not retry a partial seal as a new UNKNOWN outcome on shutdown.
                if self._catalog is not None:
                    try:
                        self._catalog.close()
                    except Exception:
                        logger.exception("Could not close the failed recording catalog")
                pending.set_exception(exc)
            else:
                pending.set_result(None)

        try:
            threading.Thread(target=seal, name="practice-seal", daemon=False).start()
        except RuntimeError:
            # No thread available. Preserve the recording and normal error semantics.
            self._sealing = None
            finish()

    @property
    def finalizing(self) -> bool:
        pending = self._sealing
        return pending is not None and not pending.done()

    def wait_for_seal(self, timeout: float | None = None) -> None:
        """Wait for a large close to finish. A timeout leaves the owner running."""
        pending = self._sealing
        if pending is not None:
            pending.result(timeout=timeout)

    def _finalize_runtime_session(
        self,
        outcome: str,
        reward: float | None = None,
        duration_ms: float | None = None,
        failure_labels: list[str] | None = None,
        ended_at: str | None = None,
    ) -> None:
        if self._session is None:
            return

        if duration_ms is None:
            duration_ms = (time.monotonic_ns() - self._session_start_monotonic_ns) / 1_000_000.0
        ended_at = ended_at or _utc_now_iso()
        event_count = self._event_count

        # Commit-point barrier: before the manifest declares the session
        # complete, every produced event must be durably committed on each
        # persistence path.  A failure never aborts finalize (the robot must
        # not be blocked) but is logged CRITICAL so ``db reconcile`` and the
        # operator see the discrepancy.
        barrier = self._flush_barrier(event_count, None)
        writer, self._writer = self._writer, None
        if writer is not None:
            try:
                writer.close()
            except OSError as exc:
                logger.error("Failed to commit JSONL recording: %s", exc)
                barrier["ok"] = False
                barrier["jsonl_close_failed"] = True
        mcap_recording = self._seal_mcap(barrier, event_count)
        barrier["mcap_recording"] = mcap_recording
        if mcap_recording["status"] not in {"disabled", "sealed"}:
            barrier["ok"] = False
        self._session.metadata["flush_barrier"] = barrier
        if not barrier["ok"]:
            logger.critical(
                "Flush barrier not satisfied before finalizing session %s: %s",
                self._session.practice_id,
                barrier,
            )

        self._summary = PracticeSummary(
            practice_id=self._session.practice_id,
            robot_id=self._session.robot_id,
            outcome=outcome,
            reward=reward,
            duration_ms=duration_ms,
            event_count=event_count,
            artifact_dir=self._session.session_dir,
            mcap_path=self._mcap_path,
            failure_labels=failure_labels or list(self._failure_labels),
            end_time_utc=ended_at,
        )

        if self._catalog is not None:
            self._catalog.update_practice(
                self._session.practice_id,
                {
                    "end_time": ended_at,
                    "duration_ms": duration_ms,
                    "outcome": outcome,
                    "reward": reward,
                },
            )

        # Write v2 episode summary artifacts and catalog records.
        self._write_v2_episode_summary(
            outcome, reward, duration_ms, event_count, failure_labels, ended_at
        )

        sources = self._session.metadata.get("sources", {}) if self._session.metadata else {}
        seekdb_enabled = (
            self._session.metadata.get("seekdb_enabled", False) if self._session.metadata else False
        )

        self.layout.write_manifest(
            self._session,
            summary=self._summary,
            sources=sources,
            seekdb_enabled=seekdb_enabled,
            extra={"mcap_recording": mcap_recording},
        )
        self.layout.finalize_session(
            self._session.practice_id,
            self._session,
            self._summary,
            sources=sources,
        )

        # Backfill catalog v2 artifact records for the core session files
        # (events.jsonl / episode.json / manifest.yaml / timeline.jsonl) now
        # that every file is final.  ``practice verify --strict`` relies on
        # these hashes to detect post-hoc tampering of the raw event stream
        # and episode metadata.
        self._backfill_core_artifact_records()

        if mcap_recording["status"] == "sealed" and event_count:
            try:
                from rosclaw.practice.storage.recovery import save_recovery

                self._summary.recovery_sha256 = save_recovery(
                    self.layout, self._session.practice_id
                )
            except Exception:
                logger.exception("Could not save Practice recovery evidence")

        logger.info("PracticeRecorder stopped session: %s (%s)", self._session.practice_id, outcome)

        self._session = None
        self._deferred_index = None
        if self._catalog is not None:
            self._catalog.close()
            self._catalog = None

    def _seal_mcap(self, barrier: dict[str, Any], event_count: int) -> dict[str, str]:
        writer, self._mcap_writer = self._mcap_writer, None
        path, self._mcap_path = self._mcap_path, None
        if not self._config.mcap_enabled:
            return {"status": "disabled"}
        if writer is None or path is None:
            return {"status": "writer_unavailable"}
        try:
            writer.close()
        except Exception as exc:
            logger.error("Failed to close MCAP writer: %s", exc)
            return {"status": "close_failed"}
        if not barrier["ok"] or barrier["mcap_watermark"] < event_count:
            return {"status": "incomplete"}

        assert self._session is not None and self._catalog is not None
        practice_id = self._session.practice_id
        artifact_id = f"{practice_id}_events_mcap"
        try:
            self._catalog.insert_artifact_v2(
                {
                    "artifact_id": artifact_id,
                    "session_id": self._session.session_id or practice_id,
                    "episode_id": self._session.episode_id
                    or self._session.session_id
                    or practice_id,
                    "artifact_type": "events_mcap",
                    "path": str(path),
                    "sha256": ArtifactStore._compute_sha256(path),
                    "size_bytes": path.stat().st_size,
                    "schema_name": "mcap.event.stream",
                    "created_at": _utc_now_iso(),
                    "metadata": {"practice_id": practice_id},
                }
            )
        except Exception as exc:
            logger.error("Failed to register MCAP artifact %s: %s", artifact_id, exc)
            return {"status": "index_failed"}
        self._mcap_path = path
        return {"status": "sealed", "artifact_id": artifact_id}

    def _backfill_core_artifact_records(self) -> None:
        """Register hashes of the finalized core session files in catalog v2.

        Mirrors the coordinator's backfill so ``practice verify --strict``
        detects post-hoc modification of events.jsonl, episode.json and the
        session manifest regardless of which record path produced them.
        A failure here never aborts finalize (the robot must not be blocked);
        it is logged so the discrepancy is visible to operators.
        """
        if self._session is None or self._catalog is None:
            return
        practice_id = self._session.practice_id
        session_id = self._session.session_id or practice_id
        episode_id = self._session.episode_id or session_id
        entries = [
            (
                f"{practice_id}_events_jsonl",
                "events_jsonl",
                self.layout.events_jsonl_path(practice_id),
                "jsonl.event.stream",
            ),
            (
                f"{practice_id}_timeline_jsonl",
                "timeline_jsonl",
                self.layout.timeline_jsonl_path(practice_id),
                "jsonl.timeline",
            ),
            (
                f"{practice_id}_episode_json",
                "episode_json",
                self.layout.episode_json_path(practice_id),
                "json.episode_summary",
            ),
            (
                f"{practice_id}_manifest",
                "manifest",
                self.layout.manifest_path(practice_id),
                "yaml.snapshot",
            ),
        ]
        for artifact_id, artifact_type, path, schema_name in entries:
            try:
                if not path.exists():
                    continue
                stat = path.stat()
                self._catalog.insert_artifact_v2(
                    {
                        "artifact_id": artifact_id,
                        "session_id": session_id,
                        "episode_id": episode_id,
                        "artifact_type": artifact_type,
                        "path": str(path),
                        "sha256": ArtifactStore._compute_sha256(path),
                        "size_bytes": stat.st_size,
                        "schema_name": schema_name,
                        "created_at": _utc_now_iso(),
                        "metadata": {"practice_id": practice_id, "artifact_type": artifact_type},
                    }
                )
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed to backfill artifact %s: %s", artifact_id, exc)

    def _write_v2_episode_summary(
        self,
        outcome: str,
        reward: float | None,
        duration_ms: float | None,
        event_count: int,
        failure_labels: list[str] | None,
        ended_at: str,
    ) -> None:
        """Write episode summary to ArtifactStore and catalog v2 tables."""
        if self._session is None or self._artifact_store is None or self._catalog is None:
            return

        session_id = self._session.session_id or self._session.practice_id
        episode_id = self._session.episode_id or session_id
        if not episode_id:
            logger.warning("Cannot write episode summary: missing episode_id")
            return
        started_at = self._session.start_time_utc
        labels = failure_labels or list(self._failure_labels)

        summary_payload = EpisodeSummaryPayload(
            episode_id=episode_id,
            session_id=session_id,
            body_id=self._session.metadata.get("body_id"),
            skill_id=self._session.skill_id,
            policy_id=self._session.metadata.get("policy_id"),
            outcome=cast(
                Literal["success", "failure", "partial", "unknown"], _normalize_outcome(outcome)
            ),
            success=outcome == "SUCCESS",
            failure_labels=labels,
            event_count=event_count,
            metrics={
                "duration_ms": duration_ms,
                "reward": reward,
                "source_event_count": self._source_event_count,
            },
        )

        try:
            record = self._artifact_store.write_yaml(
                f"summary_{episode_id}",
                summary_payload.model_dump(mode="json"),
                session_id=session_id,
                episode_id=episode_id,
                artifact_type="summary",
                metadata={"schema_version": EpisodeSummaryPayload.__name__},
            )
            if self._catalog is not None:
                self._catalog.insert_artifact_v2(
                    {
                        "artifact_id": record.artifact_id,
                        "session_id": session_id,
                        "episode_id": episode_id,
                        "artifact_type": record.artifact_type,
                        "path": record.path,
                        "sha256": record.sha256,
                        "size_bytes": record.size_bytes,
                        "schema_name": record.schema_name,
                        "created_at": record.created_at,
                        "metadata": record.metadata,
                    }
                )
        except Exception as e:
            logger.error("Failed to write episode summary YAML: %s", e)

        try:
            self._catalog.insert_session(
                {
                    "session_id": session_id,
                    "practice_id": self._session.practice_id,
                    "body_id": self._session.metadata.get("body_id"),
                    "task_name": self._session.task_name,
                    "started_at": started_at,
                    "ended_at": ended_at,
                    "status": "closed",
                    "outcome": summary_payload.outcome,
                    "event_count": event_count,
                    "artifact_count": len(
                        self._artifact_store.list_artifacts(session_id, episode_id)
                    ),
                    "metadata": dict(self._session.metadata),
                }
            )
        except Exception as e:
            logger.error("Failed to insert session into catalog v2: %s", e)

        try:
            self._catalog.insert_episode(
                {
                    "episode_id": episode_id,
                    "session_id": session_id,
                    "body_id": self._session.metadata.get("body_id"),
                    "skill_id": self._session.skill_id,
                    "policy_id": self._session.metadata.get("policy_id"),
                    "started_at": started_at,
                    "ended_at": ended_at,
                    "outcome": summary_payload.outcome,
                    "success": summary_payload.success,
                    "failure_labels": labels,
                    "metrics": summary_payload.metrics,
                }
            )
        except Exception as e:
            logger.error("Failed to insert episode into catalog v2: %s", e)

    def _advance_path_watermark(self, path: str, sequence_id: int) -> None:
        """Advance a synchronous writer watermark only across contiguous IDs."""
        with self._lock:
            if path == "jsonl":
                completed = self._jsonl_completed
                watermark_name = "_jsonl_watermark"
            elif path == "mcap":
                completed = self._mcap_completed
                watermark_name = "_mcap_watermark"
            else:
                raise ValueError(f"unknown persistence path: {path}")
            watermark = int(getattr(self, watermark_name))
            if sequence_id > watermark:
                completed.add(sequence_id)
            while watermark + 1 in completed:
                watermark += 1
                completed.remove(watermark)
            setattr(self, watermark_name, watermark)

    def _record_event(self, event: RuntimeEvent) -> PracticeEventEnvelope:
        envelope = self._runtime_to_envelope(event)
        assert self._session is not None
        bind_recorded_event(
            self._identity, envelope, self._event_ids, event.metadata,
            _session_metadata(event), {"robot_id": event.robot},
        )
        self._session.metadata.update(owner_fields(self._identity))
        envelope.quality["evidence_domain"] = self._session.metadata["evidence_domain"]

        # Capture body_id from incoming events so the episode summary can be
        # indexed by body even when the session was started without one.
        if envelope.body_id and self._session is not None:
            self._session.metadata.setdefault("body_id", envelope.body_id)

        with self._lock:
            self._event_count += 1
            sequence_id = self._event_count
            envelope.sequence_id = sequence_id
            if envelope.event_type not in {"runtime.start", "runtime.stop"}:
                self._source_event_count += 1

        record = None
        byte_offset: int | None = None
        if self._writer is not None:
            try:
                record = envelope.model_dump(mode="json")
                byte_offset = self._writer.write(record)
                self._advance_path_watermark("jsonl", sequence_id)
            except Exception as e:
                logger.error("Failed to write event to JSONL: %s", e)
                byte_offset = None
                with self._lock:
                    self._failed_persist_sequences["jsonl"].add(sequence_id)
                self._advance_path_watermark("jsonl", sequence_id)

        if self._mcap_writer is not None:
            try:
                if not self._mcap_writer.write(record or envelope.model_dump(mode="json")):
                    raise ValueError("MCAP writer dropped a recording event")
                self._advance_path_watermark("mcap", sequence_id)
            except Exception as e:
                logger.error("Failed to write event to MCAP: %s", e)
                with self._lock:
                    self._failed_persist_sequences["mcap"].add(sequence_id)
                self._advance_path_watermark("mcap", sequence_id)

        if self._catalog is not None and self._deferred_index is None:
            try:
                self._catalog.insert_recorded_event(
                    envelope,
                    self.layout.events_jsonl_path(envelope.practice_id),
                    byte_offset,
                    timeout=0,
                )
            except queue.Full:
                if byte_offset is not None:
                    # A single cursor covers the whole suffix. No extra payload queue,
                    # no out-of-order writes and no SQL on the live subscriber.
                    self._deferred_index = (sequence_id, byte_offset)
                    logger.warning("Deferring Practice index from sequence %s", sequence_id)
                else:
                    self._failed_persist_sequences["catalog_events"].add(sequence_id)
                    self._catalog.advance_events_watermark(sequence_id)
                    self._catalog.advance_event_index_watermark(sequence_id)
            except Exception as e:
                logger.error("Failed to queue recording event and offset: %s", e)
                with self._lock:
                    self._failed_persist_sequences["catalog_events"].add(sequence_id)
                    if byte_offset is not None:
                        self._failed_persist_sequences["catalog_event_index"].add(sequence_id)
                self._catalog.advance_events_watermark(sequence_id)
                self._catalog.advance_event_index_watermark(sequence_id)
            else:
                if byte_offset is None:
                    self._catalog.advance_event_index_watermark(sequence_id)

        return envelope

    def _runtime_to_envelope(self, event: RuntimeEvent) -> PracticeEventEnvelope:
        if self._session is None:
            raise RuntimeError("No active practice session")
        payload = event.payload or {}

        # If a producer already embedded a full PracticeEventEnvelope, reuse it.
        if "practice_id" in payload and "schema_version" in payload:
            envelope = PracticeEventEnvelope(**payload)
            if (
                event.type not in ("practice.event", envelope.event_type)
                or (event.body_id is not None and envelope.body_id not in (None, event.body_id))
            ):
                raise RecordingIdentityError("conflicting recording event and envelope")
            for key in ("action_id", "frame_id", "parent_event_id"):
                value = event.metadata.get(key)
                if value is not None:
                    if not isinstance(value, str) or getattr(envelope, key) not in (None, value):
                        raise RecordingIdentityError(f"conflicting {key} on observation")
                    setattr(envelope, key, value)
            if envelope.body_id is None:
                envelope.body_id = event.body_id
            return envelope
        if "practice_id" in payload:
            recording_identity(self._identity, [payload])

        md = event.metadata or {}
        source = md.get("source", event.source)
        if source not in _ALLOWED_SOURCES:
            source = "system"

        ts_ns = datetime_to_ns(event.timestamp)
        ts_utc = _format_utc(event.timestamp)

        body_id = event.body_id or self._session.metadata.get("body_id")

        return PracticeEventEnvelope(
            practice_id=self._session.practice_id,
            session_id=self._session.session_id,
            episode_id=self._session.episode_id,
            robot_id=event.robot or self._session.robot_id,
            body_id=body_id,
            source=source,
            event_type=event.type,
            timestamp_ns=ts_ns,
            timestamp_utc=ts_utc,
            trace_id=md.get("trace_id") or self._session.practice_id,
            parent_event_id=md.get("parent_event_id"),
            task_id=md.get("task_id") or self._session.task_id,
            skill_id=md.get("skill_id") or self._session.skill_id,
            action_id=md.get("action_id"),
            payload=payload,
            payload_ref=md.get("payload_ref", {}),
            quality=md.get("quality", {}),
            tags=list(md.get("tags", [])),
            **{field: md[field] for field in PracticeCaptureMetadata.model_fields if field in md},
        )

    @property
    def session(self) -> PracticeSession | None:
        return None if self._sealing is not None else self._session

    @property
    def summary(self) -> PracticeSummary | None:
        with self._session_lock:
            if self.finalizing:
                return None
            self.wait_for_seal()
            return self._summary

    @property
    def last_flush_barrier(self) -> dict[str, Any] | None:
        """Result of the most recent :meth:`flush_barrier` call, if any."""
        with self._session_lock:
            if self.finalizing:
                return None
            self.wait_for_seal()
            return self._last_flush_barrier

    def flush_barrier(
        self,
        sequence_id: int | None = None,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        """Wait until every produced event up to *sequence_id* is persisted.

        "Persisted" means actually committed on each storage path — JSONL
        (synchronous), MCAP (synchronous), and the catalog batch writer —
        never merely dequeued from an in-memory queue.  Returns a
        machine-readable barrier report.
        """
        with self._session_lock:
            if self._sealing is not None:
                self.wait_for_seal(timeout_sec)
                assert self._last_flush_barrier is not None
                if sequence_id is not None and sequence_id > self._last_flush_barrier["target"]:
                    raise ValueError("sequence exceeds the sealed recording")
                return self._last_flush_barrier.copy()
            return self._flush_barrier(sequence_id, timeout_sec)

    def _catch_up_index(self, deadline: float) -> None:
        """Reproject the JSONL suffix only at an explicit barrier or on the seal worker."""
        if self._deferred_index is None:
            return
        assert self._catalog is not None and self._session is not None
        path = self.layout.events_jsonl_path(self._session.practice_id)
        sequence, offset = self._deferred_index
        with path.open("rb") as stream:
            stream.seek(offset)
            while sequence <= self._event_count:
                if time.monotonic() >= deadline:
                    return
                raw = stream.readline()
                if not raw.endswith(b"\n"):
                    raise ValueError("missing deferred event")
                event = PracticeEventEnvelope.model_validate(parse_json_object(raw), strict=True)
                if (
                    event.sequence_id != sequence
                    or event.timestamp_ns != event.utc_nanoseconds()
                    or event.practice_id != self._session.practice_id
                    or event.session_id != self._session.session_id
                    or event.episode_id != self._session.episode_id
                    or not {"event_id", "timestamp_ns", "timestamp_utc"} <= event.model_fields_set
                ):
                    raise ValueError("deferred event identity mismatch")
                self._catalog.insert_recorded_event(
                    event, path, offset, timeout=max(0.0, deadline - time.monotonic())
                )
                sequence += 1
                offset = stream.tell()
                self._deferred_index = (sequence, offset) if sequence <= self._event_count else None

    def _flush_barrier(self, sequence_id: int | None, timeout_sec: float | None) -> dict[str, Any]:
        with self._lock:
            target = sequence_id if sequence_id is not None else self._event_count
        if timeout_sec is None:
            timeout_sec = self._config.finalize_flush_timeout_sec

        catalog_report: dict[str, Any] = {
            "ok": True,
            "events_watermark": target,
            "event_index_watermark": target,
        }
        if self._catalog is not None and target > 0:
            if self._deferred_index is not None and target >= self._deferred_index[0]:
                deadline = time.monotonic() + timeout_sec
                try:
                    self._catch_up_index(deadline)
                except queue.Full:
                    pass  # A subsequent barrier can resume at the pending row.
                except (OSError, ValueError, RuntimeError) as exc:
                    logger.error(
                        "Could not rebuild deferred Practice index: %s", type(exc).__name__
                    )
                    if self._deferred_index is not None:
                        self._failed_persist_sequences["catalog_events"].add(
                            self._deferred_index[0]
                        )
                timeout_sec = (
                    max(0.0, deadline - time.monotonic()) if self._deferred_index is None else 0
                )
            catalog_report = self._catalog.flush_until(target, timeout_sec)

        with self._lock:
            jsonl_watermark = self._jsonl_watermark
            mcap_watermark = self._mcap_watermark
            failed_below_target = {
                path: sorted(seq for seq in seqs if seq <= target)
                for path, seqs in self._failed_persist_sequences.items()
            }
        jsonl_ok = jsonl_watermark >= target or self._writer is None or target == 0
        mcap_ok = mcap_watermark >= target or self._mcap_writer is None or target == 0
        gaps = {path: seqs for path, seqs in failed_below_target.items() if seqs}
        ok = bool(jsonl_ok and mcap_ok and catalog_report.get("ok", False) and not gaps)
        report = {
            "ok": ok,
            "target": target,
            "jsonl_watermark": jsonl_watermark,
            "mcap_watermark": mcap_watermark,
            "events_watermark": catalog_report.get("events_watermark"),
            "event_index_watermark": catalog_report.get("event_index_watermark"),
            "failed_sequences": gaps,
        }
        if "conflict_at" in catalog_report:
            report["event_conflict_at"] = catalog_report["conflict_at"]
        # Watermarks cover received samples only. A tripped subscription can
        # lose later samples before the recorder assigns a sequence number.
        if self._capture_errors:
            report.update(ok=False, capture_errors=self._capture_errors)
        if self._interrupted.is_set():
            report.update(ok=False, subscription_interrupted=True)
        self._last_flush_barrier = report
        return report

    # ------------------------------------------------------------------
    # Legacy DataFlywheel / EventBus API (preserved for compatibility)
    # ------------------------------------------------------------------

    def _on_skill_complete(self, event) -> None:
        """Handle skill.execution.complete and publish praxis.completed/failed."""
        if self._legacy_event_bus is None:
            return
        payload = event.payload if hasattr(event, "payload") else {}
        if not isinstance(payload, dict):
            return
        result = payload.get("result", {})
        status = result.get("status")
        correlation_id = (
            payload.get("correlation_id")
            or payload.get("episode_id")
            or payload.get("request_id")
            or ""
        )
        skill_name = payload.get("skill_name", "")

        self._failure_context["current_iteration"] += 1
        iteration = self._failure_context["current_iteration"]

        if status == "success":
            self._failure_context["previous_scores"].append(result.get("reward", 1.0))
            self._legacy_event_bus.publish(
                Event(
                    topic="praxis.completed",
                    payload={
                        "practice_id": correlation_id,
                        "episode_id": correlation_id,
                        "correlation_id": correlation_id,
                        "event_type": "praxis.completed",
                        "robot_id": self.robot_id,
                        "outcome": {
                            "status": "success",
                            "reward": result.get("reward", 1.0),
                            "skill_name": skill_name,
                            "details": {"details": result.get("details", {})},
                        },
                        "current_iteration": iteration,
                        "previous_scores": list(self._failure_context["previous_scores"]),
                        "timestamp": time.time(),
                    },
                    source="practice_recorder",
                    priority=EventPriority.NORMAL,
                )
            )
        elif status == "failure":
            error = result.get("error", "")
            self._failure_context["last_error"] = error
            self._failure_context["previous_scores"].append(result.get("reward", -1.0))
            self._legacy_event_bus.publish(
                Event(
                    topic="praxis.failed",
                    payload={
                        "practice_id": correlation_id,
                        "episode_id": correlation_id,
                        "correlation_id": correlation_id,
                        "event_type": "praxis.failed",
                        "robot_id": self.robot_id,
                        "outcome": {
                            "status": "failure",
                            "reward": result.get("reward", -1.0),
                            "skill_name": skill_name,
                            "details": {"details": result.get("details", {})},
                        },
                        "error_log": error,
                        "current_iteration": iteration,
                        "previous_scores": list(self._failure_context["previous_scores"]),
                        "timestamp": time.time(),
                    },
                    source="practice_recorder",
                    priority=EventPriority.HIGH,
                )
            )

    def _on_knowledge_ingest_complete(self, event) -> None:
        """Handle knowledge.ingest_complete and log to knowledge_ingest_log."""
        payload = event.payload if hasattr(event, "payload") else {}
        if not isinstance(payload, dict):
            return
        self._knowledge_ingest_log.append(
            {
                "practice_id": payload.get("practice_id", "unknown"),
                "knowledge_version": payload.get("knowledge_version", "unknown"),
                "status": payload.get("status", "unknown"),
                "ingest_timestamp": payload.get("timestamp", time.time()),
            }
        )

    def record_recovery_outcome(
        self, rule_id: str, success: bool, duration: float, correlation_id: str = ""
    ) -> None:
        """Record heuristic recovery outcome and publish event."""
        if self._legacy_event_bus is None:
            return
        self._legacy_event_bus.publish(
            Event(
                topic="heuristic.recovery_executed",
                payload={
                    "rule_id": rule_id,
                    "success": success,
                    "duration": duration,
                    "robot_id": self.robot_id,
                    "timestamp": time.time(),
                    "correlation_id": correlation_id,
                },
                source="practice_recorder",
                priority=EventPriority.NORMAL,
            )
        )
        logger.info("Published heuristic.recovery_executed for rule %s", rule_id)

    def start_recording(self) -> None:
        """Start a recording session."""
        if self.is_ready:
            self._ensure_flywheel()
        self._recording = True
        logger.info("Recording started")

    def stop_recording(self) -> None:
        """Stop recording."""
        self._recording = False
        logger.info("Recording stopped")

    def log_state(self, joint_positions: list[float], timestamp: float) -> None:
        """Log a robot state sample."""
        if not self._recording or self._flywheel is None:
            return
        import numpy as np

        from rosclaw.data.flywheel import RobotState as FlywheelRobotState

        state = FlywheelRobotState(
            timestamp=timestamp,
            joint_positions=np.array(joint_positions),
            joint_velocities=np.zeros(self.joint_dof),
            joint_torques=np.zeros(self.joint_dof),
        )
        self._flywheel.on_control_cycle(state)

    def mark_event(self, event_type: EventType, metadata: dict | None = None) -> str:
        """Mark an event in the recording."""
        if self.is_ready:
            self._ensure_flywheel()
        if self._flywheel is None:
            return ""
        return self._flywheel.trigger_event(event_type, metadata)

    def export_session(self, output_path: Path) -> Path:
        """Export recorded session to LeRobot format."""
        if self.is_ready:
            self._ensure_flywheel()
        if self._flywheel is None:
            raise RuntimeError("Flywheel not initialized")
        return self._flywheel.export_to_lerobot(output_path)

    def record_praxis_event(
        self,
        event=None,
        event_id: str = "",
        event_type: str = "",
        instruction: str = "",
        metadata: dict | None = None,
    ) -> str:
        """Record a praxis event on the timeline."""
        if not self._recording or self._flywheel is None:
            return ""

        from rosclaw.core.types import PraxisEvent
        from rosclaw.data.flywheel import EventType as FlywheelEventType

        if isinstance(event, PraxisEvent):
            data = {
                "event_id": event.event_id,
                "event_type": event.event_type,
                "instruction": event.agent_instruction,
                "duration_sec": event.duration_sec,
                "cot_trace": event.cot_trace,
                "trajectory": event.trajectory,
            }
            try:
                fw_type = FlywheelEventType[event.event_type.upper()]
            except KeyError:
                fw_type = FlywheelEventType.MILESTONE
            return self._flywheel.trigger_event(fw_type, data)

        try:
            fw_type = FlywheelEventType[event_type.upper()]
        except KeyError:
            fw_type = FlywheelEventType.MILESTONE
        return self._flywheel.trigger_event(
            fw_type,
            {
                "event_id": event_id,
                "instruction": instruction,
                **(metadata or {}),
            },
        )

    @property
    def is_recording(self) -> bool:
        """Check if currently recording."""
        return self._recording

    @property
    def failure_context(self) -> dict:
        """Get current failure context."""
        return self._failure_context.copy()

    @property
    def knowledge_ingest_log(self) -> list[dict]:
        """Get knowledge ingest completion log."""
        return self._knowledge_ingest_log.copy()


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _format_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")
