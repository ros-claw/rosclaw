"""PracticeCoordinator - Physical Data Flywheel Runtime core."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from rosclaw.contracts.observation import observation_kind
from rosclaw.core.event_bus import Event, EventBus
from rosclaw.core.lifecycle import LifecycleMixin, LifecycleState
from rosclaw.memory.seekdb_client import StructuredStore
from rosclaw.practice.adapters.base import SourceAdapter
from rosclaw.practice.adapters.mock_agent_adapter import MockAgentAdapter
from rosclaw.practice.adapters.mock_runtime_adapter import MockRuntimeAdapter
from rosclaw.practice.adapters.sense_adapter import SenseAdapter
from rosclaw.practice.artifact_store import ArtifactStore
from rosclaw.practice.config import PracticeConfig, PracticeSession, PracticeSummary
from rosclaw.practice.ids import generate_episode_id, generate_session_id
from rosclaw.practice.schemas import PracticeEventEnvelope, utc_from_ns
from rosclaw.practice.seekdb_ingestor import PracticeFactIngestor
from rosclaw.practice.storage.catalog import PracticeCatalog
from rosclaw.practice.storage.events import (
    RecordingIdentityError,
    bind_recorded_event,
    manifest_digest,
    owner_fields,
    recording_fingerprint,
    recording_identity,
    session_identity,
)
from rosclaw.practice.storage.layout import PracticeLayout, generate_practice_id
from rosclaw.practice.writers.jsonl_writer import JsonlWriter
from rosclaw.runtime.bus import RuntimeBus
from rosclaw.runtime.event import RuntimeEvent

# ADR-0010 compat (PR-DF-01): keep the pre-rename module attribute
SeekDBClient = StructuredStore

logger = logging.getLogger("rosclaw.practice.coordinator")


class PracticeCoordinator(LifecycleMixin):
    """Coordinates a practice session: adapters, writers, catalog, SeekDB."""

    def __init__(
        self,
        config: PracticeConfig | None = None,
        runtime_bus: RuntimeBus | None = None,
        recorder=None,
    ):
        super().__init__()
        self.config = config or PracticeConfig()
        self.layout = PracticeLayout(self.config.data_root)
        self.catalog = PracticeCatalog(self.layout.catalog_db_path)
        try:
            self._assemble(runtime_bus, recorder)
        except BaseException:
            self.catalog.close()
            raise

    def _assemble(self, runtime_bus, recorder) -> None:
        """Finish construction inside the catalog ownership boundary."""
        self._adapters_built = False
        self._event_bus = self.config.event_bus or EventBus()
        self._runtime_bus = runtime_bus or RuntimeBus(event_bus=self._event_bus)
        self._recorder = recorder
        self._adapters: list[SourceAdapter] = []
        self._writer: JsonlWriter | None = None
        self._session: PracticeSession | None = None
        self._summary: PracticeSummary | None = None
        self._poll_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._stop_cleanup_pending = False
        self._stop_session_finalized = False
        self._poll_hz = 10.0
        self._event_count = 0
        self._source_event_count = 0
        self._dds_observed = False
        self._failure_labels: list[str] = []
        self._lock = threading.RLock()

    @property
    def event_bus(self) -> EventBus:
        """Public access to the coordinator's event bus for subscribers."""
        return self._event_bus

    @property
    def runtime_bus(self) -> RuntimeBus:
        """Public access to the RuntimeBus."""
        return self._runtime_bus

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        if self._stop_cleanup_pending:
            raise RuntimeError("Practice cleanup is incomplete; retry stop() before initializing")
        super().initialize()

    def stop(self) -> None:
        if self.state is not LifecycleState.STOPPED or not self._stop_cleanup_pending:
            super().stop()
            return
        # LifecycleMixin moves to STOPPED even if shutdown raised. Only this
        # coordinator retains work that can be retried in that state.
        self._lifecycle_state = LifecycleState.SHUTTING_DOWN
        try:
            self._do_stop()
        finally:
            self._lifecycle_state = LifecycleState.STOPPED

    def _do_initialize(self) -> None:
        # A failed stop may have left a producer alive. Do not forget its
        # identity or retire its database resources during reinitialization.
        if self._poll_thread is not None and self._poll_thread.is_alive():
            raise RuntimeError("Cannot initialize while the previous poll thread is alive")
        try:
            self.catalog.resume_writers()
            self.layout.ensure_directories()
            self._session = None
            self._poll_thread = None
            if not self._adapters_built:
                previous = list(self._adapters)
                try:
                    self._build_adapters()
                except BaseException:
                    self._adapters = previous
                    raise
                self._adapters_built = True
        except BaseException:
            self.catalog.suspend_writers()
            raise

    def _do_start(self) -> None:
        self._start_session()

    def _do_stop(self) -> None:
        self._stop_cleanup_pending = True
        if self._session is not None and not self._stop_session_finalized:
            self._stop_session()
            self._stop_session_finalized = True
        # Session finalization needs the catalog writers, including a retry
        # after a poll timeout. Once finalized, retry only the final drain.
        self.catalog.suspend_writers()
        self._stop_cleanup_pending = False
        if self._session is not None:
            logger.info("Practice session stopped: %s", self._session.practice_id)

    # ------------------------------------------------------------------
    # Adapter setup
    # ------------------------------------------------------------------

    def _build_adapters(self) -> None:
        sources = self.config.sources
        if self.config.mock:
            if sources.agent:
                self._adapters.append(
                    MockAgentAdapter(
                        self.config.robot_id, task=self.config.task_name or "mock task"
                    )
                )
            if sources.runtime:
                self._adapters.append(MockRuntimeAdapter(self.config.robot_id))
        if sources.dds:
            existing = [a for a in self._adapters if a.source_name == "dds"]
            if existing:
                if len(existing) != 1 or self.config.sense_runtime is not None or self.config.mock:
                    raise ValueError("Configure exactly one DDS source")
                if isinstance(existing[0], SenseAdapter) and existing[0].mock:
                    raise ValueError("Mock DDS requires explicit mock mode")
                return
            self._adapters.append(
                SenseAdapter(
                    self.config.robot_id,
                    sense_runtime=self.config.sense_runtime,
                    mock=self.config.mock,
                )
            )

    def register_adapter(self, adapter: SourceAdapter) -> None:
        if adapter.source_name == "dds" and (self._adapters_built or not self.config.sources.dds):
            raise ValueError("Register the requested DDS adapter before initialize()")
        self._adapters.append(adapter)

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def _start_session(self) -> None:
        try:
            self._assemble_session()
        except BaseException as exc:
            self._stop_event.set()
            if self._poll_thread is not None and self._poll_thread.ident is not None:
                self._poll_thread.join(timeout=2.0)
                if self._poll_thread.is_alive():
                    raise RuntimeError("Practice poll thread survived failed startup") from exc
            try:
                for adapter in self._adapters:
                    adapter.stop()
                if self._writer is not None:
                    self._writer.close()
                    self._writer = None
            finally:
                self.catalog.suspend_writers()
            self._session = None
            raise

    def _assemble_session(self) -> None:
        self._stop_session_finalized = False
        self._source_event_count = 0
        self._dds_observed = False
        self._failure_labels = []
        declared = recording_identity({}, [vars(self.config)])
        practice_id = generate_practice_id()
        session_id = generate_session_id()
        episode_id = generate_episode_id()
        session_dir = (
            self.layout.claim_recording(practice_id)
            if self._recorder is None
            else self.layout.session_dir(practice_id)
        )
        self._session_start_monotonic_ns = time.monotonic_ns()
        start_ns = time.time_ns()
        start_utc = utc_from_ns(start_ns)
        self._session = PracticeSession(
            practice_id=practice_id,
            session_id=session_id,
            episode_id=episode_id,
            robot_id=self.config.robot_id,
            robot_type=self.config.robot_type,
            task_id=self.config.task_id,
            task_name=self.config.task_name,
            skill_id=self.config.skill_id,
            session_dir=session_dir,
            start_time_ns=start_ns,
            start_time_utc=start_utc,
        )
        # The session owns its instance identity even if the next run is reconfigured.
        body_id = self.config.body_id
        self._session.metadata.update(owner_fields(declared))
        self._session.metadata["evidence_domain"] = "FIXTURE" if self.config.mock else "UNKNOWN"
        self._identity = session_identity(self._session)
        self._event_ids: set[str] = set()
        if body_id:
            self._session.metadata["body_id"] = body_id
        self._event_count = 0
        self._summary = None

        if self._recorder is None:
            self._writer = JsonlWriter(
                self.layout.events_jsonl_path(practice_id),
                rotate_mb=self.config.recorder.jsonl_rotate_mb
                if self.config.recorder.jsonl_rotate_mb > 0
                else None,
            )
            self.catalog.claim_practice(
                {
                    "practice_id": practice_id,
                    "session_id": session_id,
                    "episode_id": episode_id,
                    "robot_id": self.config.robot_id,
                    "robot_type": self.config.robot_type,
                    "task_id": self.config.task_id,
                    "task_name": self.config.task_name,
                    "skill_id": self.config.skill_id,
                    "start_time": start_utc,
                    "manifest_path": str(self.layout.manifest_path(practice_id)),
                    "events_jsonl_path": str(self.layout.events_jsonl_path(practice_id)),
                    "outcome": "running",
                }
            )
            self.layout.write_manifest(
                self._session,
                sources=self._sources_dict(),
                seekdb_enabled=self.config.seekdb.integration_enabled,
            )
        else:
            self._runtime_bus.publish(
                RuntimeEvent(
                    type="practice.start",
                    source="practice_coordinator",
                    robot=self.config.robot_id,
                    body_id=body_id,
                    payload={
                        "practice_id": practice_id,
                        "robot_id": self.config.robot_id,
                        "robot_type": self.config.robot_type,
                        "task_id": self.config.task_id,
                        "task_name": self.config.task_name,
                        "skill_id": self.config.skill_id,
                        "session_id": session_id,
                        "episode_id": episode_id,
                        "session_dir": str(session_dir),
                        "sources": self._sources_dict(),
                        "seekdb_enabled": self.config.seekdb.integration_enabled,
                    },
                    metadata={"trace_id": practice_id, "session_metadata": dict(self._session.metadata)},
                )
            )
            if not self._recorder.owns_recording(self._session):
                raise RecordingIdentityError("recorder did not accept this session")

        for adapter in self._adapters:
            try:
                adapter.start(self._session)
            except Exception as e:
                if adapter.source_name == "dds":
                    raise
                logger.error("Failed to start adapter %s: %s", adapter.source_name, e)

        if self.config.sources.runtime:
            self._emit(
                PracticeEventEnvelope(
                    practice_id=practice_id,
                    robot_id=self.config.robot_id,
                    source="runtime",
                    event_type="runtime.start",
                    timestamp_ns=start_ns,
                    timestamp_utc=start_utc,
                    trace_id=practice_id,
                    payload={"phase": "start", "sources": self._sources_dict()},
                    tags=["runtime", "start"],
                )
            )

        if self.config.publish_to_event_bus:
            self._event_bus.publish(
                Event(
                    topic="practice.session_started",
                    payload={
                        "practice_id": practice_id,
                        # PR-DF-16B: session/episode ids ride BOTH lifecycle
                        # events so consumers key buffers consistently.
                        "session_id": self._session.session_id if self._session else None,
                        "episode_id": self._session.episode_id if self._session else None,
                        "robot_id": self.config.robot_id,
                        "task_id": self.config.task_id,
                        "task_name": self.config.task_name,
                        "skill_id": self.config.skill_id,
                        "session_dir": str(session_dir),
                        "semantic_intent": self.config.task_name or "",
                    },
                    source="practice_coordinator",
                )
            )

        self._stop_event.clear()
        self._poll_thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._poll_thread.start()

        logger.info("Practice session started: %s", practice_id)

    def _stop_session(self) -> None:
        self._stop_event.set()
        if self._poll_thread is not None:
            self._poll_thread.join(timeout=2.0)
            if self._poll_thread.is_alive():
                raise RuntimeError("Practice poll thread is still alive; retry stop()")

        for adapter in self._adapters:
            try:
                adapter.stop()
            except Exception as e:
                if adapter.source_name == "dds":
                    self.record_failure(["dds_stop_failed"])
                logger.error(
                    "Failed to stop adapter %s (%s)", adapter.source_name, type(e).__name__
                )

        duration_ms: float | None = None
        if self._session is not None:
            duration_ms = (time.monotonic_ns() - self._session_start_monotonic_ns) / 1_000_000.0

        if self.config.sources.runtime and self._session is not None:
            self._emit(
                PracticeEventEnvelope(
                    practice_id=self._session.practice_id,
                    robot_id=self.config.robot_id,
                    source="runtime",
                    event_type="runtime.stop",
                    trace_id=self._session.practice_id,
                    payload={
                        "phase": "stop",
                        "event_count": self._event_count,
                        "duration_ms": duration_ms,
                    },
                    tags=["runtime", "stop"],
                )
            )

        # Rows are buffered. Resolve ownership before reporting success or projecting facts.
        catalog_ok = "recording_write_failed" not in self._failure_labels
        if self._recorder is None:
            try:
                self.catalog.flush()
            except RecordingIdentityError:
                self.record_failure(["event_identity_conflict"])
                catalog_ok = False
            except RuntimeError:
                self.record_failure(["recording_write_failed"])
                catalog_ok = False

        # Determine outcome. A session that wrote no events at all is never
        # considered successful. Runtime lifecycle events alone are not enough
        # when real data sources were requested.
        requested_sources = self._sources_dict()
        requested_non_runtime = {k: v for k, v in requested_sources.items() if k != "runtime" and v}

        if requested_sources["dds"] and not self._dds_observed:
            self.record_failure(["dds_observations_missing"])

        if self._event_count == 0:
            outcome = "FAILED"
            reward = 0.0
            failure_labels = ["zero_events", *self._failure_labels]
        elif self._failure_labels:
            outcome = "FAILED"
            reward = 0.0
            failure_labels = list(self._failure_labels)
        elif requested_non_runtime and self._source_event_count == 0:
            outcome = "FAILED"
            reward = 0.0
            failure_labels = ["zero_events"]
        else:
            outcome = "SUCCESS"
            reward = 0.0
            failure_labels = []

        self._summary = PracticeSummary(
            practice_id=self._session.practice_id if self._session else "unknown",
            robot_id=self.config.robot_id,
            outcome=outcome,
            reward=reward,
            duration_ms=duration_ms,
            event_count=self._event_count,
            artifact_dir=self._session.session_dir if self._session else None,
            failure_labels=failure_labels,
        )

        if self._recorder is None:
            self.catalog.update_practice(
                self._session.practice_id if self._session else "unknown",
                {
                    "end_time": _utc_now_iso(),
                    "duration_ms": duration_ms,
                    "outcome": outcome,
                    "reward": reward,
                },
            )

            if self._writer is not None:
                self._writer.close()
                self._writer = None

            if self._session is not None:
                seekdb_integration_enabled = self.config.seekdb.integration_enabled
                seekdb_sql_enabled = self.config.seekdb.sql_ingestion_enabled

                # Finalize the session files (episode.json, events.jsonl).
                self.layout.finalize_session(
                    self._session.practice_id,
                    self._session,
                    self._summary,
                    sources=self._sources_dict(),
                )

                # Backfill catalog v2 session/episode records for the legacy
                # file-backed path so ``practice query`` and ``verify`` work.
                try:
                    self.catalog.insert_session(
                        {
                            "session_id": self._session.session_id,
                            "practice_id": self._session.practice_id,
                            "body_id": self._session.metadata.get("body_id"),
                            "task_name": self._session.task_name,
                            "started_at": self._session.start_time_utc,
                            "ended_at": _utc_now_iso(),
                            "status": "closed",
                            "outcome": outcome,
                            "event_count": self._event_count,
                            "artifact_count": 0,
                            "metadata_json": json.dumps(self._session.metadata),
                        }
                    )
                except Exception as e:
                    logger.error("Failed to insert session into catalog v2: %s", e)

                try:
                    self.catalog.insert_episode(
                        {
                            "episode_id": self._session.episode_id,
                            "session_id": self._session.session_id,
                            "body_id": self._session.metadata.get("body_id"),
                            "skill_id": self._session.skill_id,
                            "policy_id": self._session.metadata.get("policy_id"),
                            "started_at": self._session.start_time_utc,
                            "ended_at": _utc_now_iso(),
                            "outcome": outcome,
                            "success": 1 if outcome == "SUCCESS" else 0,
                            "failure_labels_json": json.dumps(failure_labels),
                            "metrics_json": json.dumps(
                                {
                                    "reward": reward,
                                    "duration_ms": duration_ms,
                                    "source_event_count": self._source_event_count,
                                }
                            ),
                        }
                    )
                except Exception as e:
                    logger.error("Failed to insert episode into catalog v2: %s", e)

                # PR-DF-04 (data flywheel §19): session close runs the fact
                # pipeline as one observable chain —
                #   verify raw data → extract facts → structured ingest.
                # Verification is recorded on the summary and never blocks
                # the close; a failed verification still ingests (the facts
                # say what the data showed, including its defects) but the
                # report is there for ``practice verify``/doctor to surface.
                self._verify_session_facts()
                if seekdb_sql_enabled and catalog_ok:
                    try:
                        report = self._ingest_seekdb()
                        self._summary.seekdb_committed = report.committed
                        self._summary.seekdb_reconciled = report.success
                        if not report.success:
                            logger.error(
                                "Practice ingest needs reconciliation for %s",
                                self._session.practice_id,
                            )
                    except Exception as e:
                        logger.error("SeekDB commit unconfirmed (%s)", type(e).__name__)

                # Write the final manifest *after* SeekDB ingestion so the
                # committed flag is stable, then compute artifact hashes from the
                # final files.  This prevents strict verify from seeing a stale
                # manifest sha256.
                self.layout.write_manifest(
                    self._session,
                    summary=self._summary,
                    sources=self._sources_dict(),
                    seekdb_enabled=seekdb_integration_enabled,
                )

                # Backfill catalog v2 artifact records for the files we just
                # wrote, so ``practice verify`` does not warn about missing v2
                # artifact entries.
                try:
                    artifact_entries = self._build_v2_artifact_records(self._session)
                    session_id = self._session.session_id
                    assert session_id is not None
                    for record in artifact_entries:
                        try:
                            self.catalog.insert_artifact_v2(record)
                        except Exception as e:
                            logger.error(
                                "Failed to insert artifact %s into catalog v2: %s",
                                record.get("artifact_id"),
                                e,
                            )
                    self.catalog.update_session(
                        session_id,
                        {"artifact_count": len(artifact_entries)},
                    )
                except Exception as e:
                    logger.error("Failed to backfill catalog v2 artifacts: %s", e)

            if self.config.publish_to_event_bus and self._session is not None:
                self._event_bus.publish(
                    Event(
                        topic="practice.session_finished",
                        payload=self._finished_payload(outcome, reward, duration_ms),
                        source="practice_coordinator",
                    )
                )
        else:
            if self._session is not None:
                self._runtime_bus.publish(
                    RuntimeEvent(
                        type="practice.stop",
                        source="practice_coordinator",
                        robot=self.config.robot_id,
                        body_id=self._session.metadata.get("body_id"),
                        payload={
                            "practice_id": self._session.practice_id,
                            "outcome": outcome,
                            "reward": reward,
                            "duration_ms": duration_ms,
                            "event_count": self._event_count,
                            "failure_labels": failure_labels,
                            "sources": self._sources_dict(),
                            "seekdb_enabled": self.config.seekdb.integration_enabled,
                        },
                        metadata={"trace_id": self._session.practice_id},
                    )
                )
            if self.config.publish_to_event_bus and self._session is not None:
                self._event_bus.publish(
                    Event(
                        topic="practice.session_finished",
                        payload=self._finished_payload(outcome, reward, duration_ms),
                        source="practice_coordinator",
                    )
                )

    # ------------------------------------------------------------------
    # Event loop
    # ------------------------------------------------------------------

    def _poll_loop(self) -> None:
        interval = 1.0 / self._poll_hz
        while not self._stop_event.is_set():
            self.tick()
            self._stop_event.wait(interval)

    def tick(self) -> None:
        """Poll all adapters once and emit captured events."""
        if self._session is None:
            return
        for adapter in self._adapters:
            try:
                for event in adapter.poll():
                    if adapter.source_name == "dds":
                        if not self._valid_dds_event(event):
                            self.record_failure(["dds_invalid_event"])
                            continue
                        self._dds_observed = True
                    self._emit(event)
            except RecordingIdentityError:
                self.record_failure(["recording_identity_mismatch"])
            except Exception as e:
                if adapter.source_name == "dds":
                    self.record_failure(["dds_poll_failed"])
                    continue
                logger.error("Adapter %s poll failed: %s", adapter.source_name, e)

    def _valid_dds_event(self, event: PracticeEventEnvelope) -> bool:
        if (
            self._session is None
            or event.source != "dds"
            or event.robot_id != self.config.robot_id
            or event.practice_id != self._session.practice_id
            or event.event_type == "dds.collect_error"
            or not event.payload
        ):
            return False
        source = event.quality.get("source", "dds")
        kind = observation_kind(source) if isinstance(source, str) else "unavailable"
        expected = "synthetic" if self.config.mock else "unverified"
        return kind == expected and event.quality.get("observation_kind", kind) == expected

    def emit_event(self, event: PracticeEventEnvelope) -> None:
        """Public entry for external callers to inject events."""
        if not self.is_running or self._stop_event.is_set():
            raise RuntimeError("Practice is not accepting events")
        self._emit(event)

    def record_failure(self, labels: list[str]) -> None:
        """Record failure labels that will force the session outcome to FAILED."""
        with self._lock:
            for label in labels:
                if label not in self._failure_labels:
                    self._failure_labels.append(label)

    def _emit(self, event: PracticeEventEnvelope) -> None:
        if self._session is not None:
            with self._lock:
                bind_recorded_event(self._identity, event, self._event_ids)
                self._session.metadata.update(owner_fields(self._identity))
            if event.trace_id is None:
                event.trace_id = self._session.practice_id
            if event.body_id is None:
                event.body_id = self._session.metadata.get("body_id")
            event.quality["evidence_domain"] = self._session.metadata["evidence_domain"]
        with self._lock:
            self._event_count += 1
            event.sequence_id = self._event_count
            if event.event_type not in {"runtime.start", "runtime.stop"}:
                self._source_event_count += 1

        if self._recorder is None:
            # Legacy file-backed path.
            # Local JSONL
            if self._writer is not None:
                try:
                    self._writer.write(event.model_dump(mode="json"))
                except Exception as e:
                    self.record_failure(["recording_write_failed"])
                    logger.error("Failed to write event to JSONL (%s)", type(e).__name__)

            # Local catalog
            try:
                self.catalog.insert_envelope(event)
            except Exception as e:
                self.record_failure(["recording_write_failed"])
                logger.error("Failed to insert event into catalog: %s", e)

            # EventBus
            if self.config.publish_to_event_bus:
                try:
                    self._event_bus.publish(
                        Event(
                            topic="practice.event",
                            payload=event.model_dump(mode="json"),
                            source=f"practice_coordinator:{event.source}",
                        )
                    )
                except Exception as e:
                    logger.error("Failed to publish practice.event: %s", e)
        else:
            # Runtime Kernel v2 path: publish a RuntimeEvent for the recorder.
            try:
                self._runtime_bus.publish(
                    RuntimeEvent(
                        type=event.event_type,
                        source=event.source,
                        robot=event.robot_id,
                        body_id=event.body_id,
                        payload=event.model_dump(mode="json"),
                        metadata={
                            "trace_id": event.trace_id or event.practice_id,
                            "source": event.source,
                            "task_id": event.task_id,
                            "skill_id": event.skill_id,
                            "action_id": event.action_id,
                            "frame_id": event.frame_id,
                            "tags": event.tags,
                            "quality": event.quality,
                            "payload_ref": event.payload_ref,
                            "parent_event_id": event.parent_event_id,
                            "source_timestamp_ns": event.source_timestamp_ns,
                        },
                    )
                )
            except Exception as e:
                self.record_failure(["recording_publish_failed"])
                logger.error("Failed to publish runtime event (%s)", type(e).__name__)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _build_v2_artifact_records(self, session: PracticeSession) -> list[dict[str, Any]]:
        """Build catalog v2 artifact records for files written by finalize_session."""
        practice_id = session.practice_id
        records: list[dict[str, Any]] = []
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
            if not path.exists():
                continue
            if artifact_type == "events_jsonl":
                digest, size = recording_fingerprint(path)
            else:
                digest, size = ArtifactStore._compute_sha256(path), path.stat().st_size
            records.append(
                {
                    "artifact_id": artifact_id,
                    "session_id": session.session_id,
                    "episode_id": session.episode_id,
                    "artifact_type": artifact_type,
                    "path": str(path),
                    "sha256": digest,
                    "size_bytes": size,
                    "schema_name": schema_name,
                    "created_at": _utc_now_iso(),
                    "metadata_json": json.dumps(
                        {"practice_id": practice_id, "artifact_type": artifact_type}
                    ),
                }
            )
        return records

    def _make_seekdb_client(self) -> StructuredStore | None:
        """Create a SeekDB client from the configured SQL URL."""
        url = self.config.seekdb.url
        if not url:
            return None
        from .config import practice_store

        return practice_store(url=url)

    def _finished_payload(self, outcome: str, reward: Any, duration_ms: Any) -> dict[str, Any]:
        """PR-DF-16B (phase-II §5.4-5.5): the finished event carries everything
        the learning chain needs — published only after events/episode/manifest/
        artifact records are all final."""
        session = self._session
        if session is None:
            return {
                "practice_id": None,
                "robot_id": self.config.robot_id,
                "outcome": outcome,
                "reward": reward,
                "duration_ms": duration_ms,
                "event_count": self._event_count,
            }
        directory = self.layout.session_dir(session.practice_id)
        return {
            "practice_id": session.practice_id,
            "session_id": session.session_id,
            "episode_id": session.episode_id,
            "robot_id": session.robot_id,
            "body_id": session.metadata.get("body_id"),
            "task_id": session.task_id or session.task_name,
            "skill_id": session.skill_id,
            "session_dir": str(directory),
            "outcome": outcome,
            "reward": reward,
            "duration_ms": duration_ms,
            "event_count": self._event_count,
            "fact_verify": getattr(self._summary, "fact_verify", None),
            "manifest_hash": manifest_digest(directory) or None,
        }

    def _verify_session_facts(self) -> Any:
        """Verify raw session data at close (PR-DF-04): idempotent, non-blocking,
        observable.  Returns the VerificationReport or None on any failure."""
        if self._session is None:
            return None
        try:
            from rosclaw.practice.verifier import PracticeVerifier

            report = PracticeVerifier(self.config.data_root).verify(
                self._session.practice_id, expect_manifest=False
            )
            errors = sum(1 for i in report.issues if i.level == "error")
            warnings = sum(1 for i in report.issues if i.level == "warning")
            if self._summary is not None:
                self._summary.fact_verify = {
                    "passed": report.passed,
                    "errors": errors,
                    "warnings": warnings,
                }
            if not report.passed:
                logger.warning(
                    "Session %s fact-verify: %d errors, %d warnings",
                    self._session.practice_id,
                    errors,
                    warnings,
                )
            return report
        except Exception as exc:  # noqa: BLE001
            logger.info("Session fact-verify unavailable: %s", exc)
            return None

    def _ingest_seekdb(self) -> Any:
        """Extract facts and ingest the current session into SeekDB."""
        client = self._make_seekdb_client()
        if client is None:
            raise ValueError("SeekDB enabled but no URL configured")
        if self._session is None:
            raise ValueError("No active session to ingest")
        with PracticeFactIngestor(
            self.config.data_root, seekdb_client=client, layout=self.layout
        ) as ingestor:
            return ingestor.ingest_practice(self._session.practice_id)

    def _sources_dict(self) -> dict[str, bool]:
        return {
            "dds": self.config.sources.dds,
            "ros2": self.config.sources.ros2,
            "camera": self.config.sources.camera,
            "agent": self.config.sources.agent,
            "provider": self.config.sources.provider,
            "sandbox": self.config.sources.sandbox,
            "runtime": self.config.sources.runtime,
            "human": self.config.sources.human,
        }

    @property
    def session(self) -> PracticeSession | None:
        return self._session

    @property
    def summary(self) -> PracticeSummary | None:
        return self._summary


def _utc_now_iso() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat().replace("+00:00", "Z")
