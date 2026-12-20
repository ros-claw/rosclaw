"""Read-only validation of a bounded ROSClaw Practice recording."""

from __future__ import annotations

import hashlib
import io
import json
import struct
import zlib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from rosclaw import __version__
from rosclaw.contracts.common import canonical_json
from rosclaw.practice.schemas import CaptureId, CaptureInteger, PracticeCaptureMetadata
from rosclaw.sandbox.validation import CheckResult, Verdict

PROPERTY = "practice.observations.present"
APPLICABILITY = "Historical ROSClaw Practice observations in the requested time window."
MAX_RECORDING_BYTES = 64 * 1024 * 1024
_MAX_CHUNK_BYTES = 16 * 1024 * 1024
_MAX_EVENTS = 250_000
_REPORT_ROW_LIMIT = 32
_REPORT_ROW_BYTES = 1024
_OBSERVATION_EVENTS = frozenset(
    {
        "observation",
        "dds.joint_state",
        "dds.imu",
        "dds.foot_contact",
        "dds.odometry",
        "camera.rgbd_frame",
    }
)
_CONTEXT_FIELDS = {
    "source",
    "body_id",
    "stream_id",
    "clock_id",
    "clock_epoch",
    "frame_id",
    "tf_revision",
    "calibration_revision",
    "map_revision",
}


class ReplayObservationMatch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    stream_id: CaptureId
    clock_id: CaptureId
    clock_epoch: CaptureInteger
    frame_id: CaptureId
    body_id: CaptureId | None = None
    tf_revision: CaptureId | None = None
    calibration_revision: CaptureId | None = None
    map_revision: CaptureId | None = None


class ReplayWindow(BaseModel):
    """MCAP log-time window with optional exact observation context."""

    model_config = ConfigDict(extra="forbid", strict=True)

    robot_id: str = Field(min_length=1, max_length=160)
    practice_id: str = Field(min_length=1, max_length=160)
    start_ns: int = Field(ge=0, lt=2**64)
    end_ns: int = Field(ge=0, lt=2**64)
    max_source_gap_ns: int | None = Field(default=None, gt=0, lt=2**64)
    match: ReplayObservationMatch | None = None

    @model_validator(mode="after")
    def ordered(self) -> ReplayWindow:
        if self.end_ns < self.start_ns:
            raise ValueError("Replay time window is inverted")
        return self


class _RecordedObservation(PracticeCaptureMetadata):
    event_id: str
    source: str | None = None
    body_id: str | None = None

    @property
    def capture_clock_known(self) -> bool:
        return self.clock_id is not None and self.clock_epoch is not None

    @property
    def capture_time_known(self) -> bool:
        return self.capture_clock_known and self.source_timestamp_ns is not None


@dataclass
class _AlignmentReport:
    """Report recorded context and discontinuities in file order."""

    max_source_gap_ns: int | None
    contexts: dict[tuple, dict] = field(default_factory=dict)
    contexts_truncated: bool = False
    diagnostics: list[dict] = field(default_factory=list)
    diagnostic_counts: Counter[str] = field(default_factory=Counter)
    previous: dict[tuple[str | None, str | None, str], _RecordedObservation] = field(
        default_factory=dict
    )
    observation_count: int = 0
    unknown_capture_time_count: int = 0
    unknown_frame_count: int = 0
    unknown_source_sequence_count: int = 0
    unknown_sync_error_count: int = 0
    max_recorded_sync_error_ns: int | None = None

    def observe(self, current: _RecordedObservation) -> None:
        self.observation_count += 1
        self.unknown_capture_time_count += not current.capture_time_known
        self.unknown_frame_count += not current.frame_id
        self.unknown_source_sequence_count += current.source_sequence is None
        if current.sync_error_ns is None:
            self.unknown_sync_error_count += 1
        else:
            self.max_recorded_sync_error_ns = max(
                self.max_recorded_sync_error_ns or 0, current.sync_error_ns
            )

        self._record_context(current)
        if current.stream_id is not None:
            stream = (current.body_id, current.source, current.stream_id)
            previous = self.previous.get(stream)
            self.previous[stream] = current
            if previous is not None:
                self._compare(previous, current)

    def _record_context(self, current: _RecordedObservation) -> None:
        context = current.model_dump(include=_CONTEXT_FIELDS)
        key = tuple(context.values())
        row = self.contexts.get(key)
        if row is None:
            if (
                len(self.contexts) >= _REPORT_ROW_LIMIT
                or len(json.dumps(context)) > _REPORT_ROW_BYTES
            ):
                self.contexts_truncated = True
                return
            row = {
                **context,
                "event_count": 0,
                "first_source_timestamp_ns": None,
                "last_source_timestamp_ns": None,
            }
            self.contexts[key] = row
        row["event_count"] += 1
        if current.capture_time_known:
            if row["first_source_timestamp_ns"] is None:
                row["first_source_timestamp_ns"] = current.source_timestamp_ns
            row["last_source_timestamp_ns"] = current.source_timestamp_ns

    def _compare(self, previous: _RecordedObservation, current: _RecordedObservation) -> None:
        if not previous.capture_clock_known or not current.capture_clock_known:
            return
        if previous.clock_id != current.clock_id:
            self._note("clock_id_changed", previous, current, previous_clock_id=previous.clock_id)
            return
        if previous.clock_epoch != current.clock_epoch:
            self._note(
                "clock_epoch_changed", previous, current, previous_clock_epoch=previous.clock_epoch
            )
            return
        before_ns = previous.source_timestamp_ns
        after_ns = current.source_timestamp_ns
        if before_ns is not None and after_ns is not None:
            duration = after_ns - before_ns
            if duration < 0:
                self._note("source_clock_regression", previous, current, duration_ns=duration)
                return
            if self.max_source_gap_ns is not None and duration > self.max_source_gap_ns:
                self._note("source_time_gap", previous, current, duration_ns=duration)

        before_seq = previous.source_sequence
        after_seq = current.source_sequence
        if before_seq is not None and after_seq is not None and after_seq > before_seq + 1:
            self._note(
                "source_sequence_gap",
                previous,
                current,
                missing_sequence_count=after_seq - before_seq - 1,
            )

    def _note(
        self, kind: str, previous: _RecordedObservation, current: _RecordedObservation, **details
    ) -> None:
        self.diagnostic_counts[kind] += 1
        if len(self.diagnostics) >= _REPORT_ROW_LIMIT:
            return
        row = {
            "kind": kind,
            "stream_id": current.stream_id,
            "clock_id": current.clock_id,
            "clock_epoch": current.clock_epoch,
            "before_event_id": previous.event_id,
            "after_event_id": current.event_id,
            **details,
        }
        if len(json.dumps(row)) <= _REPORT_ROW_BYTES:
            self.diagnostics.append(row)

    def report(self) -> dict:
        return {
            "status": "UNKNOWN",
            "observation_count": self.observation_count,
            "capture_contexts": list(self.contexts.values()),
            "capture_contexts_truncated": self.contexts_truncated,
            "max_source_gap_ns": self.max_source_gap_ns,
            "unknown_capture_time_count": self.unknown_capture_time_count,
            "unknown_frame_count": self.unknown_frame_count,
            "unknown_source_sequence_count": self.unknown_source_sequence_count,
            "unknown_sync_error_count": self.unknown_sync_error_count,
            "max_recorded_sync_error_ns": self.max_recorded_sync_error_ns,
            "diagnostics": self.diagnostics,
            "diagnostic_counts": dict(self.diagnostic_counts),
            "diagnostics_truncated": sum(self.diagnostic_counts.values()) > len(self.diagnostics),
        }


class _UnsupportedChunkError(ValueError):
    pass


@dataclass
class RecordingBudget:
    """Bound input and decoded data across all recordings in a single query."""

    remaining: int = field(default_factory=lambda: MAX_RECORDING_BYTES)
    deadline: float | None = None

    def expired(self) -> bool:
        return self.deadline is not None and monotonic() >= self.deadline


def _chunk_items(record: Any) -> list[Any]:
    from mcap.stream_reader import breakup_chunk

    if record.uncompressed_size > _MAX_CHUNK_BYTES:
        raise _UnsupportedChunkError
    if record.compression == "zstd":
        from zstandard import ZstdDecompressor

        with ZstdDecompressor().stream_reader(io.BytesIO(record.data)) as decompressor:
            buffer = decompressor.read(record.uncompressed_size + 1)
        if len(buffer) != record.uncompressed_size:
            raise ValueError("MCAP chunk size or CRC mismatch")
        record.compression = ""
        record.data = buffer
    if record.compression:
        raise _UnsupportedChunkError
    if len(record.data) != record.uncompressed_size or (
        record.uncompressed_crc and zlib.crc32(record.data) != record.uncompressed_crc
    ):
        raise ValueError("MCAP chunk size or CRC mismatch")
    return breakup_chunk(record)


def check_recording(
    content: bytes | list[bytes],
    details: dict,
    _assumption_digest: str,
    *,
    scoped_body_id: str | None = None,
    scoped_domain: str | None = None,
    on_match: Callable[[dict], None] | None = None,
    budget: RecordingBudget | None = None,
) -> CheckResult:
    try:
        from mcap.exceptions import McapError
        from zstandard import ZstdError
    except ModuleNotFoundError:
        return CheckResult("UNSUPPORTED", "PLUGIN_MISSING")
    try:
        window = ReplayWindow.model_validate(details)
        verdict, reason, observations = _scan_recording(
            content,
            window,
            scoped_body_id=scoped_body_id,
            scoped_domain=scoped_domain,
            on_match=on_match,
            budget=budget or RecordingBudget(),
        )
    except _UnsupportedChunkError:
        return CheckResult("UNSUPPORTED", "RECORDING_CHUNK_UNSUPPORTED")
    except (
        McapError,
        ValueError,
        EOFError,
        OverflowError,
        RecursionError,
        struct.error,
        ZstdError,
    ):
        return CheckResult("FAIL", "RECORDING_INVALID")
    return CheckResult(verdict, reason, observations, recording_toolchain_digest(), APPLICABILITY)


def recording_toolchain_digest() -> str:
    """Identify the exact local replay checker and its installed parser versions."""
    return hashlib.sha256(
        canonical_json(
            {
                "rosclaw": __version__,
                "mcap": version("mcap"),
                "zstandard": version("zstandard"),
                "checker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            }
        ).encode()
    ).hexdigest()


def _scan_recording(
    content: bytes | list[bytes],
    window: ReplayWindow,
    *,
    budget: RecordingBudget,
    scoped_body_id: str | None = None,
    scoped_domain: str | None = None,
    on_match: Callable[[dict], None] | None = None,
) -> tuple[Verdict, str, dict]:
    from mcap.records import Channel, Chunk, Message
    from mcap.stream_reader import StreamReader

    # The index already bounds selected chunks before pread. Legacy unindexed
    # files need the same aggregate bound before decompressing each chunk.
    stored = len(content) if isinstance(content, bytes) else sum(map(len, content))
    budget.remaining -= stored
    if budget.remaining < 0:
        return "UNSUPPORTED", "RECORDING_SIZE_LIMIT", {}
    if isinstance(content, bytes):
        records = StreamReader(
            io.BytesIO(content),
            emit_chunks=True,
            validate_crcs=True,
            record_size_limit=_MAX_CHUNK_BYTES,
        ).records
    else:
        # Only the physical reader supplies sealed, hash-checked chunk records.
        from mcap.data_stream import ReadDataStream

        records = (Chunk.read(ReadDataStream(io.BytesIO(raw[9:]))) for raw in content)
    channels: dict[int, Channel] = {}
    events = 0
    decoded = 0
    first = last = None
    previous_time = None
    event_ids: set[str] = set()
    alignment = _AlignmentReport(window.max_source_gap_ns)
    observations_present = False
    match = window.match.model_dump(exclude_none=True) if window.match else {}
    if scoped_body_id is not None and window.match is not None:
        # Physical memory windows select one exact context. An unmapped
        # stream must not silently include observations from any known map.
        match["map_revision"] = window.match.map_revision
    for record in records:
        if budget.expired():
            return "UNSUPPORTED", "TIMEOUT", {}
        if isinstance(record, (Chunk, Message)):
            size = record.uncompressed_size if isinstance(record, Chunk) else len(record.data)
            covered = min(stored, size)
            stored -= covered
            budget.remaining -= size - covered
            if budget.remaining < 0:
                return "UNSUPPORTED", "RECORDING_SIZE_LIMIT", {}
        items = _chunk_items(record) if isinstance(record, Chunk) else (record,)
        for item in items:
            if isinstance(item, Channel):
                if item.id in channels and item != channels[item.id]:
                    return "FAIL", "RECORDING_CHANNEL_CONFLICT", {}
                channels[item.id] = item
            if not isinstance(item, Message):
                continue
            decoded += 1
            if decoded % 256 == 0 and budget.expired():
                return "UNSUPPORTED", "TIMEOUT", {}
            if decoded > _MAX_EVENTS:
                return "UNSUPPORTED", "RECORDING_EVENT_BUDGET_EXCEEDED", {}
            channel = channels.get(item.channel_id)
            if channel is None:
                return "FAIL", "RECORDING_CHANNEL_MISSING", {}
            if (
                not _is_practice_channel(channel)
                or not window.start_ns <= item.log_time <= window.end_ns
            ):
                continue
            event = json.loads(item.data)
            if (
                not isinstance(event, dict)
                or type(event.get("timestamp_ns")) is not int
                or event["timestamp_ns"] != item.log_time
            ):
                return "FAIL", "RECORDED_TIMESTAMP_MISMATCH", {}
            if (
                event.get("robot_id") != window.robot_id
                or event.get("practice_id") != window.practice_id
            ):
                return "FAIL", "RECORDED_IDENTITY_MISMATCH", {}
            if scoped_domain is not None:
                quality = event.get("quality", {})
                if (
                    not isinstance(quality, dict)
                    or quality.get("evidence_domain", "UNKNOWN") != scoped_domain
                ):
                    return "FAIL", "RECORDED_DOMAIN_MISMATCH", {}
            if previous_time is not None and item.log_time < previous_time:
                return "FAIL", "RECORDED_CLOCK_REGRESSION", {}
            previous_time = item.log_time
            event_type = event.get("event_type")
            if isinstance(event_type, str) and event_type in _OBSERVATION_EVENTS:
                event_id = event.get("event_id")
                if not isinstance(event_id, str) or not event_id or event_id in event_ids:
                    return "FAIL", "RECORDED_EVENT_ID_INVALID", {}
                event_ids.add(event_id)
                observation = _RecordedObservation.model_validate(event, strict=True)
                if scoped_body_id is not None and observation.body_id != scoped_body_id:
                    continue
                observations_present = True
                matches = not match or (
                    observation.capture_time_known
                    and all(
                        getattr(observation, key) == expected for key, expected in match.items()
                    )
                )
                if matches or scoped_body_id is None:
                    alignment.observe(observation)
                if not matches:
                    continue
                if on_match is not None:
                    on_match(event)
                first = item.log_time if first is None else first
                last = item.log_time
                events += 1
    if not any(_is_practice_channel(channel) for channel in channels.values()):
        return "UNSUPPORTED", "PRACTICE_EVENT_CHANNEL_MISSING", {}
    details = {
        "event_count": events,
        "first_timestamp_ns": first,
        "last_timestamp_ns": last,
        "alignment": alignment.report(),
    }
    if events:
        return "PASS", "RECORDED_OBSERVATIONS_FOUND", details
    if match and observations_present:
        return "FAIL", "RECORDED_OBSERVATION_MATCH_MISSING", details
    return "FAIL", "RECORDED_OBSERVATIONS_MISSING", details


def _is_practice_channel(channel) -> bool:
    return channel.topic == "/rosclaw/events" and channel.message_encoding == "json"
