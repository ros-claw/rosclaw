"""Read-only validation of a bounded ROSClaw Practice recording."""

from __future__ import annotations

import hashlib
import io
import json
import struct
import zlib
from importlib.metadata import version
from pathlib import Path
from typing import BinaryIO

from pydantic import BaseModel, ConfigDict, Field, model_validator

from rosclaw import __version__
from rosclaw.contracts.common import canonical_json
from rosclaw.sandbox.validation import CheckResult, Verdict

PROPERTY = "practice.observations.present"
APPLICABILITY = "Historical ROSClaw Practice observations in the requested time window."
MAX_RECORDING_BYTES = 64 * 1024 * 1024
_MAX_CHUNK_BYTES = 16 * 1024 * 1024
_MAX_EVENTS = 250_000
_OBSERVATION_EVENTS = frozenset({"observation", "dds.joint_state", "dds.imu", "dds.foot_contact"})


class ReplayWindow(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    robot_id: str = Field(min_length=1, max_length=160)
    practice_id: str = Field(min_length=1, max_length=160)
    start_ns: int = Field(ge=0, lt=2**64)
    end_ns: int = Field(ge=0, lt=2**64)

    @model_validator(mode="after")
    def ordered(self) -> ReplayWindow:
        if self.end_ns < self.start_ns:
            raise ValueError("Replay time window is inverted")
        return self


def check_recording(content: bytes, details: dict, _assumption_digest: str) -> CheckResult:
    try:
        from mcap.exceptions import McapError
        from zstandard import ZstdError
    except ModuleNotFoundError:
        return CheckResult("UNSUPPORTED", "PLUGIN_MISSING")
    try:
        window = ReplayWindow.model_validate(details)
        verdict, reason, observations = _scan_recording(io.BytesIO(content), window)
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
    toolchain_digest = hashlib.sha256(
        canonical_json(
            {
                "rosclaw": __version__,
                "mcap": version("mcap"),
                "zstandard": version("zstandard"),
                "checker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            }
        ).encode()
    ).hexdigest()
    return CheckResult(verdict, reason, observations, toolchain_digest, APPLICABILITY)


def _scan_recording(stream: BinaryIO, window: ReplayWindow) -> tuple[Verdict, str, dict]:
    from mcap.records import Channel, Chunk, Message
    from mcap.stream_reader import StreamReader, breakup_chunk

    records = StreamReader(
        stream, emit_chunks=True, validate_crcs=True, record_size_limit=_MAX_CHUNK_BYTES
    ).records
    channels: dict[int, Channel] = {}
    events = 0
    decoded = 0
    first = last = None
    previous_time = None
    event_ids: set[str] = set()
    for record in records:
        if isinstance(record, Chunk):
            if record.uncompressed_size > _MAX_CHUNK_BYTES:
                return "UNSUPPORTED", "RECORDING_CHUNK_UNSUPPORTED", {}
            if record.compression == "zstd":
                from zstandard import ZstdDecompressor

                with ZstdDecompressor().stream_reader(io.BytesIO(record.data)) as decompressor:
                    buffer = decompressor.read(_MAX_CHUNK_BYTES + 1)
                if len(buffer) != record.uncompressed_size:
                    return "FAIL", "RECORDING_INVALID", {}
                record.compression = ""
                record.data = buffer
            if record.compression:
                return "UNSUPPORTED", "RECORDING_CHUNK_UNSUPPORTED", {}
            if len(record.data) != record.uncompressed_size or (
                record.uncompressed_crc and zlib.crc32(record.data) != record.uncompressed_crc
            ):
                return "FAIL", "RECORDING_INVALID", {}
            items = breakup_chunk(record)
        else:
            items = (record,)
        for item in items:
            if isinstance(item, Channel):
                if item.id in channels and item != channels[item.id]:
                    return "FAIL", "RECORDING_CHANNEL_CONFLICT", {}
                channels[item.id] = item
            if not isinstance(item, Message):
                continue
            decoded += 1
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
            if previous_time is not None and item.log_time < previous_time:
                return "FAIL", "RECORDED_CLOCK_REGRESSION", {}
            previous_time = item.log_time
            event_type = event.get("event_type")
            if isinstance(event_type, str) and event_type in _OBSERVATION_EVENTS:
                event_id = event.get("event_id")
                if not isinstance(event_id, str) or not event_id or event_id in event_ids:
                    return "FAIL", "RECORDED_EVENT_ID_INVALID", {}
                event_ids.add(event_id)
                first = item.log_time if first is None else first
                last = item.log_time
                events += 1
    if not any(_is_practice_channel(channel) for channel in channels.values()):
        return "UNSUPPORTED", "PRACTICE_EVENT_CHANNEL_MISSING", {}
    return (
        "PASS" if events else "FAIL",
        "RECORDED_OBSERVATIONS_FOUND" if events else "RECORDED_OBSERVATIONS_MISSING",
        {"event_count": events, "first_timestamp_ns": first, "last_timestamp_ns": last},
    )


def _is_practice_channel(channel) -> bool:
    return channel.topic == "/rosclaw/events" and channel.message_encoding == "json"
