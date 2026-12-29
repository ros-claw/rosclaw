"""File replay collector for BodyState sequences stored as JSONL."""

from __future__ import annotations

import os
import time
from functools import cache
from itertools import chain
from pathlib import Path
from threading import Lock
from typing import Any, BinaryIO, get_type_hints

from pydantic import ConfigDict, TypeAdapter

from rosclaw.contracts.observation import observation_provenance
from rosclaw.sense.collectors.base import BodyStateCollector
from rosclaw.sense.schemas import (
    BalanceState,
    BodyState,
    CommunicationState,
    ComputeState,
    EnergyState,
    FootContactState,
    IMUState,
    JointState,
    PerceptionHealth,
)
from rosclaw.utils.files import parse_json_object, regular_file

MAX_REPLAY_ROW_BYTES = 1024 * 1024


@cache
def _sensor_fields() -> dict[type, dict[str, TypeAdapter[Any]]]:
    """Use the declared sensor types without rounding integer recording clocks."""
    config = ConfigDict(strict=True, allow_inf_nan=False)
    return {
        sensor: {
            key: TypeAdapter(kind, config=config) for key, kind in get_type_hints(sensor).items()
        }
        for sensor in (
            EnergyState,
            JointState,
            IMUState,
            FootContactState,
            CommunicationState,
            PerceptionHealth,
            BalanceState,
            ComputeState,
        )
    }


def _check_sensors(state: BodyState) -> None:
    fields = _sensor_fields()
    sensors = (
        state.energy,
        state.imu,
        state.communication,
        state.perception,
        state.balance,
        state.compute,
    )
    for sensor in chain(sensors, state.joints.values(), state.contact.values()):
        for key, adapter in fields[type(sensor)].items():
            adapter.validate_python(getattr(sensor, key))


def _next_row(stream: BinaryIO) -> bytes | None:
    """Skip blank lines. Drain an oversized row as a single unavailable step."""
    while line := stream.readline(MAX_REPLAY_ROW_BYTES + 2):
        overlong = len(line.removesuffix(b"\n")) > MAX_REPLAY_ROW_BYTES
        nonblank = bool(line.strip())
        if overlong:
            while not line.endswith(b"\n"):
                line = stream.readline(64 * 1024)
                if not line:
                    break
                nonblank = nonblank or bool(line.strip())
        if nonblank:
            return b"" if overlong else line
    return None


class FileReplayCollector(BodyStateCollector):
    """Read one nonblank step at a time from an immutable recording.

    Repeated collect() calls read the same sample until step() advances the
    cursor. Reopen the collector to start a changed recording.
    """

    name = "file_replay"

    def __init__(self, replay_path: str | None = None, robot_id: str | None = None):
        self.replay_path = replay_path
        self.robot_id = robot_id if robot_id is not None else "unknown"
        self._expected_robot = robot_id
        self._offset = 0
        self._sample: bytes | None = None
        self._identity: tuple[int, ...] | None = None
        self._lock = Lock()

    def _read(self, *, advance: bool = False) -> bytes | None:
        if self.replay_path is None:
            return None
        with self._lock:
            try:
                with regular_file(Path(self.replay_path).absolute(), None) as (stream, size):
                    stat = os.fstat(stream.fileno())
                    identity = (stat.st_dev, stat.st_ino, size, stat.st_mtime_ns, stat.st_ctime_ns)
                    if self._identity is not None and self._identity != identity:
                        return None
                    stream.seek(self._offset)
                    row = _next_row(stream)
                    if row is None and self._offset:
                        stream.seek(0)
                        row = _next_row(stream)
                    end = stream.tell()
            except (OSError, ValueError):
                return None
            # Coarse file timestamps may miss a same-size rewrite between reads.
            if self._sample is not None and row != self._sample:
                return None
            self._identity = identity
            self._sample = None if advance else row
            if advance:
                self._offset = end if end < size else 0
            return row

    def _unavailable(self) -> BodyState:
        return BodyState(robot_id=self.robot_id, timestamp=time.time(), source="file_replay:empty")

    def collect(self) -> BodyState:
        """Preserve explicit recording identity and time, including time zero."""
        row = self._read()
        if not row:
            return self._unavailable()
        try:
            frame = parse_json_object(row)
            original_source = frame.get("source")
            raw = frame.get("raw", {})
            if not isinstance(original_source, str) or not isinstance(raw, dict) or "replay" in raw:
                return self._unavailable()
            frame["source"] = f"file_replay:{original_source}"
            robot = (
                self._expected_robot if self._expected_robot is not None else frame.get("robot_id")
            )
            if not observation_provenance(frame, robot, replay=True):
                return self._unavailable()
            state = BodyState.from_dict(frame)
            _check_sensors(state)
        except (ValueError, TypeError, AttributeError, RecursionError, OverflowError):
            return self._unavailable()
        state.raw = {
            **raw,
            "replay": {"original_source": original_source, "replayed_at": time.time()},
        }
        return state

    def step(self) -> None:
        """Advance to the next nonempty frame, wrapping at the end."""
        self._read(advance=True)
