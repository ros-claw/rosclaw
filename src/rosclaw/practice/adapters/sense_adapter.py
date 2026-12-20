"""Turn cached BodyState snapshots into practice events without owning a transport."""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable
from decimal import Decimal
from time import time_ns
from typing import TYPE_CHECKING, Any

from rosclaw.contracts.observation import observation_kind
from rosclaw.practice.adapters.base import SourceAdapter, SourceHealth
from rosclaw.practice.schemas import (
    AngularVelocityPayload,
    FootContactPayload,
    JointStatePayload,
    PracticeEventEnvelope,
)

if TYPE_CHECKING:
    from rosclaw.sense.schemas import BodyState


def _payloads(state: BodyState) -> Iterable[tuple[str, dict[str, Any]]]:
    joints = state.joints
    if joints:
        values = JointStatePayload(
            joint_names=list(joints),
            position=[j.position_rad for j in joints.values()],
            velocity=[j.velocity_rad_s for j in joints.values()],
            effort=[j.torque_nm for j in joints.values()],
            temperature=[j.temperature_c for j in joints.values()],
        )
        if any(
            x is not None
            for xs in (values.position, values.velocity, values.effort, values.temperature)
            if xs
            for x in xs
        ):
            yield "dds.joint_state", values.model_dump(exclude_none=True)
    if state.imu and state.imu.angular_velocity is not None:
        gyro = AngularVelocityPayload(angular_velocity_xyz=state.imu.angular_velocity)
        yield "dds.imu", gyro.model_dump()
    left, right = state.contact.get("left_foot"), state.contact.get("right_foot")
    if (left and left.contact is not None) or (right and right.contact is not None):
        contact = FootContactPayload(
            left_contact=left.contact if left else None,
            right_contact=right.contact if right else None,
            left_confidence=left.confidence if left and left.contact is not None else None,
            right_confidence=right.confidence if right and right.contact is not None else None,
        )
        yield "dds.foot_contact", contact.model_dump(exclude_none=True)


class SenseAdapter(SourceAdapter):
    """Use the owner's freshness check. Synthetic recordings require explicit mock mode."""

    source_name = "dds"

    def __init__(
        self,
        robot_id: str,
        sense_runtime: Any | None = None,
        scenario: str = "normal",
        *,
        mock: bool = False,
    ):
        self._robot_id = robot_id
        self.mock = mock
        self._lock = threading.Lock()
        self._practice_id: str | None = None
        self._message = "stopped"
        self._last_ns = 0
        self._source: str | None = None
        if type(mock) is not bool:
            raise ValueError("mock must be an explicit boolean")
        if mock:
            if sense_runtime is not None:
                raise ValueError("Cannot use a SenseRuntime in mock mode")
            from rosclaw.sense.collectors.mock_collector import MockCollector

            self._snapshot = MockCollector(robot_id=robot_id, scenario=scenario).collect
        else:
            if (
                sense_runtime is None
                or not callable(getattr(sense_runtime, "get_latest_state", None))
                or not callable(getattr(sense_runtime, "observation_freshness", None))
                or getattr(sense_runtime, "robot_id", None) != robot_id
                or getattr(getattr(sense_runtime, "config", None), "collector", None) != "dds"
            ):
                raise ValueError("DDS recording requires a configured SenseRuntime for this robot")
            self._snapshot = sense_runtime.get_latest_state
            self._freshness = sense_runtime.observation_freshness

    def start(self, session: Any) -> None:
        with self._lock:
            self._practice_id = session.practice_id
            self._last_ns = 0
            self._source = None
            self._message = "waiting for a fresh sample"

    def stop(self) -> None:
        with self._lock:
            self._practice_id = None
            self._message = "stopped"

    def health(self) -> SourceHealth:
        with self._lock:
            return SourceHealth(self.source_name, not self._message, self._message)

    def poll(self) -> Iterable[PracticeEventEnvelope]:
        with self._lock:
            if self._practice_id is None:
                return []
            try:
                return self._read(self._practice_id)
            except Exception:
                # Drop the whole sample, including any already validated channels.
                self._message = "invalid or unavailable observation"
                return []

    def _read(self, practice_id: str) -> list[PracticeEventEnvelope]:
        state = self._snapshot()
        received = time_ns()
        self._message = "missing, stale or incompatible observation"
        if state is None or state.robot_id != self._robot_id:
            return []
        kind = observation_kind(state.source)
        if self.mock:
            if kind != "synthetic":
                return []
        elif (
            kind != "unverified"
            or not state.source.startswith("dds:")
            or not state.source[4:].strip()
            or self._freshness(state)[0] is not False
        ):
            return []
        if (
            self._source not in (None, state.source)
            or type(state.timestamp) not in (int, float)
            or not math.isfinite(state.timestamp)
        ):
            return []
        stamp = int(Decimal(str(state.timestamp)) * 1_000_000_000)
        if stamp <= 0 or stamp > received or stamp < self._last_ns:
            return []
        if stamp == self._last_ns:
            self._message = ""
            return []
        events = [
            PracticeEventEnvelope(
                practice_id=practice_id,
                robot_id=self._robot_id,
                source="dds",
                event_type=event_type,
                timestamp_ns=received,
                received_timestamp_ns=received,
                source_timestamp_ns=stamp,
                clock_id="sense_wall",
                stream_id=event_type,
                quality={
                    "source": state.source,
                    "observation_kind": kind,
                    "usable_for_real_execution": False,
                },
                payload=payload,
            )
            for event_type, payload in _payloads(state)
        ]
        if events:
            self._source = state.source
            self._last_ns = stamp
            self._message = ""
        return events

    def on_event(self, callback: Any) -> None:
        pass
