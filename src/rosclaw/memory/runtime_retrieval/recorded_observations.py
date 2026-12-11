"""Bounded retrieval of spatial and sensor events from verified MCAP bytes."""

from __future__ import annotations

import math
from bisect import insort
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints, model_validator

Point = Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]


class RecordingSearch(BaseModel):
    """Select one observation expert within an exact recording context."""

    model_config = ConfigDict(strict=True, extra="forbid")

    modality: Literal["spatial", "visual", "motion-contact"]
    near_xyz_m: Point | None = None
    radius_m: Annotated[FiniteFloat, Field(gt=0)] | None = None
    event_id: (
        Annotated[str, StringConstraints(min_length=1, max_length=160, pattern=r"^\S+$")] | None
    ) = None

    @model_validator(mode="after")
    def check_spatial_selector(self) -> RecordingSearch:
        spatial = self.modality == "spatial"
        if any((value is not None) != spatial for value in (self.near_xyz_m, self.radius_m)):
            raise ValueError("spatial search requires a center and radius together")
        return self


class RecordingMatches:
    def __init__(self, query: RecordingSearch, digest: str, limit: int) -> None:
        self.query = query
        self.digest = digest
        self.limit = limit
        self.count = 0
        self.matches: list[tuple[tuple[float, int, str], dict[str, Any]]] = []

    def add(self, event: dict[str, Any]) -> None:
        kind = event["event_type"]
        payload = event.get("payload")
        identity = event["event_id"]
        if not isinstance(payload, dict) or len(identity) > 160:
            return
        if self.query.event_id is not None and self.query.event_id != identity:
            return
        detail: dict[str, Any]
        distance = 0.0
        match self.query.modality:
            case "spatial":
                center, radius = self.query.near_xyz_m, self.query.radius_m
                assert center is not None and radius is not None
                if kind != "dds.odometry" or payload.get("frame_id") != event["frame_id"]:
                    return
                position = _vector(payload.get("position_xyz"), 3)
                if position is None:
                    return
                distance = math.dist(center, position)
                if distance > radius:
                    return
                detail = {"position_xyz_m": position, "distance_m": distance}
            case "visual":
                if kind != "camera.rgbd_frame":
                    return
                dimensions = {name: payload.get(name) for name in ("width", "height")}
                if any(type(v) is not int or not 1 <= v <= 65535 for v in dimensions.values()):
                    return
                detail = dimensions
            case "motion-contact":
                detail = _motion_sample(kind, payload)
                if not detail:
                    return
        time = event["timestamp_ns"]
        key = (distance, -time, identity)
        result = {
            "event_id": identity,
            "event_type": kind,
            "log_time_ns": time,
            "source_timestamp_ns": event.get("source_timestamp_ns"),
            "recording_sha256": self.digest,
            **detail,
        }
        self.count += 1
        if len(self.matches) < self.limit or key < self.matches[-1][0]:
            insort(self.matches, (key, result), key=lambda item: item[0])
            if len(self.matches) > self.limit:
                self.matches.pop()

    def summary(self) -> dict[str, Any]:
        return {
            "matches": [result for _, result in self.matches],
            "match_count": self.count,
            "matches_truncated": self.count > self.limit,
        }


def _vector(value: Any, dimension: int) -> list[float] | None:
    if not isinstance(value, list) or len(value) != dimension:
        return None
    if all(type(item) in (int, float) and abs(item) < math.inf for item in value):
        return value
    return None


def _motion_sample(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    if kind == "dds.foot_contact":
        left, right = payload.get("left_contact"), payload.get("right_contact")
        if isinstance(left, bool) and isinstance(right, bool):
            return {"left_contact": left, "right_contact": right}
    if kind == "dds.imu":
        return {
            key: vector
            for key in ("angular_velocity_xyz", "linear_acceleration_xyz")
            if (vector := _vector(payload.get(key), 3)) is not None
        }
    return {}
