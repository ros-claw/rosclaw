"""Bounded retrieval of spatial and sensor events from verified MCAP bytes."""

from __future__ import annotations

import hashlib
import math
import struct
import sys
from bisect import insort
from typing import Any

from pydantic import ValidationError

from rosclaw.contracts.physical_memory import RecordingSearch as RecordingSearch
from rosclaw.contracts.physical_memory import RecordingWindow
from rosclaw.practice.schemas import decode_rgbd_planes


class RecordingStreamsPage:
    """Build reusable selectors from verified observations, never from user paths."""

    def __init__(self, earlier_end_ns: int | None) -> None:
        self.earlier_end_ns = earlier_end_ns
        self.streams: dict[tuple, dict[str, Any]] = {}
        self.incomplete = 0
        self.truncated = False

    def add(self, event: dict[str, Any]) -> None:
        stamp = event["timestamp_ns"]
        if event.get("source_timestamp_ns") is None or len(event["event_id"]) > 160:
            self.incomplete += 1
            return
        context = {
            name: event.get(name)
            for name in RecordingWindow.model_fields
            if name not in ("start_ns", "end_ns")
        }
        key = (event["event_type"], *context.values())
        if key not in self.streams:
            try:
                window = RecordingWindow.model_validate(dict(context, start_ns=stamp, end_ns=stamp))
            except ValidationError:
                self.incomplete += 1
                return
            if len(self.streams) >= 32:
                self.truncated = True
                return
            self.streams[key] = {
                "event_type": event["event_type"],
                "event_count": 0,
                "recording_window": {
                    **window.model_dump(exclude_none=True),
                    "start_ns": str(stamp),
                },
            }
        row = self.streams[key]
        row["event_count"] += 1
        row["recording_window"]["end_ns"] = str(stamp)
        row["last_event_id"] = event["event_id"]

    def summary(self) -> dict[str, Any]:
        return {
            "streams": sorted(
                self.streams.values(), key=lambda row: -int(row["recording_window"]["end_ns"])
            ),
            "incomplete_observations": self.incomplete,
            "streams_truncated": self.truncated,
            "earlier_end_ns": str(self.earlier_end_ns) if self.earlier_end_ns is not None else None,
            "time_basis": "MCAP_LOG_TIME",
        }


class RecordingMatches:
    def __init__(self, query: RecordingSearch, digest: str, limit: int) -> None:
        self.query = query
        self.digest = digest
        self.limit = limit
        self.count = 0
        self.missing = "RECORDING_MODALITY_MATCH_MISSING"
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
                inline = (
                    payload.get("rgb8") is not None and payload.get("depth_16uc1_le") is not None
                )
                detail["pixel_data"] = "INLINE" if inline else "UNAVAILABLE"
                if self.query.pixels_uv:
                    if not inline:
                        self.missing = "RGBD_PLANES_MISSING"
                        return
                    try:
                        detail.update(_sample_pixels(payload, self.query.pixels_uv))
                    except ValueError:
                        self.missing = "RGBD_PLANES_INVALID"
                        return
                    except IndexError:
                        self.missing = "RGBD_PIXEL_OUT_OF_BOUNDS"
                        return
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
    if all(type(item) in (int, float) and abs(item) <= sys.float_info.max for item in value):
        return value
    return None


def _sample_pixels(payload: dict[str, Any], locations: list[list[int]]) -> dict[str, Any]:
    """Read only sealed MCAP bytes. File paths and URLs are never followed."""
    width, height = payload["width"], payload["height"]
    if any(u >= width or v >= height for u, v in locations):
        raise IndexError("pixel outside frame")
    rgb, depth = decode_rgbd_planes(payload)
    unit = payload.get("depth_unit_m")
    intrinsics = _vector(payload.get("intrinsics"), 4)
    camera = None
    if (
        payload.get("rectified") is True
        and intrinsics
        and min(intrinsics[:2]) > 0
        and type(unit) in (int, float)
        and 0 < unit <= sys.float_info.max / 65535
    ):
        from rosclaw.perception.handcam.calibration import CameraIntrinsics

        camera = CameraIntrinsics(width, height, *intrinsics)
    pixels = []
    for u, v in locations:
        index = v * width + u
        raw = struct.unpack_from("<H", depth, index * 2)[0]
        point = None
        if raw and camera:
            xyz = camera.deproject(u, v, raw * unit)
            if all(map(math.isfinite, xyz)):
                point = list(xyz)
        pixels.append(
            {
                "uv": [u, v],
                "rgb8": list(rgb[index * 3 : index * 3 + 3]),
                "depth_raw": raw,
                "camera_xyz_m": point,
            }
        )
    return {
        "pixels": pixels,
        "rgb8_sha256": hashlib.sha256(rgb).hexdigest(),
        "depth_16uc1_le_sha256": hashlib.sha256(depth).hexdigest(),
    }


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
