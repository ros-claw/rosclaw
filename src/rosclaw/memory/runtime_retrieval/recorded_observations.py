"""Bounded retrieval of spatial and sensor events from verified MCAP bytes."""

from __future__ import annotations

import hashlib
import math
import struct
import sys
from bisect import insort
from typing import Any

from pydantic import ValidationError

from rosclaw.contracts.perception import RecordedProposal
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
        self.unverified = 0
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
                if self.query.object_label is not None or self.query.pixels_uv:
                    try:
                        rgb, depth = decode_rgbd_planes(payload)
                        digest = hashlib.sha256(rgb).hexdigest()
                        if self.query.object_label is not None:
                            inference = _recorded_inference(event, payload, self.query, digest)
                            if not inference:
                                return
                            detail["inference"] = inference
                        if self.query.pixels_uv:
                            detail.update(_sample_pixels(payload, self.query.pixels_uv, rgb, depth))
                            detail["rgb8_sha256"] = digest
                    except ValueError:
                        if self.query.object_label is not None:
                            self.unverified += 1
                            self.missing = "VISUAL_PROPOSAL_UNVERIFIED"
                        else:
                            self.missing = "RGBD_PLANES_INVALID" if inline else "RGBD_PLANES_MISSING"
                        return
                    except IndexError:
                        self.missing = "RGBD_PIXEL_OUT_OF_BOUNDS"
                        return
            case "motion-contact":
                detail = _motion_sample(kind, payload)
                if not detail:
                    return
        time = event["timestamp_ns"]
        result = {
            "event_id": identity,
            "event_type": kind,
            "log_time_ns": time,
            "source_timestamp_ns": event.get("source_timestamp_ns"),
            "recording_sha256": self.digest,
            **detail,
        }
        key = self.rank(result)
        self.count += 1
        if len(self.matches) < self.limit or key < self.matches[-1][0]:
            insort(self.matches, (key, result), key=lambda item: item[0])
            if len(self.matches) > self.limit:
                self.matches.pop()

    @staticmethod
    def rank(result: dict[str, Any]) -> tuple[float, int, str]:
        cost = result.get("distance_m", 0.0)
        if "inference" in result:
            cost = -max(r["confidence"] for r in result["inference"]["regions"])
        return cost, -result["log_time_ns"], result["event_id"]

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


def _recorded_inference(
    event: dict[str, Any],
    payload: dict[str, Any],
    query: RecordingSearch,
    digest: str,
) -> dict[str, Any] | None:
    proposal = RecordedProposal.model_validate(payload.get("proposal"))
    source = proposal.provenance
    scope, image = proposal.scope, source.image
    if (
        event["clock_id"] != "utc"
        or event["source_timestamp_ns"] != proposal.capture_timestamp_ns
        or event["frame_id"] != scope.frame_id
        or event["calibration_revision"] != scope.calibration_revision
        or payload.get("body_revision") != scope.body_revision
        or payload.get("world_revision") != scope.world_revision
        or payload["width"] != image.width
        or payload["height"] != image.height
        or digest != image.rgb8_sha256
    ):
        raise ValueError("proposal context mismatch")
    if query.model_sha256 is not None and query.model_sha256 != source.model.artifact_sha256:
        return None
    regions = [
        region.model_dump()
        for region in proposal.regions
        if region.label == query.object_label and region.confidence >= (query.min_confidence or 0)
    ]
    if not regions:
        return None
    return {
        **source.model_dump(exclude={"robot_pack", "image"}),
        "rgb8_sha256": image.rgb8_sha256,
        "request_digest": proposal.request_digest,
        "units": proposal.units,
        "regions": regions,
        "scope": scope.model_dump(),
        "valid_until_ns": str(proposal.valid_until_ns),
    }


def _sample_pixels(
    payload: dict[str, Any], locations: list[list[int]], rgb: bytes, depth: bytes
) -> dict[str, Any]:
    """Read only sealed MCAP bytes. File paths and URLs are never followed."""
    width, height = payload["width"], payload["height"]
    if any(u >= width or v >= height for u, v in locations):
        raise IndexError("pixel outside frame")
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
