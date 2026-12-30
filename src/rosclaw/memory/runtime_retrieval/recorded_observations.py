"""Bounded retrieval of spatial and sensor events from verified MCAP bytes."""

from __future__ import annotations

import hashlib
import math
import struct
import sys
from bisect import insort
from typing import Any

from rosclaw.contracts.perception import (
    ObservationScope,
    PixelIdentity,
    RecordedProposal,
    VisualEmbedding,
)
from rosclaw.contracts.physical_memory import RecordingSearch as RecordingSearch
from rosclaw.contracts.physical_memory import RecordingWindow, VisualReference
from rosclaw.practice.schemas import decode_rgb_plane, decode_rgbd_planes


class RecordingStreamsPage:
    """Build reusable selectors from verified observations, never from user paths."""

    def __init__(self, earlier_end_ns: int | None) -> None:
        self.earlier_end_ns = earlier_end_ns
        self.streams: dict[tuple, dict[str, Any]] = {}
        self.raw_frames: list[dict[str, str]] = []
        self.raw_truncated = False
        self.incomplete = 0
        self.truncated = False

    def add(self, event: dict[str, Any]) -> None:
        stamp = event["timestamp_ns"]
        event_id = event["event_id"]
        if len(event_id) > 160 or any(c.isspace() for c in event_id):
            self.incomplete += 1
            return
        context = {
            name: event.get(name)
            for name in RecordingWindow.model_fields
            if name not in ("start_ns", "end_ns")
        }
        key = (event["event_type"], *context.values())
        if key not in self.streams or event.get("source_timestamp_ns") is None:
            try:
                if event.get("source_timestamp_ns") is None:
                    raise ValueError
                window = RecordingWindow.model_validate(dict(context, start_ns=stamp, end_ns=stamp))
            except ValueError:
                payload = event.get("payload")
                if (
                    event["event_type"] == "camera.rgbd_frame"
                    and isinstance(payload, dict)
                    and isinstance(payload.get("rgb8"), str)
                    and isinstance(payload.get("depth_16uc1_le"), str)
                ):
                    self.raw_frames.append({"event_id": event_id, "log_time_ns": str(stamp)})
                    if len(self.raw_frames) > 32:
                        self.raw_truncated = True
                        self.raw_frames.pop(0)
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
            "raw_frames": list(reversed(self.raw_frames)),
            "raw_frames_truncated": self.raw_truncated,
            "streams": sorted(
                self.streams.values(), key=lambda row: -int(row["recording_window"]["end_ns"])
            ),
            "incomplete_observations": self.incomplete,
            "streams_truncated": self.truncated,
            "earlier_end_ns": str(self.earlier_end_ns) if self.earlier_end_ns is not None else None,
            "time_basis": "MCAP_LOG_TIME",
        }


class _DepthUnavailableError(ValueError):
    pass


def _cosine_distance(a: list[float], b: list[float]) -> float:
    """Distance between validated, finite, nonzero features of equal length."""
    if a == b:
        return 0.0

    def unit(vector: list[float]) -> list[float]:
        # Subnormal norms can round down to the largest component.
        scale = max(map(abs, vector))
        scaled = [x / scale for x in vector]
        norm = math.hypot(*scaled)
        return [x / norm for x in scaled]

    left, right = unit(a), unit(b)
    # Away from parallel vectors a direct dot product keeps the orthogonal
    # boundary exact for cancelling pairs and avoids error near opposite vectors.
    cosine = math.fsum(x * y for x, y in zip(left, right, strict=True))
    if cosine < 0.5:
        return min(2.0, 1.0 - cosine)
    # Half the squared chord length avoids cancellation when cos(theta) rounds to one.
    distance = 0.5 * math.fsum((x - y) ** 2 for x, y in zip(left, right, strict=True))
    if distance:
        return distance

    # Preserve a strict zero threshold even when a difference underflowed.
    pivot = max(range(len(a)), key=lambda i: abs(a[i]))
    an, ad = a[pivot].as_integer_ratio()
    bn, bd = b[pivot].as_integer_ratio()
    # Compare the two ratios by exact integer products, without rounding
    # back to a float or dividing by a potentially zero component.
    for x, y in zip(a, b, strict=True):
        xn, xd = x.as_integer_ratio()
        yn, yd = y.as_integer_ratio()
        if xn * bn * yd * ad != yn * an * xd * bd:
            return math.ulp(0.0)
    return 0.0


class VisualComparison:
    """The reference stays local to one scoped read. No vector crosses the tool boundary."""

    def __init__(self, selector: VisualReference) -> None:
        self.selector = selector
        self.recording_id = selector.recording_id
        self.reference_digest: str | None = None
        self.reference: VisualEmbedding | None = None
        self.asset = ""
        self.depth: tuple[float, list[float], str] | None = None

    def compare(
        self, event: dict[str, Any], rgb: bytes, depth: bytes | None, digest: str, asset: str
    ) -> dict[str, Any] | None:
        ref = self.selector
        is_reference = (
            event["event_id"] == ref.event_id and event["timestamp_ns"] == ref.log_time_ns
        )
        if self.reference is not None and is_reference and asset == self.asset:
            return None
        feature = VisualEmbedding.model_validate(event["payload"].get("visual_embedding"))
        _check_frame(event, feature, feature.scope, feature.source_timestamp_ns, digest)
        evidence: dict[str, Any] = {}
        if ref.depth_uv is not None and ref.max_depth_delta_m is not None:
            if depth is None:
                raise _DepthUnavailableError
            payload = event["payload"]
            try:
                samples = _sample_pixels(payload, [ref.depth_uv], rgb, depth)
            except IndexError as exc:
                raise _DepthUnavailableError from exc
            point = samples["pixels"][0]["camera_xyz_m"]
            if point is None:
                raise _DepthUnavailableError
            z = point[2]
            plane = samples["depth_16uc1_le_sha256"]
            if self.reference is None:
                self.depth = (z, payload["intrinsics"], plane)
            else:
                if self.depth is None or self.depth[1] != payload["intrinsics"]:
                    raise _DepthUnavailableError
                delta = abs(z - self.depth[0])
                if delta > ref.max_depth_delta_m:
                    return None
                evidence["depth"] = {
                    "uv": ref.depth_uv,
                    "reference_z_m": self.depth[0],
                    "candidate_z_m": z,
                    "abs_delta_m": delta,
                    "reference_plane_sha256": self.depth[2],
                    "candidate_plane_sha256": plane,
                }
        if self.reference is None:
            self.reference = feature
            self.asset = asset
            return {}
        seed = self.reference
        if (
            feature.scope != seed.scope
            or feature.model != seed.model
            or feature.preprocessing_sha256 != seed.preprocessing_sha256
            or (feature.width, feature.height) != (seed.width, seed.height)
            or len(feature.vector) != len(seed.vector)
        ):
            raise ValueError("incompatible image features")
        distance = _cosine_distance(seed.vector, feature.vector)
        if distance > ref.max_cosine_distance:
            return None
        return {
            **evidence,
            "cosine_distance": distance,
            "dimensions": len(feature.vector),
            "model": feature.model.model_dump(),
            "preprocessing_sha256": feature.preprocessing_sha256,
            "scope": feature.scope.model_dump(),
            "reference_recording_id": self.recording_id,
            "reference_recording_sha256": self.asset,
            "reference_fact_sha256": self.reference_digest,
            "reference_event_id": ref.event_id,
            "reference_log_time_ns": str(ref.log_time_ns),
            "reference_rgb8_sha256": seed.rgb8_sha256,
        }


class RecordingMatches:
    def __init__(
        self, query: RecordingSearch, digest: str, limit: int, comparison: VisualComparison | None
    ) -> None:
        self.query = query
        self.digest = digest
        self.comparison = comparison
        self.loading_reference = comparison is not None and comparison.reference is None
        self.limit = limit
        self.count = 0
        self.missing = "RECORDING_MODALITY_MATCH_MISSING"
        self.unverified = 0
        self.matches: list[tuple[tuple[float, int, str], dict[str, Any]]] = []

    def add(self, event: dict[str, Any]) -> None:
        kind = event["event_type"]
        payload = event.get("payload")
        identity = event["event_id"]
        if (
            self.loading_reference
            and self.comparison
            and identity != self.comparison.selector.event_id
        ):
            return
        if self.query.event_id is not None and self.query.event_id != identity:
            return
        if not isinstance(payload, dict) or len(identity) > 160:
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
                if kind not in ("camera.rgb_frame", "camera.rgbd_frame"):
                    return
                dimensions = {name: payload.get(name) for name in ("width", "height")}
                if any(type(v) is not int or not 1 <= v <= 65535 for v in dimensions.values()):
                    return
                detail = dimensions
                color_only = kind == "camera.rgb_frame"
                has_rgb = isinstance(payload.get("rgb8"), str)
                has_depth = payload.get("depth_16uc1_le") is not None
                inline = has_rgb and has_depth and not color_only
                detail["pixel_data"] = "INLINE" if inline else "UNAVAILABLE"
                conflicting_depth = color_only and any(
                    payload.get(key) is not None
                    for key in ("depth_ref", "depth_16uc1_le", "depth_unit_m", "depth_encoding")
                )
                if color_only and has_rgb and not conflicting_depth:
                    detail["pixel_data"] = "RGB_ONLY"
                if self.comparison or self.query.object_label is not None or self.query.pixels_uv:
                    try:
                        if color_only:
                            if conflicting_depth:
                                raise ValueError("unexpected depth in color event")
                            rgb, depth = decode_rgb_plane(payload), None
                        else:
                            rgb, depth = decode_rgbd_planes(payload)
                        digest = hashlib.sha256(rgb).hexdigest()
                        if self.comparison:
                            similarity = self.comparison.compare(
                                event, rgb, depth, digest, self.digest
                            )
                            if similarity is None:
                                return
                            detail.update(similarity=similarity, rgb8_sha256=digest)
                        if self.query.object_label is not None:
                            inference = _recorded_inference(event, payload, self.query, digest)
                            if not inference:
                                return
                            detail["inference"] = inference
                        if self.query.pixels_uv:
                            if depth is None:
                                self.missing = "RGBD_PLANES_MISSING"
                                return
                            detail.update(
                                _sample_pixels(
                                    payload,
                                    self.query.pixels_uv,
                                    rgb,
                                    depth,
                                    raw_only=self.query.log_time_ns is not None,
                                )
                            )
                            detail["rgb8_sha256"] = digest
                    except _DepthUnavailableError:
                        self.unverified += 1
                        self.missing = "RGBD_DEPTH_UNVERIFIED"
                        return
                    except ValueError:
                        if self.comparison:
                            self.unverified += 1
                            self.missing = "VISUAL_EMBEDDING_UNVERIFIED"
                        elif self.query.object_label is not None:
                            self.unverified += 1
                            self.missing = "VISUAL_PROPOSAL_UNVERIFIED"
                        else:
                            self.missing = (
                                "RGBD_PLANES_INVALID" if inline else "RGBD_PLANES_MISSING"
                            )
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
            "log_time_ns_decimal": str(time),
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
        if result.get("similarity"):
            cost = result["similarity"]["cosine_distance"]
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


def _check_frame(
    event: dict[str, Any],
    image: PixelIdentity,
    scope: ObservationScope,
    source_timestamp_ns: int,
    digest: str,
) -> None:
    payload = event["payload"]
    if (
        event["source_timestamp_ns"] != source_timestamp_ns
        or event["frame_id"] != scope.frame_id
        or event["calibration_revision"] != scope.calibration_revision
        or payload.get("body_revision") != scope.body_revision
        or payload.get("world_revision") != scope.world_revision
        or payload["width"] != image.width
        or payload["height"] != image.height
        or digest != image.rgb8_sha256
    ):
        raise ValueError("image context mismatch")


def _recorded_inference(
    event: dict[str, Any],
    payload: dict[str, Any],
    query: RecordingSearch,
    digest: str,
) -> dict[str, Any] | None:
    proposal = RecordedProposal.model_validate(payload.get("proposal"))
    source = proposal.provenance
    scope, image = proposal.scope, source.image
    if event["clock_id"] != "utc":
        raise ValueError("model capture time requires a UTC clock")
    _check_frame(event, image, scope, proposal.capture_timestamp_ns, digest)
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
    payload: dict[str, Any],
    locations: list[list[int]],
    rgb: bytes,
    depth: bytes,
    *,
    raw_only: bool = False,
) -> dict[str, Any]:
    """Read only sealed MCAP bytes. File paths and URLs are never followed."""
    width, height = payload["width"], payload["height"]
    if any(u >= width or v >= height for u, v in locations):
        raise IndexError("pixel outside frame")
    unit = payload.get("depth_unit_m")
    intrinsics = _vector(payload.get("intrinsics"), 4)
    camera = None
    if (
        not raw_only
        and payload.get("rectified") is True
        and intrinsics
        and min(intrinsics[:2]) > 0
        and unit is not None and type(unit) in (int, float)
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
