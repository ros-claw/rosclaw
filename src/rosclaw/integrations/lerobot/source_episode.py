"""Project a historical source bundle onto the fixed-rate LeRobot episode format."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

from rosclaw.integrations.lerobot.canonical_timeline import build_canonical_timeline
from rosclaw.integrations.lerobot.clock_mapping import ClockMappingResult, build_clock_mappings
from rosclaw.integrations.lerobot.practice_normalizer import (
    NormalizationError,
    NormalizedFrame,
    NormalizedPracticeEpisode,
)
from rosclaw.integrations.lerobot.source_stream_reader import read_source_bundle
from rosclaw.integrations.lerobot.source_stream_schema import SourceStreamBundle
from rosclaw.integrations.lerobot.sync_config import SyncPolicy, default_sync_config
from rosclaw.integrations.lerobot.sync_missingness import apply_missing_policy
from rosclaw.integrations.lerobot.sync_provenance import VALIDITY_VALID, provenance_label
from rosclaw.integrations.lerobot.sync_report import (
    build_missingness_report_block,
    build_synchronization_report_block,
)
from rosclaw.integrations.lerobot.synchronize import synchronize_bundle

_TARGET = "episode_time"
_REQUIRED = {"observation.state", "action"}
_TELEMETRY = {
    "contact",
    "force_torque",
    "joint_effort",
    "joint_temperature",
    "joint_velocity",
    "motor_current",
}
_CAMERA_PREFIX = "observation.images."
_MAX_FRAMES = 100_000


def _relative_asset(base: Path, name: str) -> str:
    path = Path(name)
    if (
        not name
        or path.is_absolute()
        or ".." in path.parts
        or not (base / path).resolve().is_relative_to(base)
    ):
        raise NormalizationError("source_asset_outside_episode", f"Invalid asset path {name!r}.")
    return path.as_posix()


def _asset_digest(path: Path) -> str:
    try:
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()
    except OSError as exc:
        raise NormalizationError(
            "source_asset_unreadable", f"Cannot hash {path.name}: {exc}"
        ) from exc


def _check_streams(bundle: SourceStreamBundle, base: Path) -> set[str]:
    for key, stream in bundle.streams.items():
        domains = {sample.clock_domain for sample in stream.samples}
        if any(not clock or clock == "unknown" for clock in domains):
            raise NormalizationError("source_clock_unknown", f"Unknown clock in {key!r}.")
        if len(domains) != 1:
            raise NormalizationError(
                "source_clock_discontinuous",
                f"Expected one clock domain per stream in {key!r}.",
            )
        if key.startswith(_CAMERA_PREFIX):
            for sample in stream.samples:
                if sample.valid:
                    if not isinstance(sample.image_path, str):
                        raise NormalizationError(
                            "source_sample_invalid", f"Missing image in {key!r}."
                        )
                    sample.image_path = _relative_asset(base, sample.image_path)
            continue

        if key not in _REQUIRED and key.removeprefix("observation.") not in _TELEMETRY:
            raise NormalizationError(
                "source_stream_unsupported", f"Unsupported source stream {key!r}."
            )

        dimension = None
        for sample in stream.samples:
            if not sample.valid:
                continue
            value = sample.value
            predicate = _is_contact if key == "observation.contact" else _is_number
            if (
                sample.image_path is not None
                or not isinstance(value, list)
                or not value
                or not all(predicate(element) for element in value)
            ):
                raise NormalizationError(
                    "source_sample_invalid", f"Invalid value in source {key!r}."
                )
            if dimension is not None and len(value) != dimension:
                raise NormalizationError(
                    "source_sample_invalid", f"Changing vector length in {key!r}."
                )
            dimension = len(value)
    return {key for key in bundle.streams if key.startswith(_CAMERA_PREFIX)}


def _is_contact(value: Any) -> bool:
    return isinstance(value, bool) or (type(value) is int and value in (0, 1))


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and abs(value) <= 3.4028234e38


def _clock_mappings(bundle: SourceStreamBundle) -> tuple[ClockMappingResult, set[str]]:
    clocks = {
        stream.samples[0].clock_domain for stream in bundle.streams.values() if stream.samples
    }
    explicit = {mapping.source_clock for mapping in bundle.clock_sync.mappings}
    if bundle.clock_sync.target_clock != _TARGET or len(explicit) != len(
        bundle.clock_sync.mappings
    ):
        raise NormalizationError(
            "clock_mapping_invalid", "Expected unique mappings to episode_time."
        )
    for mapping in bundle.clock_sync.mappings:
        if (
            mapping.target_clock != _TARGET
            or mapping.source_clock == _TARGET
            or mapping.model not in {"identity", "offset", "affine"}
            or not mapping.authoritative
            or not math.isfinite(mapping.scale)
            or mapping.scale <= 0
            or (mapping.model != "affine" and mapping.scale != 1)
            or (mapping.model == "identity" and mapping.offset_ns != 0)
            or (
                mapping.fit_rmse_ns is not None
                and (not _is_number(mapping.fit_rmse_ns) or mapping.fit_rmse_ns < 0)
            )
        ):
            raise NormalizationError(
                "clock_mapping_invalid", f"Invalid mapping for {mapping.source_clock!r}."
            )
    inferred = clocks - explicit - {_TARGET}
    if inferred and len(clocks) > 1:
        raise NormalizationError(
            "clock_mapping_missing",
            f"Mixed clocks require explicit mappings to episode_time for {sorted(inferred)}.",
        )
    mapping_result = build_clock_mappings(bundle)
    for clock in inferred:
        mapping_result.mappings[clock].authoritative = False
    return mapping_result, inferred


def normalize_source_episode(
    episode: NormalizedPracticeEpisode,
    manifest: Path,
    *,
    fps: float | None,
    missing_policy: str,
) -> None:
    """Populate Practice frames and auditable alignment for source-bundle input."""
    if episode.frames:
        raise NormalizationError(
            "source_bundle_ambiguous", "A source bundle cannot contain aligned frames."
        )
    base = manifest.parent.resolve()
    episode.fps = float(episode.fps if fps is None else fps)
    if not episode.fps.is_integer() or episode.fps < 1:
        raise NormalizationError("invalid_fps", "Source export requires a positive integer FPS.")

    try:
        bundle = read_source_bundle(base, episode.episode_id)
    except (OSError, ValueError, TypeError, AttributeError, OverflowError) as exc:
        raise NormalizationError(
            "source_bundle_invalid", f"Cannot read source bundle: {exc}"
        ) from exc
    cameras = _check_streams(bundle, base)
    required = _REQUIRED | cameras
    mappings, inferred = _clock_mappings(bundle)
    config = default_sync_config(episode.fps)
    for camera in cameras:
        config.policies[camera] = SyncPolicy(method="nearest", max_skew_ms=50.0)
    timeline = build_canonical_timeline(bundle, mappings, episode.fps, max_frames=_MAX_FRAMES)
    observed = synchronize_bundle(bundle, config, mapping_result=mappings, timeline=timeline)

    if missing_policy != "drop-frame":
        # A mandatory action, state, or image cannot be manufactured by a fill policy.
        apply_missing_policy(
            "error",
            {key: observed.features[key] for key in sorted(required)},
            config,
            timeline.timestamps_sec,
        )
    result = apply_missing_policy(
        missing_policy, observed.features, config, timeline.timestamps_sec
    )
    kept = result.kept_frame_indices
    if not kept:
        raise NormalizationError(
            "sync_no_frames", "No complete frames remain after synchronization."
        )
    if kept[-1] - kept[0] + 1 != len(kept):
        raise NormalizationError(
            "sync_noncontiguous_frames",
            "Dropping interior frames would compress a gap in LeRobot time.",
        )

    digests = {
        path.relative_to(base).as_posix(): _asset_digest(path)
        for path in [base / manifest.name, *sorted((base / "streams").glob("*.jsonl"))]
    }
    clock_manifest = base / "clock_sync.json"
    if clock_manifest.exists():
        digests[clock_manifest.name] = _asset_digest(clock_manifest)

    features = result.features
    episode.frames = []
    for row, canonical_index in enumerate(kept):
        timestamp = timeline.timestamps_sec[canonical_index]
        frame = NormalizedFrame(
            frame_index=row,
            timestamp=timestamp - timeline.timestamps_sec[kept[0]],
            episode_time_sec=timestamp,
            clock_domain=mappings.target_clock,
            observation_state=features["observation.state"].values[row],
            action=features["action"].values[row],
            observation_images={
                key.removeprefix(_CAMERA_PREFIX): features[key].values[row]
                for key in sorted(cameras)
            },
        )
        for name in sorted(_TELEMETRY):
            feature = features.get(f"observation.{name}")
            if feature is not None and feature.valid[row] == VALIDITY_VALID:
                value = feature.values[row]
                setattr(frame, name, [bool(item) for item in value] if name == "contact" else value)
        for image in frame.observation_images.values():
            if image not in digests:
                digests[image] = _asset_digest(base / image)
        episode.frames.append(frame)

    observed.kept_frame_indices = kept
    observed.dropped_frame_indices = result.dropped_frame_indices
    sync = build_synchronization_report_block(observed, mappings, None)
    sync.update(
        {
            "level": "assumed_shared_clock" if inferred else "mapped",
            "clock_domains": sorted(
                {stream.samples[0].clock_domain for stream in bundle.streams.values()}
            ),
            "clock_mappings_valid": not inferred,
            "inferred_clock_domains": sorted(inferred),
            "quality_profile": None,
        }
    )
    if inferred:
        sync["warnings"].append("A common source clock was assumed from matching domain labels.")
    missing = build_missingness_report_block(missing_policy)
    missing["missing_frames_by_feature"] = {
        key: len(feature.valid) - feature.valid.count(VALIDITY_VALID)
        for key, feature in observed.features.items()
        if any(valid != VALIDITY_VALID for valid in feature.valid)
    }
    episode.source_alignment = {
        "schema_version": "rosclaw.lerobot.source_alignment.v1",
        "episode_id": bundle.episode_id,
        "synchronization": sync,
        "missingness": missing,
        "source_sha256": digests,
        "clock_mappings": mappings.to_dict(),
        "sync_config": config.to_dict(),
        "canonical_timestamps_sec": timeline.timestamps_sec,
        "written_canonical_indices": kept,
        "dropped_canonical_indices": result.dropped_frame_indices,
        "written_image_assets": {
            name: [frame.observation_images[name] for frame in episode.frames]
            for name in episode.frames[0].observation_images
        },
        "features": {
            key: {
                "raw_validity": feature.valid,
                "provenance": [provenance_label(value) for value in feature.provenance],
                "source_skew_ms": feature.source_skew_ms,
                "source_count": feature.source_count,
                "written_provenance": [
                    provenance_label(value) for value in features[key].provenance
                ],
            }
            for key, feature in observed.features.items()
        },
    }
