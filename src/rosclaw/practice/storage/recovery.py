"""Offline reconstruction of a single Practice recording from its sealed assets."""

from __future__ import annotations

import argparse
import hashlib
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from rosclaw.contracts.common import recording_domain
from rosclaw.practice.schemas import SCHEMA_VERSION, PracticeEventEnvelope
from rosclaw.practice.storage.catalog import PracticeCatalog, validate_recording_commit
from rosclaw.practice.storage.events import (
    MIGRATION_FORMAT,
    OWNER_FIELDS,
    event_identity,
    manifest_identity,
    recording_identity,
    validate_recording_scope,
)
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.storage.snapshot_files import (
    _check_reference,
    _copy_asset,
    _file_at,
    _file_fingerprint,
    _json_bytes,
    _new_root,
    _private_file,
    _private_stage,
    _publish,
    _publish_file,
    _read,
    _token,
    _write,
)
from rosclaw.utils.files import parse_json_object
from rosclaw.utils.yaml import load_unique_yaml

_FORMAT = "practice.recovery.v1"
_MAX_RECEIPT = 1024 * 1024


def _paths(layout: PracticeLayout, pid: str, sid: str, eid: str) -> dict[str, Path]:
    return {
        "manifest": layout.manifest_path(pid),
        "episode_json": layout.episode_json_path(pid),
        "events_mcap": layout.mcap_path(pid),
        "events_jsonl": layout.events_jsonl_path(pid),
        "summary": layout.sessions_dir
        / sid
        / "episodes"
        / eid
        / "artifacts"
        / "summary"
        / f"summary_{eid}.yaml",
    }


def _snapshot(layout: PracticeLayout, pid: str, *, verify_files: bool) -> bytes:
    """Capture only sealed metadata. Never transfer delivery flags or replay actions."""
    with PracticeCatalog.recording_snapshot(layout.data_root, layout.catalog_db_path) as catalog:
        bound = catalog.sealed_recording(pid)
        if not bound or not bound["event_count"]:
            raise ValueError("expected a nonempty sealed MCAP recording")
        sid = _token(bound["session_id"], "session ID")
        eid = _token(bound["episode_id"], "episode ID")
        episode = catalog.get_episode(eid)
        if episode is None:
            raise ValueError("missing episode")
        files = {}
        for kind, path in _paths(layout, pid, sid, eid).items():
            key = f"summary_{eid}" if kind == "summary" else f"{pid}_{kind}"
            row = catalog.get_artifact_v2(key)
            if not row or (row["artifact_type"], row["session_id"], row["episode_id"]) != (
                kind,
                sid,
                eid,
            ):
                raise ValueError(f"missing or mismatched {kind} evidence")
            _check_reference(layout.data_root, path, row["path"])
            if verify_files and _file_fingerprint(layout.data_root, path) != (
                row["sha256"],
                row["size_bytes"],
            ):
                raise ValueError(f"changed recording asset: {kind}")
            files[kind] = {
                k: row[k]
                for k in ("sha256", "size_bytes", "schema_name", "created_at", "metadata_json")
            }
        metadata = parse_json_object(bound["metadata_json"])
        receipt = _json_bytes(
            {
                "format": _FORMAT,
                "practice_id": pid,
                "session_id": sid,
                "episode_id": eid,
                "robot_id": bound["robot_id"],
                "body_id": bound["body_id"],
                "event_count": bound["event_count"],
                "end_time": bound["end_time"],
                "metadata": {
                    k: metadata[k]
                    for k in (
                        "body_id",
                        *OWNER_FIELDS,
                        "sources",
                        "seekdb_enabled",
                        "flush_barrier",
                        "evidence_domain",
                    )
                    if k in metadata
                },
                "files": files,
                "outcome": bound["outcome"],
                "policy_id": episode["policy_id"],
                "success": episode["success"],
                "metrics": episode["metrics_json"],
            }
        )
        if len(receipt) > _MAX_RECEIPT:
            raise ValueError("oversized recovery receipt")
        return receipt


def save_recovery(layout: PracticeLayout, pid: str) -> str:
    """Use the recorder's already committed hashes without rereading the media."""
    pid = _token(pid, "practice ID")
    layout = PracticeLayout(layout.data_root.resolve(strict=True))
    receipt = _snapshot(layout, pid, verify_files=False)
    path = layout.session_dir(pid) / "recovery.json"
    _publish_file(path, receipt)
    return hashlib.sha256(receipt).hexdigest()


def _verify_events(
    layout: PracticeLayout,
    data: dict[str, Any],
    manifest: dict[str, Any],
    emit: Callable[[PracticeEventEnvelope, bytes, int], None] | None = None,
    *,
    legacy_clocks: bool = False,
) -> list[list[Any]]:
    """Stream the same checks for archive import and optional local reconstruction."""
    from rosclaw.storage.recording_index import build_chunk_index

    pid = data["practice_id"]
    files = data["files"]
    count = size = 0
    checksum = hashlib.sha256()

    identity = recording_identity(manifest_identity(manifest), [data, data["metadata"]])
    seen: set[str] = set()

    def record(raw: bytes, log_time: int, sequence: int) -> None:
        nonlocal count, size, identity
        count += 1
        try:
            event = PracticeEventEnvelope.model_validate(parse_json_object(raw), strict=True)
            if not legacy_clocks and event.utc_nanoseconds() != log_time:
                raise ValueError("inconsistent event timestamp")
        except ValueError as exc:
            raise ValueError(f"invalid Practice envelope at sequence {count}") from exc
        if (
            event.schema_version != SCHEMA_VERSION
            or not {"schema_version", "event_id", "timestamp_ns", "timestamp_utc"}
            <= event.model_fields_set
            or event.practice_id != pid
            or event.session_id != data["session_id"]
            or event.episode_id != data["episode_id"]
            or event.timestamp_ns != log_time
            or sequence != count
            or event.sequence_id != count
            or b"\n" in raw
        ):
            raise ValueError("recording event identity, time or sequence mismatch")
        identity = event_identity(identity, vars(event), seen)
        if count == 1 and data["body_id"] and event.body_id not in (None, data["body_id"]):
            raise ValueError("mixed body_id in recording header")
        recording_domain(data["metadata"], event.quality)
        if emit:
            emit(event, raw, size)
        size += len(raw) + 1
        checksum.update(raw)
        checksum.update(b"\n")

    with _file_at(layout.data_root, layout.mcap_path(pid)) as mcap:
        if os.fstat(mcap.fileno()).st_size != files["events_mcap"]["size_bytes"]:
            raise ValueError("practice recording digest or size mismatch")
        chunks = build_chunk_index(
            mcap,
            files["events_mcap"]["sha256"],
            expected_event_count=data["event_count"],
            on_message=record,
        )
    if (size, checksum.hexdigest()) != (
        files["events_jsonl"]["size_bytes"],
        files["events_jsonl"]["sha256"],
    ):
        raise ValueError("reconstructed JSONL does not match the original")
    return chunks


def _receipt(layout: PracticeLayout, pid: str, expected: str, path: Path | None) -> bytes:
    path = path.expanduser().absolute() if path else layout.session_dir(pid) / "recovery.json"
    with _file_at(path.parent, path) as source:
        receipt = source.read(_MAX_RECEIPT + 1)
    if len(receipt) > _MAX_RECEIPT or hashlib.sha256(receipt).hexdigest() != expected:
        raise ValueError("recovery digest mismatch")
    return receipt


def verify_episode(
    manifest: dict[str, Any],
    episode: dict[str, Any],
    eid: str,
    body_id: str | None,
    *,
    legacy_clocks: bool = False,
) -> None:
    """The original 1.3 writer sampled the two end times separately."""
    status = manifest["status"]
    # Early v1 writers carried these references only in the session summary.
    # A newer pair must carry the whole set and agree with the pinned receipt.
    has_references = "episode_id" in manifest or "episode_id" in episode or "body_id" in episode
    if (
        episode["schema_version"] != "practice.episode.v1"
        or type(episode["event_count"]) is not int
        or (not legacy_clocks and episode["end_time"] != manifest["end_time"])
        or (
            has_references
            and (
                manifest.get("episode_id") != eid
                or episode.get("episode_id") != eid
                or "body_id" not in episode
                or episode["body_id"] != body_id
            )
        )
        or any(
            _json_bytes(episode[k]) != _json_bytes(manifest[k])
            for k in (
                "practice_id",
                "session_id",
                "robot_id",
                "robot_type",
                "task",
                "sources",
                "start_time",
                "event_count",
                "duration_ms",
            )
        )
        or any(
            _json_bytes(episode[k]) != _json_bytes(status[k])
            for k in ("outcome", "reward", "failure_labels")
        )
    ):
        raise ValueError("episode does not match the sealed manifest")


def _verify_metadata(root: Path, receipt: bytes, pid: str) -> tuple[dict[str, Any], dict[str, Any]]:
    data = parse_json_object(receipt)
    if not isinstance(data, dict) or data["format"] != _FORMAT or data["practice_id"] != pid:
        raise ValueError("recovery identity mismatch")
    sid = _token(data["session_id"], "session ID")
    eid = _token(data["episode_id"], "episode ID")
    validate_recording_commit(pid, data["event_count"], data["metadata"])
    if data["event_count"] < 1:
        raise ValueError("expected a nonempty sealed recording")
    documents = {}
    paths = _paths(PracticeLayout(root), pid, sid, eid)
    files = data["files"]
    if not isinstance(files, dict) or files.keys() != paths.keys():
        raise ValueError("invalid recording file inventory")
    for kind, path in paths.items():
        spec = files[kind]
        if type(spec["size_bytes"]) is not int or spec["size_bytes"] < 0:
            raise ValueError("invalid recording file size")
        fingerprint = spec["sha256"], spec["size_bytes"]
        if kind == "events_mcap":
            continue  # Streamed separately, including the original JSONL digest.
        if kind == "events_jsonl":
            if (path.exists() or path.is_symlink()) and _file_fingerprint(
                root, path
            ) != fingerprint:
                raise ValueError("original JSONL does not match the receipt")
            continue
        raw = _read(root, path.relative_to(root).as_posix(), limit=_MAX_RECEIPT)
        if (hashlib.sha256(raw).hexdigest(), len(raw)) != fingerprint:
            raise ValueError(f"changed or oversized recording metadata: {kind}")
        documents[kind] = raw
    try:
        manifest = load_unique_yaml(documents["manifest"], plain=True)
        summary = load_unique_yaml(documents["summary"], plain=True)
    except yaml.YAMLError as exc:
        raise ValueError("invalid recording metadata") from exc
    if (
        not isinstance(manifest, dict)
        or manifest["schema_version"] != "practice.manifest.v1"
        or manifest["mcap_recording"] != data["metadata"]["flush_barrier"]["mcap_recording"]
        or any(
            _json_bytes(manifest[k]) != _json_bytes(data[k])
            for k in ("practice_id", "session_id", "robot_id", "body_id", "event_count", "end_time")
        )
    ):
        raise ValueError("manifest identity mismatch")
    task = manifest["task"]
    status = manifest["status"]
    episode = parse_json_object(documents["episode_json"])
    recording_domain(data["metadata"], manifest, episode)
    validate_recording_scope(manifest, [], episode, data, data["metadata"])
    verify_episode(manifest, episode, eid, data["body_id"])
    if (
        not isinstance(summary, dict)
        or type(data["success"]) is not bool
        or any(
            _json_bytes(summary[k]) != _json_bytes(data[k])
            for k in (
                "session_id",
                "episode_id",
                "event_count",
                "outcome",
                "success",
                "body_id",
                "policy_id",
                "metrics",
            )
        )
        or _json_bytes(summary["failure_labels"]) != _json_bytes(status["failure_labels"])
        or summary["skill_id"] != task["skill_id"]
    ):
        raise ValueError("episode summary does not match the recovery receipt")
    # The 1.3 writers generated their UTC text and log time separately. Only
    # accept both original values with the migration inventory bound to every file.
    legacy = manifest.get("legacy_source")
    if legacy is not None:
        digest = hashlib.sha256(_json_bytes(legacy)).hexdigest()
        if (
            not isinstance(legacy, dict)
            or legacy.get("format") != MIGRATION_FORMAT
            or "evidence_domain" in data["metadata"]
            or not isinstance(legacy.get("stream"), dict)
            or any(
                _json_bytes(legacy["stream"].get(k)) != _json_bytes(files["events_jsonl"][k])
                for k in ("sha256", "size_bytes")
            )
            or any(
                spec.get("metadata_json") != {"legacy_source_sha256": digest}
                for spec in files.values()
            )
        ):
            raise ValueError("recording migration identity mismatch")
    return data, manifest


def read_recording(
    layout: PracticeLayout, pid: str, expected: str | None, path: Path | None, *, index_chunks: bool
) -> tuple[dict[str, Any], list[list[Any]] | None]:
    """Bind facts to the same evidence used for local recovery and archive import."""
    if expected is None:
        if path is not None:
            raise ValueError("--receipt requires --recovery-sha256")
        receipt = _snapshot(layout, pid, verify_files=False)
    else:
        if layout.indexes_dir.exists() or layout.indexes_dir.is_symlink():
            raise ValueError("archive import requires a sessions-only snapshot without indexes")
        receipt = _receipt(layout, pid, expected, path)
    try:
        data, manifest = _verify_metadata(layout.data_root, receipt, pid)
        if index_chunks or expected is not None:
            return data, _verify_events(
                layout, data, manifest, legacy_clocks=manifest.get("legacy_source") is not None
            )
        # Whole-file staging on Core does not require the optional MCAP reader.
        asset = data["files"]["events_mcap"]
        if _file_fingerprint(layout.data_root, layout.mcap_path(pid)) != (
            asset["sha256"],
            asset["size_bytes"],
        ):
            raise ValueError("practice recording digest or size mismatch")
        return data, None
    except (TypeError, KeyError, OverflowError, RecursionError) as exc:
        raise ValueError("invalid recording evidence") from exc


def _rebuild(
    root: Path, stage: PracticeLayout, dest: PracticeLayout, receipt: bytes, pid: str
) -> int:
    data, manifest = _verify_metadata(root, receipt, pid)
    sid, eid = data["session_id"], data["episode_id"]
    paths = _paths(stage, pid, sid, eid)
    for kind, path in paths.items():
        if kind != "events_jsonl":
            spec = data["files"][kind]
            relative = path.relative_to(stage.data_root)
            _copy_asset(root, relative.as_posix(), spec["sha256"], spec["size_bytes"], path)
    task = manifest["task"]
    status = manifest["status"]
    shared = {
        "session_id": sid,
        "body_id": data["body_id"],
        "outcome": data["outcome"],
        "started_at": manifest["start_time"],
        "ended_at": data["end_time"],
    }
    with PracticeCatalog(stage.catalog_db_path) as catalog:
        catalog.insert_practice(
            {
                "practice_id": pid,
                "session_id": sid,
                "episode_id": eid,
                "robot_id": data["robot_id"],
                "robot_type": manifest["robot_type"],
                "task_id": task["task_id"],
                "task_name": task["task_name"],
                "skill_id": task["skill_id"],
                "start_time": manifest["start_time"],
                "end_time": data["end_time"],
                "outcome": status["outcome"],
                "reward": status["reward"],
                "duration_ms": manifest["duration_ms"],
                "manifest_path": str(dest.manifest_path(pid)),
                "events_jsonl_path": str(dest.events_jsonl_path(pid)),
            }
        )
        catalog.insert_session(
            {
                **shared,
                "practice_id": pid,
                "task_name": task["task_name"],
                "status": "closed",
                "event_count": data["event_count"],
                "artifact_count": 1,
                "metadata": data["metadata"],
            }
        )
        catalog.insert_episode(
            {
                **shared,
                "episode_id": eid,
                "skill_id": task["skill_id"],
                "policy_id": data["policy_id"],
                "success": data["success"],
                "failure_labels": status["failure_labels"],
                "metrics": data["metrics"],
            }
        )
        for kind, path in _paths(dest, pid, sid, eid).items():
            spec = data["files"][kind]
            key = f"summary_{eid}" if kind == "summary" else f"{pid}_{kind}"
            record = {
                "artifact_id": key,
                "artifact_type": kind,
                "session_id": sid,
                "episode_id": eid,
                "path": str(path),
                "metadata": spec["metadata_json"],
                **{k: spec[k] for k in ("sha256", "size_bytes", "schema_name", "created_at")},
            }
            catalog.insert_artifact_v2(record)
            if kind == "summary":
                inventory = {
                    "schema_version": "artifact_manifest.v1",
                    "session_id": sid,
                    "episode_id": eid,
                    "artifacts": {key: record},
                }
                _write(
                    paths[kind].parents[2] / "artifact_manifest.yaml",
                    yaml.safe_dump(inventory).encode(),
                )
        with _private_file(stage.events_jsonl_path(pid)) as output:

            def emit(event: PracticeEventEnvelope, raw: bytes, offset: int) -> None:
                catalog.insert_recorded_event(event, dest.events_jsonl_path(pid), offset)
                output.write(raw)
                output.write(b"\n")

            _verify_events(
                stage, data, manifest, emit, legacy_clocks=manifest.get("legacy_source") is not None
            )
            output.flush()
            os.fsync(output.fileno())
        if not catalog.flush_until(data["event_count"])["ok"]:
            raise RuntimeError("rebuilt event index did not commit")
    if _snapshot(stage, pid, verify_files=False) != receipt:
        raise ValueError("rebuilt recording does not match the receipt")
    _write(stage.session_dir(pid) / "recovery.json", receipt)
    return data["event_count"]


def recover(args: argparse.Namespace) -> dict[str, Any]:
    root = args.data_root.expanduser().resolve(strict=True)
    pid = _token(args.practice_id, "practice ID")
    layout = PracticeLayout(root)
    dest = _new_root(args.out)
    if dest.exists() or dest.is_relative_to(root):
        raise ValueError("choose a new path outside the source recording root")
    expected = getattr(args, "recovery_sha256", None)
    if expected is None:
        receipt = _snapshot(layout, pid, verify_files=True)
        _publish_file(dest, receipt)
        return {
            "status": "EXPORTED",
            "practice_id": pid,
            "recovery_sha256": hashlib.sha256(receipt).hexdigest(),
        }
    receipt = _receipt(layout, pid, expected, args.receipt)
    with _private_stage(dest) as stage:
        count = _rebuild(root, PracticeLayout(stage), PracticeLayout(dest), receipt, pid)
        _publish(stage, dest)
    return {
        "status": "REBUILT",
        "practice_id": pid,
        "event_count": count,
        "recovery_sha256": expected,
    }
