"""Import a closed ROSClaw 1.3 Practice snapshot into a new offline workspace.

The source catalog, original file hashes and close timestamps are evidence
about the archive only. Only the newly verified copy receives a recovery seal.
"""

from __future__ import annotations

import argparse
import hashlib
from contextlib import nullcontext
from typing import Any

import yaml

from rosclaw.contracts.common import fact_time_key
from rosclaw.practice.storage import recovery
from rosclaw.practice.storage.catalog import PracticeCatalog
from rosclaw.practice.storage.events import (
    MIGRATION_FORMAT,
    manifest_identity,
    recording_identity,
    recording_parts,
)
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.storage.snapshot_files import (
    _check_reference,
    _copy_asset,
    _file_fingerprint,
    _json_bytes,
    _new_root,
    _private_stage,
    _publish,
    _read,
    _stable_file,
    _token,
    _write,
)
from rosclaw.utils.files import parse_json_object
from rosclaw.utils.yaml import load_unique_yaml


def _digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _metadata(layout: PracticeLayout, catalog: PracticeCatalog, pid: str) -> dict[str, Any]:
    practice = catalog.get_practice(pid)
    if not practice:
        raise ValueError("unknown 1.3 practice")
    sid = _token(practice["session_id"], "session ID")
    eid = _token(practice["episode_id"], "episode ID")
    session = catalog.get_session(sid)
    episode_row = catalog.get_episode(eid)
    if (
        not session
        or not episode_row
        or session["status"] != "closed"
        or session["practice_id"] != pid
        or episode_row["session_id"] != sid
    ):
        raise ValueError("missing or unclosed 1.3 recording")
    count = session["event_count"]
    metadata = session["metadata_json"]
    if (
        type(count) is not int
        or count < 1
        or not isinstance(metadata, dict)
        or "evidence_domain" in metadata
    ):
        raise ValueError("expected a nonempty unlabeled 1.3 recording")
    barrier = metadata.get("flush_barrier")
    if barrier is not None:
        expected: dict[str, Any] = {
            "ok": True,
            "target": count,
            "events_watermark": count,
            "event_index_watermark": count,
            "jsonl_watermark": count,
            "mcap_watermark": barrier.get("mcap_watermark") if isinstance(barrier, dict) else None,
            "failed_sequences": {},
        }
        watermark = expected["mcap_watermark"]
        if (
            type(watermark) is not int
            or watermark not in (0, count)
            or _json_bytes(barrier) != _json_bytes(expected)
        ):
            raise ValueError("incomplete or non-legacy recording commit")
    elif "flush_barrier" in metadata:
        raise ValueError("invalid 1.3 recording commit")
    files, documents = _assets(layout, catalog, practice, barrier)
    return _bind_documents(
        layout,
        catalog,
        practice,
        session,
        episode_row,
        metadata,
        files,
        documents,
        barrier is not None,
    )


def _assets(
    layout: PracticeLayout,
    catalog: PracticeCatalog,
    practice: dict[str, Any],
    barrier: dict[str, Any] | None,
) -> tuple[dict[str, tuple[str, int]], dict[str, Any]]:
    pid, sid, eid = (practice[k] for k in ("practice_id", "session_id", "episode_id"))
    paths = recovery._paths(layout, pid, sid, eid)
    root = layout.data_root
    for kind in ("manifest", "events_jsonl"):
        _check_reference(root, paths[kind], practice[kind + "_path"])
    files = {}
    documents = {}
    for kind, path in paths.items():
        name = f"summary_{eid}" if kind == "summary" else f"{pid}_{kind}"
        row = catalog.get_artifact_v2(name)
        if kind == "events_mcap":
            if (
                row
                or path.is_symlink()
                or path.exists() != bool(barrier and barrier["mcap_watermark"])
            ):
                raise ValueError("unexpected or missing 1.3 MCAP")
            if path.exists():
                files[kind] = _file_fingerprint(root, path)
            continue
        if (
            kind == "summary"
            and barrier is None
            and row is None
            and not path.exists()
            and not path.is_symlink()
        ):
            continue
        if not row or (row["artifact_type"], row["session_id"], row["episode_id"]) != (
            kind,
            sid,
            eid,
        ):
            raise ValueError(f"missing or mismatched 1.3 {kind} reference")
        _check_reference(root, path, row["path"])
        if kind == "events_jsonl":
            files[kind] = (row["sha256"], row["size_bytes"])
        else:
            raw = _read(root, path.relative_to(root).as_posix(), limit=recovery._MAX_RECEIPT)
            if (_digest(raw), len(raw)) != (row["sha256"], row["size_bytes"]):
                raise ValueError(f"changed 1.3 {kind}")
            files[kind] = (row["sha256"], row["size_bytes"])
            documents[kind] = (
                parse_json_object(raw)
                if kind == "episode_json"
                else load_unique_yaml(raw, plain=True)
            )
    return files, documents


def _bind_documents(
    layout: PracticeLayout,
    catalog: PracticeCatalog,
    practice: dict[str, Any],
    session: dict[str, Any],
    episode_row: dict[str, Any],
    metadata: dict[str, Any],
    files: dict[str, tuple[str, int]],
    documents: dict[str, Any],
    indexed: bool,
) -> dict[str, Any]:
    pid = practice["practice_id"]
    sid = practice["session_id"]
    eid = practice["episode_id"]
    count = session["event_count"]
    root = layout.data_root
    paths = recovery._paths(layout, pid, sid, eid)
    manifest = documents["manifest"]
    episode = documents["episode_json"]
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != "practice.manifest.v1"
        or episode.get("schema_version") != "practice.episode.v1"
        or any(
            k in doc
            for doc in (episode, manifest)
            for k in ("episode_id", "evidence_domain", "mcap_recording", "legacy_source")
        )
        or "body_id" in episode
        or "mcap_recording" in metadata
        or (layout.session_dir(pid) / "recovery.json").exists()
        or (layout.session_dir(pid) / "recovery.json").is_symlink()
    ):
        raise ValueError("not a legacy 1.3 Practice manifest")
    recovery.verify_episode(manifest, episode, eid, session["body_id"], legacy_clocks=True)
    identity = recording_identity(
        manifest_identity(manifest), [metadata, episode, practice, episode_row]
    )
    task = manifest["task"]
    status = manifest["status"]
    if not isinstance(task, dict) or not isinstance(status, dict):
        raise ValueError("invalid 1.3 task or result")
    # Both writers took a new timestamp at each close step. Retain each
    # spelling and bind the output to the original manifest end time.
    closed = {
        "practice": practice["end_time"],
        "session": session["ended_at"],
        "episode": episode_row["ended_at"],
        "manifest": manifest["end_time"],
        "episode_json": episode["end_time"],
    }
    start = fact_time_key(practice["start_time"])
    if any(fact_time_key(x) < start for x in closed.values()):
        raise ValueError("legacy recording ends before its start")
    expected_outcome = {
        "FAILED": "failure",
        "SUCCESS": "success",
        "PARTIAL": "partial",
        "UNKNOWN": "unknown",
    }.get(practice["outcome"])
    if (
        expected_outcome is None
        or session["outcome"] != episode_row["outcome"]
        or episode_row["outcome"] not in (expected_outcome, practice["outcome"])
        or episode_row["success"] is not (practice["outcome"] == "SUCCESS")
        or any(
            practice[k] != manifest[k]
            for k in (
                "practice_id",
                "session_id",
                "robot_id",
                "robot_type",
                "start_time",
                "duration_ms",
            )
        )
        or any(practice[k] != task[k] for k in ("task_id", "task_name", "skill_id"))
        or episode_row["skill_id"] != task["skill_id"]
        or session["task_name"] != task["task_name"]
        or session["started_at"] != practice["start_time"]
        or episode_row["started_at"] != practice["start_time"]
        or any(practice[k] != status[k] for k in ("outcome", "reward"))
        or status["failure_labels"] != episode_row["failure_labels_json"]
        or manifest["event_count"] != count
        or type(manifest["event_count"]) is not int
        or not manifest["body_id"]
        == session["body_id"]
        == episode_row["body_id"]
        == metadata.get("body_id")
        or metadata.get("policy_id") != episode_row["policy_id"]
        or not isinstance(episode_row["metrics_json"], dict)
        or episode_row["metrics_json"]["duration_ms"] != practice["duration_ms"]
        or episode_row["metrics_json"]["reward"] != practice["reward"]
        or type(episode_row["metrics_json"]["source_event_count"]) is not int
        or episode_row["metrics_json"]["source_event_count"] != catalog.count_source_events(pid)
    ):
        raise ValueError("legacy recording catalog identity or outcome mismatch")
    for doc, kind in [(manifest, "manifest"), (episode, "episode_json")]:
        for key, ref in (
            ("events_jsonl", "events_jsonl"),
            ("mcap", "events_mcap"),
            ("episode_json", "episode_json") if kind == "manifest" else ("manifest", "manifest"),
        ):
            _check_reference(root, paths[ref], doc["artifacts"][key])
    summary = {
        "session_id": sid,
        "episode_id": eid,
        "body_id": session["body_id"],
        "policy_id": episode_row["policy_id"],
        "event_count": count,
        "success": episode_row["success"],
        "skill_id": episode_row["skill_id"],
        "outcome": episode_row["outcome"],
        "failure_labels": episode_row["failure_labels_json"],
        "metrics": episode_row["metrics_json"],
    }
    if "summary" in documents:
        old = documents["summary"]
        if not isinstance(old, dict) or any(old[k] != v for k, v in summary.items()):
            raise ValueError("inconsistent legacy episode summary")
        summary = old
    return {
        "identity": recording_identity(identity, [summary]),
        "manifest": manifest,
        "episode": episode,
        "summary": summary,
        "files": files,
        "closed": closed,
        "writer": "recorder" if indexed else "coordinator",
    }


def _verify_projection(
    catalog: PracticeCatalog,
    event: dict[str, Any],
    layout: PracticeLayout,
    offset: int,
    indexed: bool,
) -> None:
    key = event["event_id"]
    row = catalog.recorded_event(key)
    if (
        not row
        or any(
            row[k] != event[k]
            for k in (
                "event_id",
                "practice_id",
                "source",
                "event_type",
                "timestamp_ns",
                "timestamp_utc",
                "action_id",
                "task_id",
                "skill_id",
            )
        )
        or row["tags"] != ",".join(event["tags"])
        or (parse_json_object(row["payload_ref"]) if row["payload_ref"] else {})
        != event["payload_ref"]
    ):
        raise ValueError("event differs from the 1.3 catalog")
    if indexed:
        index = catalog.get_event_index(key)
        if (
            not index
            or index["byte_offset"] != offset
            or any(
                index[k] != event[k]
                for k in ("session_id", "episode_id", "timestamp_ns", "event_type")
            )
            or index["summary_json"]
            != {k: event[k] for k in ("source", "robot_id", "body_id", "task_id", "skill_id")}
        ):
            raise ValueError("inconsistent 1.3 recording event index")
        _check_reference(
            layout.data_root, layout.events_jsonl_path(event["practice_id"]), index["artifact_id"]
        )


def _stream(
    layout: PracticeLayout,
    catalog: PracticeCatalog,
    info: dict[str, Any],
    copy: PracticeLayout | None,
) -> dict[str, Any]:
    from rosclaw.practice.schemas import SCHEMA_VERSION, PracticeEventEnvelope
    from rosclaw.practice.writers.mcap_writer import McapWriter
    from rosclaw.sandbox.replay_analysis import _MAX_CHUNK_BYTES

    manifest, summary, files = info["manifest"], info["summary"], info["files"]
    pid = manifest["practice_id"]
    identity = info["identity"]
    path = layout.events_jsonl_path(pid)
    parts = recording_parts(path)
    count = manifest["event_count"]
    indexed = info["writer"] == "recorder"
    events, index = catalog.recording_event_ids(pid)
    if (
        len(events) != count
        or (events if indexed else set()) != index
        or (indexed and len(parts) > 1)
    ):
        raise ValueError("incomplete 1.3 catalog or event index")
    sha = hashlib.sha256()
    size = seq = 0
    segments = []
    sink = McapWriter(copy.mcap_path(pid)) if copy and "events_mcap" not in files else nullcontext()
    with sink as writer:
        for part in parts:
            chunk = hashlib.sha256()
            with _stable_file(layout.data_root, part) as (raw, length):
                for line in iter(lambda: raw.readline(_MAX_CHUNK_BYTES + 1), b""):
                    if not line.endswith(b"\n") or len(line) > _MAX_CHUNK_BYTES:
                        raise ValueError("oversized or incomplete 1.3 event")
                    seq += 1
                    doc = parse_json_object(line)
                    event = PracticeEventEnvelope.model_validate(doc, strict=True)
                    if (
                        event.event_id not in events
                        or doc["schema_version"] != SCHEMA_VERSION
                        or doc["session_id"] != summary["session_id"]
                        or doc["episode_id"] != summary["episode_id"]
                        or event.sequence_id != seq
                        or event.practice_id != pid
                        or event.body_id not in (None, summary["body_id"])
                        or "evidence_domain" in event.quality
                        or "evidence_domain" in doc
                    ):
                        raise ValueError("invalid 1.3 recording event sequence or identity")
                    identity = recording_identity(identity, [doc])
                    _verify_projection(catalog, doc, layout, size, indexed)
                    events.remove(event.event_id)
                    if writer and not writer.write(doc):
                        raise ValueError("could not encode legacy recording")
                    chunk.update(line)
                    sha.update(line)
                    size += len(line)
            segments.append({"file": part.name, "size_bytes": length, "sha256": chunk.hexdigest()})
    if (
        (chunk.hexdigest(), length) != files["events_jsonl"]
        or seq != count
        or events
        or recording_parts(path) != parts
    ):
        raise ValueError("changed or incomplete legacy recording")
    return {"segments": segments, "sha256": sha.hexdigest(), "size_bytes": size}


def _prepare(
    layout: PracticeLayout, copy: PracticeLayout | None, pid: str
) -> tuple[dict[str, Any], bytes | None]:
    root = layout.data_root
    db = layout.catalog_db_path
    with (
        _stable_file(root, db) as (handle, _),
        PracticeCatalog(db, read_only=True, offline_snapshot=True) as catalog,
    ):
        src = _metadata(layout, catalog, pid)
        stream = _stream(layout, catalog, src, copy)
        source = {
            "format": MIGRATION_FORMAT,
            "catalog_sha256": hashlib.file_digest(handle, "sha256").hexdigest(),
            "writer": src["writer"],
            "closed_at": src["closed"],
            "files": src["files"],
            "stream": stream,
            "seekdb": src["manifest"].get("seekdb"),
        }
    if _file_fingerprint(root, db)[0] != source["catalog_sha256"]:
        raise ValueError("changed 1.3 catalog")
    manifest, episode, summary = src["manifest"], src["episode"], src["summary"]
    sealed = {"artifact_id": pid + "_events_mcap", "status": "sealed"}
    eid = summary["episode_id"]
    sid = summary["session_id"]
    count = summary["event_count"]
    stamp = manifest["end_time"]
    mcap = src["files"].get("events_mcap")
    digest = _digest(_json_bytes(source))
    report = {
        "source_sha256": digest,
        "source": source,
        "evidence_domain": "UNKNOWN",
        "practice_id": pid,
        "episode_id": eid,
        "session_id": sid,
        "event_count": count,
        "original_verify": manifest.get("fact_verify"),
        "original_outcome": manifest["status"]["outcome"],
        "mcap_origin": "preserved" if mcap else "encoded",
    }
    if copy is None:
        if mcap:
            # The legacy catalog did not seal MCAP. Reconstruct its entire stream
            # before offering a digest for approval, just as we do on restore.
            recovery._verify_events(
                layout,
                {
                    **summary,
                    "practice_id": pid,
                    "metadata": {},
                    "files": {
                        "events_jsonl": stream,
                        "events_mcap": {"sha256": mcap[0], "size_bytes": mcap[1]},
                    },
                },
                manifest,
                legacy_clocks=True,
            )
        return report, None

    # Prepare new core metadata without mutating, executing or backdating the source.
    paths = recovery._paths(copy, pid, sid, eid)
    if mcap:
        _copy_asset(
            root,
            layout.mcap_path(pid).relative_to(root).as_posix(),
            mcap[0],
            mcap[1],
            paths["events_mcap"],
        )
    manifest.update(
        episode_id=eid,
        mcap_recording=sealed,
        legacy_source=source,
        seekdb={"enabled": False, "committed": None},
    )
    episode.update(body_id=summary["body_id"], episode_id=eid, end_time=stamp)
    for kind, document in [("manifest", manifest), ("episode_json", episode), ("summary", summary)]:
        paths[kind].parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _write(paths[kind], _json_bytes(document))
    files = {}
    for kind, schema in (
        ("manifest", "yaml.snapshot"),
        ("episode_json", "json.episode_summary"),
        ("summary", "yaml.snapshot"),
        ("events_jsonl", "jsonl.event.stream"),
        ("events_mcap", "mcap.event.stream"),
    ):
        checksum, length = (
            (stream["sha256"], stream["size_bytes"])
            if kind == "events_jsonl"
            else _file_fingerprint(copy.data_root, paths[kind])
        )
        files[kind] = {
            "sha256": checksum,
            "size_bytes": length,
            "schema_name": schema,
            "created_at": stamp,
            "metadata_json": {"legacy_source_sha256": digest},
        }
    metadata = {
        "body_id": summary["body_id"],
        "policy_id": summary["policy_id"],
        "sources": manifest["sources"],
        "seekdb_enabled": False,
        "flush_barrier": {
            "ok": True,
            "target": count,
            "events_watermark": count,
            "event_index_watermark": count,
            "jsonl_watermark": count,
            "mcap_watermark": count,
            "failed_sequences": {},
            "mcap_recording": sealed,
        },
    }
    receipt = dict(
        format=recovery._FORMAT,
        practice_id=pid,
        robot_id=manifest["robot_id"],
        end_time=stamp,
        files=files,
        metadata=metadata,
        **{
            k: summary[k]
            for k in (
                "session_id",
                "episode_id",
                "body_id",
                "event_count",
                "outcome",
                "policy_id",
                "success",
                "metrics",
            )
        },
    )
    return report, _json_bytes(receipt)


def migrate_recording(args: argparse.Namespace) -> dict[str, Any]:
    """Inspect first, then materialize only the exact snapshot selected by its operator."""
    root = args.data_root.expanduser().resolve(strict=True)
    pid = _token(args.practice_id, "practice ID")
    layout = PracticeLayout(root)
    try:
        if args.out is None and args.source_sha256 is None:
            report, _ = _prepare(layout, None, pid)
            return {"status": "INSPECTED", **report}
        if not args.out or not args.source_sha256:
            raise ValueError("provide both --out and --source-sha256 after inspection")
        dest = _new_root(args.out)
        if dest.exists() or dest.is_relative_to(root):
            raise ValueError("choose a new workspace outside the source recording root")
        with _private_stage(dest) as work:
            temp = PracticeLayout(work / "translation")
            report, receipt = _prepare(layout, temp, pid)
            if report["source_sha256"] != args.source_sha256 or receipt is None:
                raise ValueError("1.3 source digest mismatch")
            stage = work / "copy"
            recovery._rebuild(
                temp.data_root, PracticeLayout(stage), PracticeLayout(dest), receipt, pid
            )
            _publish(stage, dest)
        return {"status": "MIGRATED", "recovery_sha256": _digest(receipt), **report}
    except (
        KeyError,
        AttributeError,
        TypeError,
        OverflowError,
        RecursionError,
        yaml.YAMLError,
    ) as exc:
        raise ValueError("invalid legacy recording metadata") from exc
