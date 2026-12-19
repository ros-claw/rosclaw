"""Read-only import of closed, catalog-bound Practice recording facts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

from rosclaw.storage.fact_delivery import bind_sql_destination, private_queue
from rosclaw.storage.outbox import OutboxStore, OutboxWorker, _canonical_sha256
from rosclaw.storage.snapshot_files import _check_reference, _file_at, _file_fingerprint, _token

TARGET = "practice_recording_facts"


def indexed_recording_path(root: Path, fact: dict[str, Any]) -> Path:
    """Derive the local asset path from the trusted Practice layout."""
    from rosclaw.practice.storage.layout import PracticeLayout

    path = PracticeLayout(root).mcap_path(_token(fact["practice_id"], "practice ID"))
    if path.relative_to(root).as_posix() != fact["asset"]["path"]:
        raise ValueError("indexed asset path does not match the Practice layout")
    return path


def read_verified_recording(
    root: Path, fact: dict[str, Any], *, byte_limit: int, window: tuple[int, int] | None = None
) -> bytes | list[bytes]:
    """Verify the exact bytes returned for a scoped, indexed recording."""
    root = root.expanduser().resolve(strict=True)
    asset = fact["asset"]
    size = asset["size_bytes"]
    if window is not None and "chunks_v1" in asset:
        from rosclaw.storage.recording_index import read_chunks

        with _file_at(root, indexed_recording_path(root, fact)) as stream:
            return read_chunks(stream, asset, *window, byte_limit)
    if type(size) is not int or not 0 < size <= byte_limit:
        raise ValueError("indexed asset is outside the read budget")
    with _file_at(root, indexed_recording_path(root, fact)) as stream:
        content = stream.read(size + 1)
    if len(content) != size or hashlib.sha256(content).hexdigest() != asset["sha256"]:
        raise ValueError("practice recording digest or size mismatch")
    return content


def stage_practice_recording(
    data_root: Path,
    practice_id: str,
    *,
    scope_id: str,
    outbox: OutboxStore,
    index_chunks: bool = False,
    recovery_sha256: str | None = None,
    receipt: Path | None = None,
) -> dict[str, Any]:
    """Index one finalized snapshot. The caller supplies the operator's scope."""
    from rosclaw.practice.storage.catalog import PracticeCatalog
    from rosclaw.practice.storage.layout import PracticeLayout

    practice_id = _token(practice_id, "practice ID")
    scope_id = _token(scope_id, "scope")
    root = data_root.expanduser().resolve(strict=True)
    layout = PracticeLayout(root)

    artifact_path = layout.mcap_path(practice_id)
    chunks = None
    if recovery_sha256 is not None:
        from rosclaw.practice.storage.recovery import read_archive

        row, chunks = read_archive(layout, practice_id, recovery_sha256, receipt)
        asset = row["files"]["events_mcap"]
        row.update(
            mcap_sha256=asset["sha256"],
            mcap_bytes=asset["size_bytes"],
            manifest_sha256=row["files"]["manifest"]["sha256"],
        )
    else:
        if receipt is not None:
            raise ValueError("--receipt requires --recovery-sha256")
        with PracticeCatalog.recording_snapshot(root, layout.catalog_db_path) as catalog:
            bound = catalog.sealed_recording(practice_id)
        if bound is None:
            raise ValueError("practice episode has no sealed MCAP bound to its catalog")
        row = dict(bound)
        manifest_path = layout.manifest_path(practice_id)
        _check_reference(root, artifact_path, row["mcap_path"])
        _check_reference(root, manifest_path, row["manifest_path"])

        if _file_fingerprint(root, manifest_path)[0] != row["manifest_sha256"]:
            raise ValueError("practice manifest digest mismatch")
        if _file_fingerprint(root, artifact_path) != (row["mcap_sha256"], row["mcap_bytes"]):
            raise ValueError("practice recording digest or size mismatch")

    identity = {
        "scope_id": scope_id,
        "practice_id": practice_id,
        "episode_id": _token(row["episode_id"], "episode ID"),
    }
    fact = {
        **identity,
        "id": _canonical_sha256(identity),
        "session_id": row["session_id"],
        "robot_id": row["robot_id"],
        "body_id": row["body_id"],
        "evidence_domain": "UNKNOWN",
        "recorded_at": row["end_time"],
        "outcome": row["outcome"],
        "event_count": row["event_count"],
        "manifest_sha256": row["manifest_sha256"],
        "asset": {
            "path": artifact_path.relative_to(root).as_posix(),
            "sha256": row["mcap_sha256"],
            "size_bytes": row["mcap_bytes"],
            "media_type": "application/mcap",
        },
    }
    if index_chunks:
        if chunks is None:
            from rosclaw.storage.recording_index import build_chunk_index

            with _file_at(root, artifact_path) as handle:
                chunks = build_chunk_index(
                    handle, row["mcap_sha256"], expected_event_count=row["event_count"]
                )
        fact["asset"]["chunks_v1"] = chunks
    fact["content_hash"] = _canonical_sha256(fact)
    outbox.enqueue(
        TARGET,
        fact,
        idempotency_key=fact["id"],
        entity_type="practice_recording",
        entity_id=row["episode_id"],
    )
    return fact


class _RecordingWriter:
    def __init__(self, store: Any):
        self._store = store

    def save_to_seekdb(self, payload: dict[str, Any]) -> None:
        payload.pop("idempotency_key", None)
        self._store.write_practice_recording_fact(payload)


def add_practice_recordings_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "practice-recordings", help="Stage or deliver sealed Practice recording facts"
    )
    parser.add_argument(
        "--outbox", required=True, type=Path, help="Private recording delivery queue"
    )
    parser.add_argument("--data-root", type=Path, help="Stopped or saved Practice data root")
    parser.add_argument("--practice-id", help="Closed Practice ID")
    parser.add_argument("--scope", help="Operator-configured destination scope")
    parser.add_argument(
        "--index-chunks",
        action="store_true",
        help="Seal per-chunk digests when first importing a Practice MCAP",
    )
    parser.add_argument(
        "--recovery-sha256",
        help="Verify a detached sessions archive using a separately saved recovery digest",
    )
    parser.add_argument("--receipt", type=Path, help="Separate exported recovery file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--stage-only", action="store_true", help="Queue facts without connecting to SQL"
    )
    mode.add_argument(
        "--provision", action="store_true", help="Initialize the SQL schema as its owner"
    )
    parser.set_defaults(func=cmd_practice_recordings)

    for command, description in (
        ("practice-recovery", "Export recovery evidence from an intact recording catalog"),
        ("practice-rebuild", "Rebuild a sealed recording in a new offline workspace"),
    ):
        recovery = subparsers.add_parser(command, help=description)
        recovery.add_argument("--data-root", required=True, type=Path)
        recovery.add_argument("--practice-id", required=True)
        recovery.add_argument("--out", required=True, type=Path)
        if command == "practice-rebuild":
            recovery.add_argument("--recovery-sha256", required=True)
            recovery.add_argument("--receipt", type=Path, help="Separate exported recovery file")
        recovery.set_defaults(func=cmd_recovery)

    lookup = subparsers.add_parser("practice-recording", help="Read one Practice recording fact")
    lookup.add_argument("fact_id")
    lookup.add_argument(
        "--verify-data-root", type=Path, help="Verify the corresponding local recording"
    )
    lookup.set_defaults(func=cmd_practice_recording)


def cmd_recovery(args: argparse.Namespace) -> int:
    from rosclaw.practice.storage.recovery import recover

    try:
        print(json.dumps(recover(args)))
        return 0
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
        print(json.dumps({"status": "RECOVERY_FAILED", "reason": str(exc)}))
        return 1


def dispatch_practice_recordings_argv(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="rosclaw db")
    add_practice_recordings_parser(parser.add_subparsers(required=True))
    args = parser.parse_args(argv)
    return args.func(args)


def cmd_practice_recordings(args: argparse.Namespace) -> int:
    source = (args.data_root, args.practice_id, args.scope)
    stage = all(source)
    archive = args.recovery_sha256 is not None or args.receipt is not None
    if (any(source) or args.stage_only or args.index_chunks or archive) and not stage:
        print("--data-root, --practice-id and --scope are required together", file=sys.stderr)
        return 2
    if args.provision and stage:
        print("--provision initializes the schema independently of staging", file=sys.stderr)
        return 2

    try:
        if stage and args.outbox.expanduser().resolve().is_relative_to(
            args.data_root.expanduser().resolve()
        ):
            raise ValueError("practice recording outbox must be outside the source data root")
        path = private_queue(args.outbox, create=stage or args.provision)
        dsn = (
            None if args.stage_only else bind_sql_destination(path, os.getenv("ROSCLAW_SEEKDB_URL"))
        )
        outbox = OutboxStore(str(path))
        try:
            fact = (
                stage_practice_recording(
                    args.data_root,
                    args.practice_id,
                    scope_id=args.scope,
                    outbox=outbox,
                    index_chunks=args.index_chunks,
                    recovery_sha256=args.recovery_sha256,
                    receipt=args.receipt,
                )
                if stage
                else {}
            )
            if dsn:
                from rosclaw.memory.seekdb_client import SeekDBSQLStore

                store = (
                    SeekDBSQLStore(dsn, initialize_schema=True)
                    if args.provision
                    else SeekDBSQLStore(dsn)
                )
                try:
                    if args.provision:
                        store.connect()
                    OutboxWorker(outbox, _RecordingWriter(store), target=TARGET).flush()
                finally:
                    store.disconnect()
            stats = outbox.stats()
            print(json.dumps({**fact, "outbox": stats}))
            return int(not args.stage_only and (stats["total"] or stats["dead_letters"]) != 0)
        finally:
            outbox.close()
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"practice recordings import failed: {exc}", file=sys.stderr)
        return 1


def cmd_practice_recording(args: argparse.Namespace) -> int:
    from pymysql.err import MySQLError

    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    scope = os.getenv("ROSCLAW_MEMORY_SCOPE")
    dsn = os.getenv("ROSCLAW_MEMORY_SEEKDB_URL")
    try:
        if scope is None or dsn is None:
            raise ValueError("configure ROSCLAW_MEMORY_SCOPE and ROSCLAW_MEMORY_SEEKDB_URL")
        _token(scope, "scope")
        if not re.fullmatch(r"[0-9a-f]{64}", args.fact_id):
            raise ValueError("expected a lowercase SHA-256 fact ID")
        store = SeekDBSQLStore(dsn)
        try:
            fact = store.read_practice_recording_fact(scope_id=scope, fact_id=args.fact_id)
        finally:
            store.disconnect()
        if fact is None:
            print(json.dumps({"status": "FACT_NOT_FOUND"}))
            return 1
        verified = False
        if args.verify_data_root is not None:
            root = args.verify_data_root.expanduser().resolve(strict=True)
            asset = fact["asset"]
            path = indexed_recording_path(root, fact)
            if _file_fingerprint(root, path) != (asset["sha256"], asset["size_bytes"]):
                raise ValueError("practice recording digest or size mismatch")
            verified = True
        print(json.dumps({"status": "FOUND", "verified_local_asset": verified, "fact": fact}))
        return 0
    except (MySQLError, OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "FACT_UNAVAILABLE", "reason": type(exc).__name__}))
        return 1
