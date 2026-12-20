"""Read-only import of closed, catalog-bound Practice recording facts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from rosclaw.contracts.common import fact_digest
from rosclaw.storage.fact_delivery import (
    bind_sql_destination,
    destination_binding,
    drain_facts,
    lock_delivery,
    private_queue,
    save_cursor,
)
from rosclaw.storage.outbox import OutboxStore, _canonical_sha256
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
    commit: dict[str, Any] | None = None,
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
        # Chunk indexing already hashes the entire open MCAP and checks its
        # change time. Avoid a second full pass over the asset.
        if not index_chunks and _file_fingerprint(root, artifact_path) != (
            row["mcap_sha256"],
            row["mcap_bytes"],
        ):
            raise ValueError("practice recording digest or size mismatch")

    identity = {
        "scope_id": scope_id,
        "practice_id": practice_id,
        "episode_id": _token(row["episode_id"], "episode ID"),
    }
    fact = {
        **identity,
        "id": fact_digest(identity),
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
    if commit is not None and (
        commit["episode_id"] != fact["episode_id"]
        or commit["manifest_sha256"] != fact["manifest_sha256"]
        or commit["mcap_sha256"] != fact["asset"]["sha256"]
    ):
        raise ValueError("recording changed after discovery")
    if index_chunks:
        if chunks is None:
            from rosclaw.storage.recording_index import build_chunk_index

            with _file_at(root, artifact_path) as handle:
                if os.fstat(handle.fileno()).st_size != row["mcap_bytes"]:
                    raise ValueError("practice recording digest or size mismatch")
                chunks = build_chunk_index(
                    handle, row["mcap_sha256"], expected_event_count=row["event_count"]
                )
        fact["asset"]["chunks_v1"] = chunks
    fact["content_hash"] = fact_digest(fact)
    outbox.enqueue(
        TARGET,
        fact,
        idempotency_key=fact["id"],
        entity_type="practice_recording",
        entity_id=row["episode_id"],
    )
    return fact


def _checkpoint(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".recording-cursor")


def _destination(path: Path) -> str | None:
    target = private_queue(destination_binding(path), create=True)
    return target.read_text() if target.exists() else None


def _recording_destination(path: Path, stage_only: bool) -> str | None:
    cursor = private_queue(_checkpoint(path), create=True)
    saved = None
    if cursor.exists():
        saved = _read_checkpoint(cursor)
        if saved["queue"] != _queue_id(path):
            raise ValueError("Recording outbox was replaced. Replay into a fresh queue")
        if saved["destination"] != _destination(path) and saved["destination"] is not None:
            raise ValueError("Recording outbox destination is incomplete or changed")
    if stage_only:
        return None
    dsn = bind_sql_destination(path, os.getenv("ROSCLAW_SEEKDB_URL"))
    if saved is not None and saved["destination"] is None:
        # Bind a previously offline queue before the first SQL attempt.
        save_cursor(cursor, {**saved, "destination": _destination(path)})
    return dsn


def _queue_id(path: Path) -> list[int]:
    info = path.stat()
    return [info.st_dev, info.st_ino]


def _read_checkpoint(path: Path) -> dict[str, Any]:
    if path.stat().st_size > 2048:
        raise ValueError("oversized recording checkpoint")
    saved = json.loads(path.read_text())
    if not isinstance(saved, dict) or not {"destination", "queue"} <= saved.keys():
        raise ValueError("invalid recording checkpoint")
    return saved


def stage_recording_feed(
    data_root: Path,
    path: Path,
    outbox: OutboxStore,
    *,
    scope_id: str,
    index_chunks: bool = False,
    limit: int = 16,
) -> dict[str, Any]:
    """Follow a trusted, append-only Practice root under the delivery lock."""
    from rosclaw.practice.storage.catalog import PracticeCatalog
    from rosclaw.practice.storage.layout import PracticeLayout

    if not 1 <= limit <= 128:
        raise ValueError("expected a recording batch size between 1 and 128")
    scope_id = _token(scope_id, "scope")
    root = data_root.expanduser().resolve()
    checkpoint = private_queue(_checkpoint(path), create=True)
    catalog_path = PracticeLayout(root).catalog_db_path
    waiting = {
        "last_sequence": 0,
        "staged": 0,
        "recordings": [],
        "more": False,
        "staging": "WAITING_FOR_CATALOG",
    }
    if not catalog_path.exists() and not checkpoint.exists() and not catalog_path.is_symlink():
        return waiting
    info = catalog_path.stat()
    source = _canonical_sha256(
        {
            "root": str(root),
            "device": info.st_dev,
            "inode": info.st_ino,
            "scope": scope_id,
            "chunks": index_chunks,
        }
    )
    sequence = position = 0
    outbox.connect()
    queue_id = _queue_id(path)
    destination = _destination(path)
    if checkpoint.exists():
        saved = _read_checkpoint(checkpoint)
        if (
            saved.get("source") != source
            or saved["queue"] != queue_id
            or saved["destination"] != destination
        ):
            raise ValueError("recording checkpoint source, scope or index mode changed")
        sequence, position = saved.get("sequence"), saved.get("position")
        if type(sequence) is not int or type(position) is not int or not 0 < sequence <= position:
            raise ValueError("invalid recording checkpoint")
    try:
        with PracticeCatalog.recording_snapshot(root, catalog_path) as catalog:
            commits = catalog.recording_commits(position, limit + 1 + bool(position))
    except sqlite3.OperationalError as exc:
        # The recorder creates a new catalog and its tables in separate steps.
        if not position and str(exc).startswith("no such table:"):
            return waiting
        raise
    if position and (
        not commits
        or _canonical_sha256({"commit": commits.pop(0), "sequence": sequence})
        != saved.get("digest")
    ):
        raise ValueError("recording checkpoint anchor missing or changed")
    records = []
    for commit in commits[:limit]:
        fact = stage_practice_recording(
            root,
            commit["practice_id"],
            scope_id=scope_id,
            outbox=outbox,
            index_chunks=index_chunks,
            commit=commit,
        )
        sequence += 1
        save_cursor(
            checkpoint,
            {
                "source": source,
                "queue": queue_id,
                "sequence": sequence,
                "position": commit["position"],
                "digest": _canonical_sha256({"commit": commit, "sequence": sequence}),
                "destination": destination,
            },
        )
        records.append(
            {key: fact[key] for key in ("practice_id", "id", "event_count", "content_hash")}
        )
    return {
        "source_id": source,
        "last_sequence": sequence,
        "staged": len(records),
        "recordings": records,
        "more": len(commits) > limit,
    }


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
    parser.add_argument("--data-root", type=Path, help="Trusted local Practice data root")
    parser.add_argument(
        "--follow", action="store_true", help="Continuously index newly sealed nonempty recordings"
    )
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


def cmd_practice_recordings(args: argparse.Namespace) -> int:
    source = (args.data_root, args.practice_id or args.follow, args.scope)
    stage = all(source)
    archive = args.recovery_sha256 is not None or args.receipt is not None
    if args.follow and (args.practice_id is not None or archive):
        print("--follow reads the local catalog and excludes individual imports", file=sys.stderr)
        return 2
    if (any(source) or args.stage_only or args.index_chunks or archive) and not stage:
        print("provide --data-root, --scope and either --practice-id or --follow", file=sys.stderr)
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
        with ExitStack() as resources:
            lock_delivery(path, resources)
            checkpoint = _checkpoint(path)
            if checkpoint.exists() and (not path.is_file() or not path.stat().st_size):
                raise ValueError("Recording outbox is incomplete. Restore or use a fresh queue")
            if checkpoint.exists() and args.practice_id is not None:
                raise ValueError("use a separate queue for individual recordings")
            dsn = _recording_destination(path, args.stage_only)
            outbox = OutboxStore(str(path))
            resources.callback(outbox.close)

            def collect() -> dict[str, Any]:
                if args.follow:
                    return stage_recording_feed(
                        args.data_root,
                        path,
                        outbox,
                        scope_id=args.scope,
                        index_chunks=args.index_chunks,
                    )
                if not stage:
                    return {}
                return stage_practice_recording(
                    args.data_root,
                    args.practice_id,
                    scope_id=args.scope,
                    outbox=outbox,
                    index_chunks=args.index_chunks,
                    recovery_sha256=args.recovery_sha256,
                    receipt=args.receipt,
                )

            return drain_facts(
                outbox,
                dsn=dsn,
                stage=collect,
                target=TARGET,
                writer=_RecordingWriter,
                follow=args.follow,
                provision=args.provision,
            )
    except (OSError, ValueError, RuntimeError, OverflowError, sqlite3.Error) as exc:
        print(f"practice recordings import failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0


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
