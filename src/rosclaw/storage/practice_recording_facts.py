"""Read-only import of closed, catalog-bound Practice recording facts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import stat
import sys
from contextlib import closing
from pathlib import Path
from typing import Any, BinaryIO

from rosclaw.storage.fact_delivery import bind_sql_destination, private_queue
from rosclaw.storage.outbox import OutboxStore, OutboxWorker, _canonical_sha256

TARGET = "practice_recording_facts"
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,127}")


def _token(value: str, name: str) -> str:
    if not isinstance(value, str) or not _TOKEN.fullmatch(value):
        raise ValueError(f"a bounded {name} is required")
    return value


def _file_at(root: Path, path: Path) -> BinaryIO:
    if not path.is_relative_to(root) or path.resolve(strict=True) != path:
        raise ValueError("recording evidence must be an unlinked file under the data root")
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0)
    source = os.fdopen(os.open(path, flags), "rb")
    if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
        source.close()
        raise ValueError("recording evidence must be a regular file")
    return source


def _file_fingerprint(root: Path, path: Path) -> tuple[str, int]:
    with _file_at(root, path) as handle:
        before = os.fstat(handle.fileno())
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        after = os.fstat(handle.fileno())
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ValueError("recording evidence changed during verification")
    return digest, before.st_size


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
) -> dict[str, Any]:
    """Index one finalized snapshot. The caller supplies the operator's scope."""
    from rosclaw.practice.storage.layout import PracticeLayout

    practice_id = _token(practice_id, "practice ID")
    scope_id = _token(scope_id, "scope")
    root = data_root.expanduser().resolve(strict=True)
    layout = PracticeLayout(root)

    # Never use the catalog constructor here. It opens the catalog for migration.
    with _file_at(root, layout.catalog_db_path):
        for suffix in ("-wal", "-shm", "-journal"):
            if layout.catalog_db_path.with_name(layout.catalog_db_path.name + suffix).is_symlink():
                raise ValueError("practice catalog sidecars must be unlinked")
        catalog_uri = layout.catalog_db_path.as_uri() + "?mode=ro"
        with closing(sqlite3.connect(catalog_uri, uri=True)) as catalog:
            catalog.row_factory = sqlite3.Row
            catalog.execute("BEGIN")
            row = catalog.execute(
                """
                SELECT p.practice_id, p.robot_id, p.session_id, p.episode_id, p.end_time,
                       s.body_id, e.outcome, s.event_count, m.path AS mcap_path,
                       m.sha256 AS mcap_sha256, m.size_bytes AS mcap_bytes,
                       f.sha256 AS manifest_sha256, f.path AS manifest_path
                FROM practices p
                JOIN practice_sessions s ON s.session_id = p.session_id
                     AND s.practice_id = p.practice_id AND s.status = 'closed'
                JOIN practice_episodes e ON e.episode_id = p.episode_id
                     AND e.session_id = s.session_id AND e.body_id IS s.body_id
                JOIN practice_artifacts m ON m.artifact_id = p.practice_id || '_events_mcap'
                     AND m.session_id = p.session_id AND m.episode_id = p.episode_id
                     AND m.artifact_type = 'events_mcap'
                JOIN practice_artifacts f ON f.artifact_id = p.practice_id || '_manifest'
                     AND f.session_id = p.session_id AND f.episode_id = p.episode_id
                     AND f.artifact_type = 'manifest'
                WHERE p.practice_id = ? AND p.end_time IS NOT NULL
                """,
                (practice_id,),
            ).fetchone()
    if row is None:
        raise ValueError("practice episode has no sealed MCAP bound to its catalog")
    artifact_path = layout.mcap_path(practice_id)
    manifest_path = layout.manifest_path(practice_id)
    # An old absolute catalog path may refer to a snapshot before relocation.
    for catalog_path, expected in (
        (row["mcap_path"], artifact_path),
        (row["manifest_path"], manifest_path),
    ):
        relative = expected.relative_to(root)
        if not catalog_path or Path(catalog_path).parts[-len(relative.parts) :] != relative.parts:
            raise ValueError("catalog file reference does not match the sealed episode")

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
        from rosclaw.storage.recording_index import build_chunk_index

        with _file_at(root, artifact_path) as handle:
            fact["asset"]["chunks_v1"] = build_chunk_index(handle, row["mcap_sha256"])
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--stage-only", action="store_true", help="Queue facts without connecting to SQL"
    )
    mode.add_argument(
        "--provision", action="store_true", help="Initialize the SQL schema as its owner"
    )
    parser.set_defaults(func=cmd_practice_recordings)

    lookup = subparsers.add_parser("practice-recording", help="Read one Practice recording fact")
    lookup.add_argument("fact_id")
    lookup.add_argument(
        "--verify-data-root", type=Path, help="Verify the corresponding local recording"
    )
    lookup.set_defaults(func=cmd_practice_recording)


def dispatch_practice_recordings_argv(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="rosclaw db")
    add_practice_recordings_parser(parser.add_subparsers(required=True))
    args = parser.parse_args(argv)
    return args.func(args)


def cmd_practice_recordings(args: argparse.Namespace) -> int:
    source = (args.data_root, args.practice_id, args.scope)
    stage = all(source)
    if (any(source) or args.stage_only or args.index_chunks) and not stage:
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
                )
                if stage
                else {}
            )
            if dsn:
                from rosclaw.memory.seekdb_client import SeekDBSQLStore

                store = SeekDBSQLStore(dsn, initialize_schema=True) if args.provision else SeekDBSQLStore(dsn)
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
