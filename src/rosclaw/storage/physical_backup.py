"""Portable snapshots of immutable physical facts and their sealed recordings."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, Protocol
from urllib.parse import urlsplit

from rosclaw.memory.seekdb_client import ROSCLAW_STRUCTURED_SCHEMAS
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.storage.outbox import _canonical_sha256
from rosclaw.storage.practice_recording_facts import (
    _file_at,
    _file_fingerprint,
    indexed_recording_path,
)

FACT_TABLES = ("daemon_receipt_facts", "practice_recording_facts")
_FORMAT = "rosclaw.physical-backup.v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MARKER = ".physical-snapshot.sha256"


class PhysicalFactStore(Protocol):
    def snapshot_physical_facts(self) -> dict[str, list[dict[str, Any]]]: ...

    def restore_physical_facts(
        self, rows: dict[str, list[dict[str, Any]]], prepare_assets: Callable[[], None]
    ) -> None: ...


def _validate_rows(rows: Any) -> None:
    if not isinstance(rows, dict) or rows.keys() != set(FACT_TABLES):
        raise ValueError("backup must contain exactly the physical fact tables")
    identities = {
        "daemon_receipt_facts": ("scope_id", "source_id", "source_sequence"),
        "practice_recording_facts": ("scope_id", "practice_id", "episode_id"),
    }
    for table, facts in rows.items():
        if not isinstance(facts, list):
            raise ValueError(f"invalid {table} snapshot")
        columns = ROSCLAW_STRUCTURED_SCHEMAS[table]["columns"]
        previous = ""
        for fact in facts:
            if not isinstance(fact, dict) or fact.keys() != columns.keys():
                raise ValueError(f"incomplete {table} fact")
            identity = {key: fact[key] for key in identities[table]}
            digest = _canonical_sha256(
                {key: value for key, value in fact.items() if key != "content_hash"}
            )
            fact_id = _canonical_sha256(identity)
            if fact["id"] != fact_id or fact["content_hash"] != digest or fact_id <= previous:
                raise ValueError(f"invalid, unordered or duplicate {table} fact")
            previous = fact_id
            if table == "daemon_receipt_facts":
                receipt = fact["receipt"]
                if not isinstance(receipt, dict) or any(
                    receipt.get(key) != fact[key]
                    for key in ("action_id", "body_id", "evidence_domain")
                ):
                    raise ValueError("receipt does not match its physical fact")
            elif fact["evidence_domain"] != "UNKNOWN":
                raise ValueError("invalid Practice recording evidence domain")


def _digest(value: Any) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError("expected a lowercase SHA-256 digest")
    return value


def _recording_links(root: Path, rows: dict) -> dict[str, tuple[str, int | None]]:
    layout = PracticeLayout(root)
    links: dict[str, tuple[str, int | None]] = {}
    for fact in rows["practice_recording_facts"]:
        asset = fact["asset"]
        if (
            not isinstance(asset, dict)
            or asset.keys() - {"chunks_v1"} != {"path", "sha256", "size_bytes", "media_type"}
            or type(asset["size_bytes"]) is not int
            or asset["size_bytes"] <= 0
            or asset["media_type"] != "application/mcap"
        ):
            raise ValueError("invalid physical recording asset reference")
        if "chunks_v1" in asset:
            from rosclaw.storage.recording_index import validate_chunk_index

            validate_chunk_index(asset)
        recording = indexed_recording_path(root, fact)
        manifest = layout.manifest_path(fact["practice_id"])
        for path, digest, size in (
            (recording, _digest(asset["sha256"]), asset["size_bytes"]),
            (manifest, _digest(fact["manifest_sha256"]), None),
        ):
            relative = path.relative_to(root).as_posix()
            if links.setdefault(relative, (digest, size)) != (digest, size):
                raise ValueError("physical facts disagree about the same asset")
    return links


def _private_file(path: Path) -> BinaryIO:
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")


def _write(path: Path, data: bytes) -> None:
    with _private_file(path) as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _copy_asset(root: Path, name: str, digest: str, size: int | None, target: Path) -> int:
    target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    checksum = hashlib.sha256()
    total = 0
    with _file_at(root, root / name) as source, _private_file(target) as output:
        while block := source.read(1024 * 1024):
            total += len(block)
            if size is not None and total > size:
                raise ValueError(f"asset digest or size mismatch: {name}")
            checksum.update(block)
            output.write(block)
        if checksum.hexdigest() != digest or (size is not None and total != size):
            raise ValueError(f"asset digest or size mismatch: {name}")
        output.flush()
        os.fsync(output.fileno())
    return total


def _new_root(path: Path) -> Path:
    path = path.expanduser().absolute()
    parent = path.parent.resolve(strict=True)
    if parent != path.parent or path.is_symlink():
        raise ValueError("snapshot destination paths must be unlinked")
    mode = parent.stat()
    if mode.st_uid != os.geteuid() or mode.st_mode & 0o022:
        raise ValueError("snapshot destination parent must be owned and protected from writes")
    return path


@contextmanager
def _private_stage(target: Path) -> Iterator[Path]:
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=f".{target.name}-") as staging:
        yield Path(staging)


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(stage: Path, target: Path) -> None:
    for directory, _, _ in os.walk(stage, topdown=False):
        _sync_directory(Path(directory))
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"snapshot destination exists: {target}")
    os.rename(stage, target)
    _sync_directory(target.parent)


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()


def _read(root: Path, name: str) -> bytes:
    with _file_at(root, root / name) as handle:
        return handle.read()


def _summary(manifest_sha256: str, rows: dict, inventory: dict) -> dict[str, Any]:
    return {
        "manifest_sha256": manifest_sha256,
        "tables": {table: len(rows[table]) for table in FACT_TABLES},
        "assets": len(inventory),
    }


def backup_physical_facts(
    store: PhysicalFactStore, data_root: Path, bundle: Path
) -> dict[str, Any]:
    root = data_root.expanduser().resolve(strict=True)
    target = _new_root(bundle)
    if target.is_relative_to(root) or target.exists():
        raise ValueError("backup requires an unused bundle path outside the Practice root")
    rows = store.snapshot_physical_facts()
    _validate_rows(rows)
    with _private_stage(target) as stage:
        (stage / "assets").mkdir(mode=0o700)
        inventory = {}
        for name, (digest, size) in _recording_links(root, rows).items():
            copied = _copy_asset(root, name, digest, size, stage / "assets" / name)
            inventory[name] = {"sha256": digest, "size_bytes": copied}
        facts = _json_bytes(rows)
        _write(stage / "facts.json", facts)
        manifest = _json_bytes(
            {
                "format": _FORMAT,
                "facts_sha256": hashlib.sha256(facts).hexdigest(),
                "assets": inventory,
            }
        )
        _write(stage / "manifest.json", manifest)
        _publish(stage, target)
    return _summary(hashlib.sha256(manifest).hexdigest(), rows, inventory)


def restore_physical_facts(
    store: PhysicalFactStore, bundle: Path, data_root: Path, *, manifest_sha256: str
) -> dict[str, Any]:
    expected_digest = _digest(manifest_sha256)
    root = bundle.expanduser().absolute()
    target = _new_root(data_root)
    if target.is_relative_to(root) or root.is_relative_to(target):
        raise ValueError("bundle and Practice destination must be separate paths")
    manifest_bytes = _read(root, "manifest.json")
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    if expected_digest != digest:
        raise ValueError("backup manifest digest mismatch")
    manifest = json.loads(manifest_bytes)
    if (
        not isinstance(manifest, dict)
        or manifest.keys() != {"format", "facts_sha256", "assets"}
        or manifest["format"] != _FORMAT
    ):
        raise ValueError("invalid physical backup manifest")
    facts = _read(root, "facts.json")
    if hashlib.sha256(facts).hexdigest() != manifest["facts_sha256"]:
        raise ValueError("facts digest or size mismatch")
    rows = json.loads(facts)
    _validate_rows(rows)
    links = _recording_links(root / "assets", rows)
    inventory = manifest["assets"]
    if not isinstance(inventory, dict) or inventory.keys() != links.keys():
        raise ValueError("physical backup asset inventory does not match the facts")
    for name, (link_digest, link_size) in links.items():
        asset = inventory[name]
        if (
            not isinstance(asset, dict)
            or asset.keys() != {"sha256", "size_bytes"}
            or asset["sha256"] != link_digest
            or type(asset["size_bytes"]) is not int
            or asset["size_bytes"] < 1
            or (link_size is not None and asset["size_bytes"] != link_size)
        ):
            raise ValueError("physical backup asset inventory does not match the facts")

    with _private_stage(target) as stage:
        for name, asset in inventory.items():
            _copy_asset(root, f"assets/{name}", asset["sha256"], asset["size_bytes"], stage / name)
        _write(stage / _MARKER, digest.encode("ascii"))

        def prepare_assets() -> None:
            try:
                mode = target.lstat()
            except FileNotFoundError:
                _publish(stage, target)
                return
            if (
                not stat.S_ISDIR(mode.st_mode)
                or mode.st_uid != os.geteuid()
                or stat.S_IMODE(mode.st_mode) != 0o700
            ):
                raise ValueError("existing Practice destination is outside the private restore")
            if _read(target, _MARKER) != digest.encode("ascii"):
                raise ValueError("existing Practice destination belongs to a different snapshot")

            for name, asset in inventory.items():
                if _file_fingerprint(target, target / name) != (
                    asset["sha256"],
                    asset["size_bytes"],
                ):
                    raise ValueError(f"restored asset digest or size mismatch: {name}")
            _sync_directory(target.parent)

        store.restore_physical_facts(rows, prepare_assets)
    return _summary(digest, rows, inventory)


def add_physical_backup_parsers(subparsers: Any) -> None:
    for name, description in (
        ("physical-backup", "Back up immutable physical facts and linked Practice recordings"),
        ("physical-restore", "Restore a verified physical backup into a provisioned empty SeekDB"),
    ):
        parser = subparsers.add_parser(name, help=description)
        parser.add_argument("--bundle", required=True, type=Path)
        parser.add_argument("--data-root", required=True, type=Path, help="Practice recording root")
        if name == "physical-restore":
            parser.add_argument(
                "--manifest-sha256",
                required=True,
                help="Verify the bundle against the digest from a separately trusted backup log",
            )
        parser.set_defaults(func=_command, operation=name)


def dispatch_physical_backup_argv(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="rosclaw db")
    add_physical_backup_parsers(parser.add_subparsers(required=True))
    args = parser.parse_args(argv)
    return args.func(args)


def _command(args: argparse.Namespace) -> int:
    from pymysql.err import MySQLError

    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    try:
        dsn = os.getenv("ROSCLAW_SEEKDB_URL", "")
        if not urlsplit(dsn).path.strip("/"):
            raise ValueError("ROSCLAW_SEEKDB_URL must explicitly name a SeekDB database")
        store = SeekDBSQLStore(dsn)
        try:
            if args.operation == "physical-backup":
                report = backup_physical_facts(store, args.data_root, args.bundle)
            else:
                report = restore_physical_facts(
                    store, args.bundle, args.data_root, manifest_sha256=args.manifest_sha256
                )
        finally:
            store.disconnect()
        print(json.dumps(report))
        return 0
    except (OSError, ValueError, RuntimeError, MySQLError) as exc:
        print(f"{args.operation} failed: {exc}", file=sys.stderr)
        return 1
