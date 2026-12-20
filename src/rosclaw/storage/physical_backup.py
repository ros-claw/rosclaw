"""Portable snapshots of immutable physical facts and their sealed recordings."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import stat
import sys
from collections.abc import Callable, Generator
from contextlib import closing
from pathlib import Path
from typing import Any, BinaryIO, Protocol
from urllib.parse import urlsplit

from rosclaw.memory.seekdb_client import ROSCLAW_STRUCTURED_SCHEMAS
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.storage.outbox import _canonical_sha256
from rosclaw.storage.practice_recording_facts import indexed_recording_path
from rosclaw.storage.snapshot_files import (
    _copy_asset,
    _file_at,
    _file_fingerprint,
    _json_bytes,
    _new_root,
    _private_file,
    _private_stage,
    _publish,
    _read,
    _sync_directory,
    _write,
)

FACT_TABLES = ("daemon_receipt_facts", "practice_recording_facts")
_FORMAT = "rosclaw.physical-backup.v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MARKER = ".physical-snapshot.sha256"


# Keep the v1 encoding stable while bounding each row and the asset inventory.
_ROW_LIMIT = 16 * 1024 * 1024
_MANIFEST_LIMIT = 32 * 1024 * 1024
FactRows = Generator[tuple[str, dict[str, Any]], None, None]


class PhysicalFactStore(Protocol):
    def iter_physical_facts(self) -> FactRows: ...

    def restore_physical_facts(
        self, rows: Callable[[], FactRows], verify_and_publish: Callable[[FactRows], None]
    ) -> None: ...


def _checked_facts(rows: FactRows) -> FactRows:
    identities = {
        "daemon_receipt_facts": ("scope_id", "source_id", "source_sequence"),
        "practice_recording_facts": ("scope_id", "practice_id", "episode_id"),
    }
    previous = ("", "")
    for table, fact in rows:
        if table not in FACT_TABLES or not isinstance(fact, dict):
            raise ValueError("invalid physical fact table or row")
        if fact.keys() != ROSCLAW_STRUCTURED_SCHEMAS[table]["columns"].keys():
            raise ValueError(f"incomplete {table} fact")
        identity = {key: fact[key] for key in identities[table]}
        digest = _canonical_sha256({k: v for k, v in fact.items() if k != "content_hash"})
        fact_id = _canonical_sha256(identity)
        if fact["id"] != fact_id or fact["content_hash"] != digest or (table, fact_id) <= previous:
            raise ValueError(f"invalid, unordered or duplicate {table} fact")
        previous = (table, fact_id)
        if table == "daemon_receipt_facts":
            receipt = fact["receipt"]
            if not isinstance(receipt, dict) or any(
                receipt.get(key) != fact[key] for key in ("action_id", "body_id", "evidence_domain")
            ):
                raise ValueError("receipt does not match its physical fact")
        elif fact["evidence_domain"] != "UNKNOWN":
            raise ValueError("invalid Practice recording evidence domain")
        yield table, fact


def _read_facts(root: Path, expected: str) -> FactRows:
    """Decode one v1 row at a time. Recheck the file on every pass, including SQL readback."""
    decoder = json.JSONDecoder()
    digest = hashlib.sha256()
    with io.TextIOWrapper(_file_at(root, root / "facts.json"), encoding="utf8", newline="") as data:
        buffer = ""

        def more() -> bool:
            nonlocal buffer
            chunk = data.read(max(65536, len(buffer)))
            digest.update(chunk.encode())
            buffer += chunk
            return bool(chunk)

        def take(token: str) -> bool:
            nonlocal buffer
            if len(buffer) < len(token):
                more()
            if not buffer.startswith(token):
                return False
            buffer = buffer[len(token) :]
            return True

        for table, prefix in zip(FACT_TABLES, ("{", ","), strict=True):
            if not take(prefix + '"' + table + '":['):
                raise ValueError("invalid physical fact table header")
            if take("]"):
                continue
            while True:
                while True:
                    try:
                        row, end = decoder.raw_decode(buffer)
                        break
                    except json.JSONDecodeError:
                        if len(buffer) >= _ROW_LIMIT or not more():
                            raise ValueError("invalid or oversized physical fact") from None
                if end > _ROW_LIMIT:
                    raise ValueError("oversized physical fact")
                buffer = buffer[end:]
                yield table, row
                if take("]"):
                    break
                if not take(","):
                    raise ValueError("invalid physical fact delimiter")
        if not take("}") or buffer or more() or digest.hexdigest() != expected:
            raise ValueError("facts digest or size mismatch")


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


def _inventory(
    root: Path, rows: FactRows, output: BinaryIO | None = None
) -> tuple[dict, dict, str]:
    """Fingerprint the exact v1 stream on export and on transactional SQL readback."""
    checksum = hashlib.sha256()

    def emit(data: bytes) -> None:
        checksum.update(data)
        if output is not None:
            output.write(data)

    counts = dict.fromkeys(FACT_TABLES, 0)
    links: dict[str, tuple[str, int | None]] = {}
    stream = _checked_facts(rows)
    item = next(stream, None)
    for table, prefix in zip(FACT_TABLES, (b"{", b","), strict=True):
        emit(prefix + _json_bytes(table) + b":[")
        while item is not None and item[0] == table:
            fact = item[1]
            encoded = _json_bytes(fact)
            if len(encoded) > _ROW_LIMIT:
                raise ValueError("physical fact exceeds backup row budget")
            if counts[table]:
                emit(b",")
            emit(encoded)
            counts[table] += 1
            if table == "practice_recording_facts":
                for path, ref in _recording_links(root, {table: [fact]}).items():
                    if links.setdefault(path, ref) != ref:
                        raise ValueError("physical facts disagree about the same asset")
                    if len(links) > 100_000:
                        raise ValueError("physical asset inventory exceeds backup budget")
            item = next(stream, None)
        emit(b"]")
    emit(b"}")
    return counts, links, checksum.hexdigest()


def backup_physical_facts(
    store: PhysicalFactStore, data_root: Path, bundle: Path
) -> dict[str, Any]:
    root = data_root.expanduser().resolve(strict=True)
    target = _new_root(bundle)
    if target.is_relative_to(root) or target.exists():
        raise ValueError("backup requires an unused bundle path outside the Practice root")
    with _private_stage(target) as stage:
        (stage / "assets").mkdir(mode=0o700)
        inventory = {}
        with (
            _private_file(stage / "facts.json") as output,
            closing(store.iter_physical_facts()) as rows,
        ):
            counts, links, facts_digest = _inventory(root, rows, output)
            output.flush()
            os.fsync(output.fileno())
        for name, (digest, size) in links.items():
            copied = _copy_asset(root, name, digest, size, stage / "assets" / name)
            inventory[name] = {"sha256": digest, "size_bytes": copied}
        manifest = _json_bytes(
            {
                "format": _FORMAT,
                "facts_sha256": facts_digest,
                "assets": inventory,
            }
        )
        if len(manifest) > _MANIFEST_LIMIT:
            raise ValueError("physical asset manifest exceeds backup budget")
        _write(stage / "manifest.json", manifest)
        _publish(stage, target)
    return {
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "tables": counts,
        "assets": len(inventory),
    }


def restore_physical_facts(
    store: PhysicalFactStore, bundle: Path, data_root: Path, *, manifest_sha256: str
) -> dict[str, Any]:
    expected_digest = _digest(manifest_sha256)
    root = bundle.expanduser().absolute()
    target = _new_root(data_root)
    if target.is_relative_to(root) or root.is_relative_to(target):
        raise ValueError("bundle and Practice destination must be separate paths")
    manifest_bytes = _read(root, "manifest.json", limit=_MANIFEST_LIMIT)
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    if expected_digest != digest:
        raise ValueError("backup manifest digest mismatch")
    manifest = json.loads(manifest_bytes)
    if (
        not isinstance(manifest, dict)
        or manifest.keys() != {"format", "facts_sha256", "assets"}
        or manifest["format"] != _FORMAT
        or _json_bytes(manifest) != manifest_bytes
    ):
        raise ValueError("invalid physical backup manifest")
    facts_digest = _digest(manifest["facts_sha256"])
    if _file_fingerprint(root, root / "facts.json")[0] != facts_digest:
        raise ValueError("facts digest or size mismatch")

    def rows() -> FactRows:
        return _read_facts(root, facts_digest)

    with closing(rows()) as source:
        counts, links, canonical = _inventory(root / "assets", source)
    if canonical != facts_digest:
        raise ValueError("noncanonical physical facts")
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

        def verify_and_publish(actual: FactRows) -> None:
            if _inventory(root / "assets", actual)[2] != facts_digest:
                raise ValueError("destination physical fact tables contain different data")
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
            if _read(target, _MARKER, limit=64) != digest.encode("ascii"):
                raise ValueError("existing Practice destination belongs to a different snapshot")

            # A replay must never adopt another recording, link or local index
            # that appeared in the published tree after a lost SQL response.
            expected = {target / _MARKER}
            for name in inventory:
                path = target / name
                while path != target:
                    expected.add(path)
                    path = path.parent
            for entry in target.rglob("*"):
                if entry.is_symlink() or entry not in expected:
                    raise ValueError("unexpected entry in existing Practice destination")
            for name, asset in inventory.items():
                if _file_fingerprint(target, target / name) != (
                    asset["sha256"],
                    asset["size_bytes"],
                ):
                    raise ValueError(f"restored asset digest or size mismatch: {name}")
            _sync_directory(target.parent)

        store.restore_physical_facts(rows, verify_and_publish)
    return {"manifest_sha256": digest, "tables": counts, "assets": len(inventory)}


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
    except MySQLError as exc:
        code = exc.args[0] if exc.args and type(exc.args[0]) is int else "unknown"
        print(f"{args.operation} failed: SeekDB error {code}", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"{args.operation} failed: {exc}", file=sys.stderr)
        return 1
