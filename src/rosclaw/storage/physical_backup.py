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
from collections.abc import Callable, Generator, Iterator
from contextlib import closing
from pathlib import Path
from typing import Any, BinaryIO, Protocol

from rosclaw.memory.models import PRACTICE_SOURCE
from rosclaw.memory.seekdb_client import FACT_TABLES, SeekDBSQLStore, validate_physical_fact
from rosclaw.practice.storage.layout import PracticeLayout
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
    _token,
    _write,
)

_FORMAT = "rosclaw.physical-backup.v1"
_WITH_DOMAIN = "rosclaw.physical-backup.v2"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MARKER = ".physical-snapshot.sha256"


# Keep the v1 encoding stable while bounding each row and the asset inventory.
_ROW_LIMIT = 16 * 1024 * 1024
_MANIFEST_LIMIT = 32 * 1024 * 1024
_ASSET_LIMIT = 100_000
FactRows = Generator[tuple[str, dict[str, Any]], None, None]
Links = dict[str, tuple[str | None, int | None]]


class PhysicalFactStore(Protocol):
    def iter_physical_facts(self) -> FactRows: ...

    def restore_physical_facts(
        self, rows: Callable[[], FactRows], verify_and_publish: Callable[[FactRows], None]
    ) -> None: ...


def _checked_facts(rows: FactRows) -> FactRows:
    previous = ("", "")
    for table, fact in rows:
        validate_physical_fact(table, fact)
        if (table, fact["id"]) <= previous:
            raise ValueError(f"unordered or duplicate {table} fact")
        previous = (table, fact["id"])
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
                    if len(links) > _ASSET_LIMIT:
                        raise ValueError("physical asset inventory exceeds backup budget")
            item = next(stream, None)
        emit(b"]")
    emit(b"}")
    return counts, links, checksum.hexdigest()


def _references(table: str, row: dict) -> Iterator[tuple[str, str | None, int | None]]:
    """Only typed URI columns can name files. Never search free-form text for paths."""
    if table in {"memory_items", "execution_receipts"}:
        raw = row["artifact_refs"]
        if raw is not None:
            refs = json.loads(raw)
            if not isinstance(refs, list):
                raise ValueError("invalid artifact reference list")
            for uri in refs:
                if not isinstance(uri, str):
                    raise ValueError("invalid artifact reference")
                yield uri, None, None
    elif table == "artifacts":
        meta = row["metadata"]
        digest = None
        if row["uri"].startswith("artifact://") and meta and meta.lstrip().startswith("{"):
            digest = json.loads(meta).get("sha256")
        yield row["uri"], digest, row["size_bytes"]
    elif row["artifact_uri"]:
        # A practice URN namespaces local event IDs. It is not an external asset.
        if (
            table == "memory_evidence"
            and row.get("evidence_type") == "practice_event"
            and row["artifact_uri"].startswith(PRACTICE_SOURCE)
            and _SHA256.fullmatch(row["artifact_uri"][len(PRACTICE_SOURCE):])
        ):
            return
        yield row["artifact_uri"], row.get("sha256"), None


def _domain_links(directory: Path, domain: dict, links: Links) -> int:
    from rosclaw.storage.migrate import _read_rows

    external = 0
    for table in ("artifacts", "memory_evidence", "episodes", "memory_items", "execution_receipts"):
        for row in _read_rows(directory, table, domain["tables"][table]):
            for uri, digest, size in _references(table, row):
                if not uri.startswith("artifact://"):
                    external += 1
                    continue
                name = uri.removeprefix("artifact://")
                parts = name.split("/")
                if len(parts) > 32 or len(name) > 2048:
                    raise ValueError("artifact path exceeds backup budget")
                for part in parts:
                    _token(part, "artifact path component")
                path = f"artifacts/{name}"
                old_digest, old_size = links.get(path, (None, None))
                if _SHA256.fullmatch(name):
                    old_digest = name
                if digest is not None and old_digest not in (None, _digest(digest)):
                    raise ValueError("conflicting artifact digests")
                if size is not None and (
                    type(size) is not int or size < 1 or old_size not in (None, size)
                ):
                    raise ValueError("invalid or conflicting artifact size")
                links[path] = digest or old_digest, size or old_size
                if len(links) > _ASSET_LIMIT:
                    raise ValueError("physical asset inventory exceeds backup budget")
    return external


def _export(
    store: PhysicalFactStore, root: Path, stage: Path, output: BinaryIO, include_domain: bool
) -> tuple[dict, dict, str, dict | None]:
    if not include_domain:
        with closing(store.iter_physical_facts()) as rows:
            return (*_inventory(root, rows, output), None)
    if not isinstance(store, SeekDBSQLStore):
        raise ValueError("combined backup requires SeekDB SQL")
    from rosclaw.storage.migrate import StoreMigrator

    with store.read_snapshot() as conn:
        domain = StoreMigrator(store)._dump(stage / "domain", conn, separate_facts=True)
        with closing(store._physical_fact_rows(conn)) as rows:
            return (*_inventory(root, rows, output), domain)


def _report(
    digest: str, counts: dict, inventory: dict, domain: dict | None, external: int
) -> dict[str, Any]:
    report: dict[str, Any] = {"manifest_sha256": digest, "tables": counts, "assets": len(inventory)}
    if domain is not None:
        report["domain_tables"] = {k: v["rows"] for k, v in domain["tables"].items()}
        report["external_references"] = external
    return report


def backup_physical_facts(
    store: PhysicalFactStore,
    data_root: Path,
    bundle: Path,
    *,
    include_domain: bool = False,
    artifact_root: Path | None = None,
) -> dict[str, Any]:
    root = data_root.expanduser().resolve(strict=True)
    target = _new_root(bundle)
    if target.is_relative_to(root) or target.exists():
        raise ValueError("backup requires an unused bundle path outside the Practice root")
    if artifact_root is not None:
        if not include_domain:
            raise ValueError("--artifact-root requires --include-domain")
        artifact_root = artifact_root.expanduser().absolute()
        if (
            artifact_root.resolve(strict=True) != artifact_root
            or not artifact_root.is_dir()
            or target.is_relative_to(artifact_root)
        ):
            raise ValueError("use a dedicated unlinked artifact root outside the bundle")
    with _private_stage(target) as stage:
        (stage / "assets").mkdir(mode=0o700)
        inventory = {}
        with _private_file(stage / "facts.json") as output:
            counts, links, facts_digest, domain = _export(
                store, root, stage, output, include_domain
            )
            output.flush()
            os.fsync(output.fileno())
        external = _domain_links(stage / "domain", domain, links) if domain else 0
        for name, (digest, size) in links.items():
            source, relative = root, name
            if name.startswith("artifacts/"):
                if artifact_root is None:
                    raise ValueError("local artifact references require --artifact-root")
                source, relative = artifact_root, name.removeprefix("artifacts/")
                if digest is None:
                    digest, _ = _file_fingerprint(source, source / relative)
            if digest is None:
                raise ValueError("missing asset digest")
            copied = _copy_asset(source, relative, digest, size, stage / "assets" / name)
            if not copied:
                raise ValueError("empty physical asset")
            inventory[name] = {"sha256": digest, "size_bytes": copied}
        header = {"format": _FORMAT, "facts_sha256": facts_digest, "assets": inventory}
        if domain is not None:
            from rosclaw.storage.migrate import manifest_digest

            header.update(format=_WITH_DOMAIN, domain_sha256=manifest_digest(domain))
        manifest = _json_bytes(header)
        if len(manifest) > _MANIFEST_LIMIT:
            raise ValueError("physical asset manifest exceeds backup budget")
        _write(stage / "manifest.json", manifest)
        _publish(stage, target)
    return _report(hashlib.sha256(manifest).hexdigest(), counts, inventory, domain, external)


def _inspect_bundle(
    root: Path, expected_digest: str
) -> tuple[dict[str, Any], dict, dict | None, str]:
    """Validate the manifest, streamed facts, domain and expected asset metadata."""
    manifest_bytes = _read(root, "manifest.json", limit=_MANIFEST_LIMIT)
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    if expected_digest != digest:
        raise ValueError("backup manifest digest mismatch")
    manifest = json.loads(manifest_bytes)
    combined = isinstance(manifest, dict) and manifest.get("format") == _WITH_DOMAIN
    fields = {"format", "facts_sha256", "assets"}
    if combined:
        fields.add("domain_sha256")
    if (
        not isinstance(manifest, dict)
        or manifest.keys() != fields
        or manifest["format"] not in (_FORMAT, _WITH_DOMAIN)
        or _json_bytes(manifest) != manifest_bytes
    ):
        raise ValueError("invalid physical backup manifest")
    domain = None
    if combined:
        from rosclaw.storage.migrate import _verify

        domain = _verify(root / "domain", _digest(manifest["domain_sha256"]))
        if domain["kind"] != "domain" or domain["excluded"]:
            raise ValueError("combined backup requires the complete domain")
    facts_digest = _digest(manifest["facts_sha256"])
    if _file_fingerprint(root, root / "facts.json")[0] != facts_digest:
        raise ValueError("facts digest or size mismatch")

    with closing(_read_facts(root, facts_digest)) as source:
        counts, links, canonical = _inventory(root / "assets", source)
    if canonical != facts_digest:
        raise ValueError("noncanonical physical facts")
    external = _domain_links(root / "domain", domain, links) if domain else 0
    inventory = manifest["assets"]
    if not isinstance(inventory, dict) or inventory.keys() != links.keys():
        raise ValueError("physical backup asset inventory does not match the facts")
    for name, (link_digest, link_size) in links.items():
        asset = inventory[name]
        if (
            not isinstance(asset, dict)
            or asset.keys() != {"sha256", "size_bytes"}
            or (link_digest is not None and asset["sha256"] != link_digest)
            or type(asset["size_bytes"]) is not int
            or asset["size_bytes"] < 1
            or (link_size is not None and asset["size_bytes"] != link_size)
        ):
            raise ValueError("physical backup asset inventory does not match the facts")
        _digest(asset["sha256"])

    return _report(digest, counts, inventory, domain, external), inventory, domain, facts_digest


def verify_physical_backup(bundle: Path, *, manifest_sha256: str) -> dict[str, Any]:
    """Read every referenced file without opening SQL or creating a destination."""
    root = bundle.expanduser().absolute()
    report, inventory, _, _ = _inspect_bundle(root, _digest(manifest_sha256))
    for name, asset in inventory.items():
        if _file_fingerprint(root, root / "assets" / name) != (
            asset["sha256"],
            asset["size_bytes"],
        ):
            raise ValueError(f"backup asset digest or size mismatch: {name}")
    return report


def restore_physical_facts(
    store: PhysicalFactStore, bundle: Path, data_root: Path, *, manifest_sha256: str
) -> dict[str, Any]:
    digest = _digest(manifest_sha256)
    root = bundle.expanduser().absolute()
    target = _new_root(data_root)
    if target.is_relative_to(root) or root.is_relative_to(target):
        raise ValueError("bundle and Practice destination must be separate paths")
    report, inventory, domain, facts_digest = _inspect_bundle(root, digest)

    def rows() -> FactRows:
        return _read_facts(root, facts_digest)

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
                mode = target.lstat()
            if (
                not stat.S_ISDIR(mode.st_mode)
                or mode.st_uid != os.geteuid()
                or stat.S_IMODE(mode.st_mode) != 0o700
            ):
                raise ValueError("existing Practice destination is outside the private restore")
            if _read(target, _MARKER, limit=64) != digest.encode("ascii"):
                raise ValueError("existing Practice destination belongs to a different snapshot")

            # Check the published names on first restore as well as on replay.
            # The staging copy alone cannot attest what the SQL rows will reference.
            expected = {target / _MARKER}
            for name in inventory:
                path = target / name
                while path != target:
                    expected.add(path)
                    path = path.parent
            for entry in target.rglob("*"):
                info = entry.lstat()
                if stat.S_ISLNK(info.st_mode) or entry not in expected:
                    raise ValueError("unexpected entry in existing Practice destination")
                permissions = 0o700 if stat.S_ISDIR(info.st_mode) else 0o600
                if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != permissions:
                    raise ValueError("non-private entry in existing Practice destination")
            for name, asset in inventory.items():
                if _file_fingerprint(target, target / name) != (
                    asset["sha256"],
                    asset["size_bytes"],
                ):
                    raise ValueError(f"restored asset digest or size mismatch: {name}")
            _sync_directory(target.parent)

        if domain is None:
            store.restore_physical_facts(rows, verify_and_publish)
        else:
            if not isinstance(store, SeekDBSQLStore):
                raise ValueError("combined restore requires SeekDB SQL")
            from rosclaw.storage.migrate import StoreMigrator

            migrator = StoreMigrator(store)

            def restore_domain(conn: Any, cursor: Any, empty: bool) -> None:
                migrator._tables(conn, separate_facts=True)
                migrator._restore(root / "domain", domain, conn, cursor, empty)

            store.restore_physical_facts(rows, verify_and_publish, restore_domain=restore_domain)
    return report


def add_physical_backup_parsers(subparsers: Any) -> None:
    for name, description in (
        ("physical-backup", "Back up immutable physical facts and linked Practice recordings"),
        ("physical-verify", "Verify a physical backup offline against a trusted manifest digest"),
        ("physical-restore", "Restore a verified physical backup into a provisioned empty SeekDB"),
    ):
        parser = subparsers.add_parser(name, help=description)
        parser.add_argument("--bundle", required=True, type=Path)
        if name != "physical-verify":
            parser.add_argument(
                "--data-root", required=True, type=Path, help="Practice recording root"
            )
        if name != "physical-backup":
            parser.add_argument(
                "--manifest-sha256",
                required=True,
                help="Verify the bundle against the digest from a separately trusted backup log",
            )
        else:
            parser.add_argument(
                "--artifact-root",
                type=Path,
                help="Frozen directory containing local artifact:// files",
            )
            parser.add_argument(
                "--include-domain",
                action="store_true",
                help="Include all mutable ROSClaw domain tables in the same SeekDB snapshot",
            )
        parser.set_defaults(func=_command, operation=name)


def _command(args: argparse.Namespace) -> int:
    from pymysql.err import MySQLError

    try:
        if args.operation == "physical-verify":
            print(
                json.dumps(
                    verify_physical_backup(args.bundle, manifest_sha256=args.manifest_sha256)
                )
            )
            return 0
        store = SeekDBSQLStore(os.getenv("ROSCLAW_SEEKDB_URL", ""))
        try:
            if args.operation == "physical-backup":
                report = backup_physical_facts(
                    store,
                    args.data_root,
                    args.bundle,
                    include_domain=args.include_domain,
                    artifact_root=args.artifact_root,
                )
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
