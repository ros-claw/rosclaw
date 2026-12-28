"""Offline migration of domain rows. Sealed facts travel with their recording assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from collections.abc import Generator, Iterator
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from typing import Any, BinaryIO

from rosclaw.memory.seekdb_client import (
    DOMAIN_COLUMNS,
    FACT_TABLES,
    V4_DOMAIN_ADDITIONS,
    V5_DOMAIN_ADDITIONS,
    InMemoryStructuredStore,
    RestoreBusyError,
    SeekDBSQLStore,
)
from rosclaw.storage.legacy_archive import LegacyArchive
from rosclaw.storage.snapshot_files import (
    _file_at,
    _new_root,
    _private_file,
    _private_stage,
    _publish,
    _read,
    _write,
)

MANIFEST = "manifest.json"
_V2 = "rosclaw.store.dump.v2"
_V3 = "rosclaw.store.dump.v3"
_V4 = "rosclaw.store.dump.v4"
_FORMAT = "rosclaw.store.dump.v5"
_ROW_LIMIT = 16 * 1024 * 1024
_HASH = re.compile("[0-9a-f]{64}")
_PREVIOUS_DOMAIN = DOMAIN_COLUMNS.keys() - {"forgotten_experience_sources"}
_OLD_SQL = _PREVIOUS_DOMAIN - {"body_events"}


def _encode(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def manifest_digest(manifest: dict[str, Any]) -> str:
    return hashlib.sha256(_encode(manifest)).hexdigest()


def _columns(table: str, native: bool, version: str = _FORMAT) -> list[str]:
    # Collection metadata varies by row. Only the key is mandatory.
    if native:
        return ["id"]
    columns = set(DOMAIN_COLUMNS[table])
    if version in (_V2, _V3):
        columns -= V4_DOMAIN_ADDITIONS.get(table, set())
    if version in (_V2, _V3, _V4):
        columns -= V5_DOMAIN_ADDITIONS.get(table, set())
    return sorted(columns)


def _check_manifest(manifest: dict) -> None:
    if (
        not isinstance(manifest, dict)
        or manifest.keys() != {"format", "created_at_ns", "kind", "tables", "excluded"}
        or manifest["format"] not in (_FORMAT, _V2, _V3, _V4)
        or type(manifest["created_at_ns"]) is not int
        or not isinstance(manifest["excluded"], list)
        or not all(isinstance(k, str) for k in manifest["excluded"])
        or manifest["kind"] not in ("domain", "legacy", "sql-1.3", "collections")
        or not isinstance(manifest["tables"], dict)
        or not manifest["tables"]
        or not manifest["tables"].keys() <= DOMAIN_COLUMNS.keys()
        or (manifest["kind"] == "domain" and manifest["tables"].keys() != (
            _PREVIOUS_DOMAIN if manifest["format"] == _V2 else DOMAIN_COLUMNS.keys()
        ))
        or (manifest["kind"] == "sql-1.3" and manifest["tables"].keys() != _OLD_SQL)
    ):
        raise ValueError("invalid domain migration manifest")
    for table, spec in manifest["tables"].items():
        if (
            not isinstance(spec, dict)
            or spec.keys() != {"rows", "checksum", "columns"}
            or type(spec["rows"]) is not int
            or spec["rows"] < 0
            or not isinstance(spec["checksum"], str)
            or not _HASH.fullmatch(spec["checksum"])
            or spec["columns"] != _columns(table, manifest["kind"] == "collections", manifest["format"])
        ):
            raise ValueError("invalid migration table inventory")


def _inventory(
    table: str,
    rows: Iterator[dict],
    *,
    output: BinaryIO | None = None,
    native: bool = False,
    version: str = _FORMAT,
    compare_current: bool = False,
) -> dict:
    """Digest exact ordered rows, including benchmark scores and revision metadata."""
    count = 0
    previous = ""
    checksum = hashlib.sha256()
    columns = _columns(table, native, version)
    # Preserve the exact archive layout. The target may have gained columns
    # since then, but even one non-null value must defeat legacy parity.
    added = set(DOMAIN_COLUMNS[table]) - set(columns) if compare_current and not native else set()
    changed = False
    for row in rows:
        key = row.get("id")
        if not isinstance(key, str) or key <= previous:
            raise ValueError(f"missing, unordered or duplicate ID in {table}")
        previous = key
        # Compare only legacy fields when restoring an older dump, and
        # reject a destination that has acquired any provenance since then.
        if added:
            if any(row[field] is not None for field in added):
                changed = True
            row = {key: row[key] for key in columns}
        if not native and sorted(row) != columns:
            raise ValueError(f"inconsistent columns in {table}")
        data = _encode(row) + b"\n"
        if len(data) > _ROW_LIMIT:
            raise ValueError("migration row exceeds size budget")
        if output is not None:
            output.write(data)
        checksum.update(data)
        count += 1
    return {
        "rows": count,
        "checksum": None if changed else checksum.hexdigest(),
        "columns": columns,
    }


def _read_rows(root: Path, table: str, spec: dict) -> Generator[dict, None, None]:
    checksum = hashlib.sha256()
    previous = ""
    with _file_at(root, root / f"{table}.jsonl") as data:
        for _ in range(spec["rows"]):
            line = data.readline(_ROW_LIMIT + 1)
            if not line or len(line) > _ROW_LIMIT:
                raise ValueError("missing or oversized migration row")
            row = json.loads(line)
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("id"), str)
                or row["id"] <= previous
                or _encode(row) + b"\n" != line
            ):
                raise ValueError(f"invalid migration row in {table}")
            previous = row["id"]
            checksum.update(line)
            yield row
        if data.read(1) or checksum.hexdigest() != spec["checksum"]:
            raise ValueError("migration content mismatch")


def _verify(root: Path, expected: str) -> dict:
    encoded = _read(root, MANIFEST, limit=1048576)
    if hashlib.sha256(encoded).hexdigest() != expected:
        raise ValueError("migration manifest digest mismatch")
    manifest = json.loads(encoded)
    _check_manifest(manifest)
    tables = manifest["tables"]
    if _encode(manifest) != encoded or set(root.iterdir()) != (
        {root / MANIFEST} | {root / f"{table}.jsonl" for table in tables}
    ):
        raise ValueError("invalid migration directory")
    for table, spec in tables.items():
        with closing(_read_rows(root, table, spec)) as rows:
            if _inventory(
                table, rows, native=manifest["kind"] == "collections", version=manifest["format"]
            ) != spec:
                raise ValueError(f"migration inventory mismatch in {table}")
    return manifest


class StoreMigrator:
    """Dump from a fixed read snapshot and reconcile an offline destination."""

    def __init__(self, store: Any):
        self._store = store
        self._native = callable(getattr(store, "list_collections", None))

    @contextmanager
    def _snapshot(self) -> Iterator[Any]:
        if isinstance(self._store, SeekDBSQLStore):
            with self._store.read_snapshot() as connection:
                yield connection
        else:
            yield None

    def _rows(self, table: str, connection: Any, *, legacy_sql: bool = False) -> Generator[dict, None, None]:
        store = self._store
        if isinstance(store, SeekDBSQLStore):
            yield from store.snapshot_rows(connection, table, legacy_sql=legacy_sql)
            return
        if isinstance(store, LegacyArchive):
            # Bind every destination column explicitly. Keep absent historical
            # attributes unknown and apply the two documented 037/039 backfills.
            defaults: dict[str, Any] = dict.fromkeys(DOMAIN_COLUMNS[table])
            if table == "artifacts":
                defaults.update(revision=1, producer="model:tool")
            for raw in store.snapshot_rows(table):
                yield defaults | raw
            return
        if self._native:
            yield from store.snapshot_rows(table)
            return
        if not isinstance(store, InMemoryStructuredStore):
            raise ValueError("unsupported migration source")
        size = store.count(table)
        rows = store.query(table, order_by="id", limit=size)
        if len(rows) != size:
            raise ValueError(f"incomplete export of {table}")
        for row in rows:
            yield dict.fromkeys(DOMAIN_COLUMNS[table]) | row

    def _tables(
        self, connection: Any, *, separate_facts: bool = False, legacy_sql: bool = False
    ) -> tuple[str, list[str], list[str]]:
        store = self._store
        if legacy_sql and not isinstance(store, SeekDBSQLStore):
            raise ValueError("the ROSClaw 1.3 SQL profile needs a SeekDB source")
        if self._native:
            names = set(store.list_collections())
            if names - DOMAIN_COLUMNS.keys():
                raise ValueError(
                    "export only legacy domain collections, rebuild current indexes from SQL"
                )
            return "collections", sorted(names), []
        if isinstance(store, LegacyArchive):
            names = set(store.list_tables())
            if names.intersection(FACT_TABLES):
                raise ValueError("sealed facts require a physical backup")
            if names.isdisjoint(DOMAIN_COLUMNS):
                raise ValueError("no recognized legacy domain tables")
            return (
                "legacy",
                sorted(names & DOMAIN_COLUMNS.keys()),
                sorted(names - DOMAIN_COLUMNS.keys()),
            )
        if isinstance(store, SeekDBSQLStore):
            from rosclaw.storage.migrations import MigrationRunner

            pending = MigrationRunner().pending(connection, "mysql")
            if legacy_sql:
                with connection.cursor() as cursor:
                    cursor.execute("SHOW TABLES")
                    present = {next(iter(row.values())) for row in cursor.fetchall()}
                expected = _OLD_SQL | {"schema_migrations"}
                if pending != ["041", "042"] or present != expected:
                    raise ValueError("unexpected ROSClaw 1.3 domain schema")
                return "sql-1.3", sorted(_OLD_SQL), []
            if pending:
                raise ValueError("incomplete domain schema")
            if not separate_facts:
                with connection.cursor() as cursor:
                    if not store.snapshot_empty(cursor, FACT_TABLES):
                        raise ValueError("sealed facts require a physical backup")
        elif any(store.count(t) for t in FACT_TABLES):
            raise ValueError("sealed facts require a physical backup")
        return "domain", sorted(DOMAIN_COLUMNS), []

    def dump(self, out_dir: str | Path, *, legacy_sql: bool = False) -> dict:
        with self._snapshot() as conn:
            return self._dump(Path(out_dir), conn, legacy_sql=legacy_sql)

    def _dump(
        self, directory: Path, conn: Any, *, separate_facts: bool = False, legacy_sql: bool = False
    ) -> dict:
        target = _new_root(directory)
        if target.exists():
            raise FileExistsError("use a new migration directory")
        kind, tables, excluded = self._tables(
            conn, separate_facts=separate_facts, legacy_sql=legacy_sql
        )
        manifest: dict = {
            "format": _FORMAT,
            "created_at_ns": time.time_ns(),
            "kind": kind,
            "tables": {},
            "excluded": excluded,
        }
        with _private_stage(target) as stage:
            for table in tables:
                with (
                    _private_file(stage / f"{table}.jsonl") as out,
                    closing(self._rows(table, conn, legacy_sql=legacy_sql)) as rows,
                ):
                    manifest["tables"][table] = _inventory(
                        table, rows, output=out, native=self._native
                    )
                    out.flush()
                    os.fsync(out.fileno())
            _check_manifest(manifest)
            encoded = _encode(manifest)
            if len(encoded) > 1048576:
                raise ValueError("migration manifest exceeds size budget")
            _write(stage / MANIFEST, encoded)
            _publish(stage, target)
        return manifest

    def _parity(self, manifest: dict, conn: Any) -> dict:
        tables = manifest["tables"]
        report: dict = {"ok": True, "tables": {}}
        if self._native and set(self._store.list_collections()) != set(tables):
            return {"ok": False, "tables": {}}
        for table in sorted(tables if self._native else DOMAIN_COLUMNS):
            want = tables.get(table)
            with closing(self._rows(table, conn)) as rows:
                if want is None:
                    if next(rows, None) is not None:
                        report["ok"] = False
                    continue
                actual = _inventory(
                    table, rows, native=self._native, version=manifest["format"], compare_current=True
                )
            ok = actual == want
            report["tables"][table] = {
                "rows_want": want["rows"],
                "rows_got": actual["rows"],
                "checksum_match": actual["checksum"] == want["checksum"],
                "ok": ok,
            }
            report["ok"] &= ok
        return report

    @classmethod
    def parity(cls, source_manifest: dict, target: Any) -> dict:
        try:
            _check_manifest(source_manifest)
        except ValueError:
            return {"ok": False, "tables": {}}
        reader = cls(target)
        with reader._snapshot() as conn:
            reader._tables(conn)
            return reader._parity(source_manifest, conn)

    def restore(self, dump_dir: str | Path, *, manifest_sha256: str) -> dict[str, int]:
        root = Path(dump_dir).expanduser().absolute()
        return self._restore_verified(root, _verify(root, manifest_sha256))

    def _restore_verified(self, root: Path, manifest: dict) -> dict[str, int]:
        store = self._store
        if self._native != (manifest["kind"] == "collections"):
            raise ValueError("migration source and destination use different storage formats")
        if isinstance(store, SeekDBSQLStore):
            with store._physical_restore_connection() as (conn, cursor):
                self._tables(conn)
                empty = store.snapshot_empty(cursor, tuple(DOMAIN_COLUMNS))
                self._restore(root, manifest, conn, cursor, empty)
                conn.commit()
        elif self._native or isinstance(store, InMemoryStructuredStore):
            with nullcontext() if self._native else store.row_transaction():
                self._tables(None)
                self._restore(root, manifest, None, None)
        else:
            raise ValueError("migration destination must be writable")
        return {k: v["rows"] for k, v in manifest["tables"].items()}

    def _restore(
        self, root: Path, manifest: dict, conn: Any, cursor: Any, empty: bool | None = None
    ) -> None:
        if empty is None:
            empty = (
                not self._store.list_collections()
                if self._native
                else not any(self._store.count(t) for t in DOMAIN_COLUMNS)
            )
        if empty:
            for table, spec in manifest["tables"].items():
                with closing(_read_rows(root, table, spec)) as rows:
                    if self._native:
                        self._store.import_collection(table, rows)
                    elif not spec["rows"]:
                        # PyMySQL executes next() unconditionally on a generator.
                        # Drive the empty file to EOF for a second check instead.
                        if next(rows, None) is not None:
                            raise ValueError("nonempty migration table")
                    elif cursor is not None:
                        self._store.insert_snapshot_rows(
                            cursor, table, tuple(spec["columns"]), rows
                        )
                    else:
                        for row in rows:
                            self._store.insert(table, row)
        if not self._parity(manifest, conn)["ok"]:
            raise ValueError("destination contains different domain data")


def add_legacy_parsers(subparsers: Any) -> None:
    for command, help_text in (
        ("legacy-export", "Export a read-only 1.3 domain snapshot without recording assets"),
        ("legacy-verify", "Verify a legacy domain snapshot offline"),
        ("legacy-restore", "Restore legacy domain rows into a provisioned empty SeekDB"),
    ):
        parser = subparsers.add_parser(command, help=help_text)
        parser.set_defaults(func=_legacy_command)
        parser.add_argument("--bundle", type=Path, required=True)
        if command == "legacy-export":
            source = parser.add_mutually_exclusive_group(required=True)
            source.add_argument("--source-sqlite", type=Path, help="Frozen legacy memory database")
            source.add_argument(
                "--source-seekdb-1-3", action="store_true", help="Read ROSCLAW_LEGACY_SEEKDB_URL"
            )
        else:
            parser.add_argument("--manifest-sha256", required=True, help="Separately saved export digest")


def _legacy_sql(name: str) -> SeekDBSQLStore:
    if not os.getenv(name):
        raise ValueError(f"Set {name} to a provisioned SeekDB database")
    return SeekDBSQLStore(os.environ[name])


def _legacy_command(args: argparse.Namespace) -> int:
    from pymysql.err import MySQLError

    from rosclaw.storage.factory import storage_error

    root = args.bundle.expanduser().absolute()
    try:
        if args.db_command == "legacy-export":
            source: LegacyArchive | SeekDBSQLStore
            if args.source_sqlite:
                db = args.source_sqlite.expanduser().absolute()
                if db.resolve(strict=True) != db or not db.is_file():
                    raise ValueError("expected a frozen regular SQLite file without symlinks")
                source = LegacyArchive(str(db))
            else:
                source = _legacy_sql("ROSCLAW_LEGACY_SEEKDB_URL")
            try:
                source.connect()
                manifest = StoreMigrator(source).dump(root, legacy_sql=args.source_seekdb_1_3)
            finally:
                source.disconnect()
        else:
            manifest = _verify(root, args.manifest_sha256)
            if manifest["kind"] not in {"legacy", "sql-1.3"} or not manifest["tables"]:
                raise ValueError("expected a legacy domain snapshot")
            if args.db_command == "legacy-restore":
                target = _legacy_sql("ROSCLAW_SEEKDB_URL")
                try:
                    target.connect()
                    StoreMigrator(target)._restore_verified(root, manifest)
                finally:
                    target.disconnect()
        print(json.dumps({
            "format": manifest["format"],
            "kind": manifest["kind"],
            "rows": {name: spec["rows"] for name, spec in manifest["tables"].items()},
            "excluded": manifest["excluded"],
            "manifest_sha256": manifest_digest(manifest),
            "assets_included": False,
        }, sort_keys=True))
        return 0
    except (sqlite3.Error, MySQLError, OSError, RuntimeError, TypeError, OverflowError, ValueError) as exc:
        detail = str(exc) if type(exc) in (ValueError, RestoreBusyError) else storage_error(exc)
        print(f"{args.db_command} failed: {detail}", file=sys.stderr)
        return 1
