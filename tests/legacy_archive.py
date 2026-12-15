"""Disposable test archives for pre-1.5 data. Never shipped or registered as a backend."""

import json
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path

from rosclaw.memory.seekdb_client import ROSCLAW_STRUCTURED_SCHEMAS, InMemoryStructuredStore


def seed_archive(path: Path, table: str, rows: list[dict]) -> None:
    """Create one historical table for archive import tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = ROSCLAW_STRUCTURED_SCHEMAS[table]["columns"]
    columns = ", ".join(f"{name} {kind}" for name, kind in schema.items())
    placeholders = ", ".join("?" for _ in schema)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(f"CREATE TABLE {table} ({columns})")
        for row in rows:
            assert set(row) <= set(schema)
            values = {"id": str(uuid.uuid4()), **row}
            conn.execute(
                f"INSERT INTO {table} VALUES ({placeholders})",
                [
                    json.dumps(v) if isinstance(v, (dict, list)) else v
                    for key in schema
                    for v in (values.get(key),)
                ],
            )


if __name__ == "__main__":
    # A subprocess cannot share a parent pytest fixture. Inject a snapshot
    # explicitly here so the installed CLI has no local backend or test flag.
    import os
    from unittest.mock import patch

    from rosclaw.cli import main
    from rosclaw.storage.factory import StoreFactory

    store = InMemoryStructuredStore()
    store.connect()
    for row in json.loads(os.environ["ROSCLAW_TEST_FAILURES"]):
        store.insert("failures", row)
    with patch.object(StoreFactory, "create_structured_store", return_value=store):
        raise SystemExit(main())
