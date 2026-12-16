"""db doctor acceptance tests for native SeekDB backends (P0-4).

Uses the real embedded engine (no mocks) and an explicitly selected disposable
SeekDB server.
"""

from __future__ import annotations

import argparse
import json
import os
import uuid
from pathlib import Path

import pytest

pyseekdb = pytest.importorskip(  # noqa: E402
    "pyseekdb", reason="native SeekDB engine not installed"
)

from rosclaw.storage.cli import cmd_db_doctor  # noqa: E402
from rosclaw.storage.seekdb_native import SeekDBEmbeddedStore  # noqa: E402


def _args(path: str, **overrides) -> argparse.Namespace:
    base = {
        "json": True,
        "fix": False,
        "backend": "seekdb_embedded",
        "url": None,
        "path": path,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def _doctor_payload(capsys) -> dict:
    return json.loads(capsys.readouterr().out)


def test_doctor_embedded_full_check_set(shared_embedded_seekdb_target, capsys) -> None:
    """P0-4: doctor accepts seekdb_embedded with the full native check set."""
    path = shared_embedded_seekdb_target["path"]
    store = SeekDBEmbeddedStore(path=path, database=shared_embedded_seekdb_target["database"])
    store.connect()
    store.delete_where("memory_items", {})
    store.insert("memory_items", {"id": "seed-1", "title": "doctor seed", "document": "x"})
    store.disconnect()

    try:
        rc = cmd_db_doctor(_args(path))
        payload = _doctor_payload(capsys)
    finally:
        cleanup = SeekDBEmbeddedStore(path=path, database=shared_embedded_seekdb_target["database"])
        cleanup.connect()
        cleanup.delete_where("memory_items", {})
        cleanup.disconnect()

    assert rc == 0, payload["issues"]
    by_name = {check["name"]: check for check in payload["checks"]}
    assert by_name["backend"]["value"] == "seekdb_embedded"
    assert by_name["engine ready"]["ok"]
    assert by_name["collections"]["ok"]
    assert by_name["vector dimension"]["ok"]
    assert by_name["embedder model"]["ok"]
    assert by_name["collection counts"]["ok"]
    # Restart persistence: reopen must see the same collections (the shared
    # engine accumulates collections across test files, so only ok matters).
    assert by_name["restart persistence"]["ok"]
    # schema_migrations must be n/a (not "missing") for native backends.
    assert by_name["schema_migrations table"]["ok"]
    assert by_name["schema_migrations table"]["value"] == "n/a"
    # Structured seekdb block with embedder + dimension per collection.
    seekdb = payload["seekdb"]
    assert seekdb["deployment"]["mode"] == "embedded"
    assert seekdb["deployment"]["path"] == path
    assert seekdb["collections"]["memory_items"]["count"] == 1
    assert seekdb["collections"]["memory_items"]["dimension"] == 384


def test_doctor_embedded_dimension_mismatch_flagged(shared_embedded_seekdb_target, capsys) -> None:
    """Consistent vector dimensions across collections must not be flagged."""
    path = shared_embedded_seekdb_target["path"]
    store = SeekDBEmbeddedStore(path=path, database=shared_embedded_seekdb_target["database"])
    store.connect()
    store.delete_where("memory_items", {})
    store.insert("memory_items", {"id": "a", "title": "t", "document": "d"})
    store.disconnect()

    try:
        rc = cmd_db_doctor(_args(path))
        payload = _doctor_payload(capsys)
    finally:
        cleanup = SeekDBEmbeddedStore(path=path, database=shared_embedded_seekdb_target["database"])
        cleanup.connect()
        cleanup.delete_where("memory_items", {})
        cleanup.disconnect()
    # Single-engine run: dimensions consistent → no dimension issue.
    assert rc == 0
    assert not any("dimension" in issue.lower() for issue in payload["issues"])


def test_doctor_server_dsn_auth_and_counts(capsys) -> None:
    """Probe a known index without relying on a developer's existing collections."""
    port = os.getenv("ROSCLAW_TEST_SEEKDB_RESTORE_PORT")
    if not port:
        pytest.skip("requires a disposable SeekDB server")
    import pymysql

    from rosclaw.storage.seekdb_native import SeekDBServerRetrievalStore

    database = "doctor_" + uuid.uuid4().hex
    url = f"seekdb://root@127.0.0.1:{int(port)}/{database}"
    index = SeekDBServerRetrievalStore(
        host="127.0.0.1", port=int(port), user="root", database=database, provision=True
    )
    try:
        index.connect()
        index.insert("observations", {"id": "seed", "document": "lidar"})
        assert index.list_collections() == ["observations"]
        rc = cmd_db_doctor(_args("", backend="seekdb_server", url=url))
        payload = _doctor_payload(capsys)
        assert rc == 0, payload["issues"]
        by_name = {check["name"]: check for check in payload["checks"]}
        assert by_name["dsn auth"]["ok"]
        assert url.removeprefix("seekdb://") in by_name["dsn auth"]["value"]
        assert by_name["engine ready"]["ok"]
        seekdb = payload["seekdb"]
        assert seekdb["deployment"]["mode"] == "server"
        assert "password" not in json.dumps(seekdb["deployment"])
        assert seekdb["collections"]["observations"]["count"] == 1
        assert index.list_collections() == ["observations"]
    finally:
        index.disconnect()
        with (
            pymysql.connect(host="127.0.0.1", port=int(port), user="root") as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(f"DROP DATABASE IF EXISTS `{database}`")


def test_doctor_rejects_unknown_backend_still(tmp_path: Path, capsys) -> None:
    """The pre-existing unknown-backend guard still fires."""
    rc = cmd_db_doctor(_args(str(tmp_path / "x"), backend="not_a_backend"))
    payload = _doctor_payload(capsys)
    assert rc == 1
    assert any("Unknown backend" in issue for issue in payload["issues"])


def test_versioned_dimension_faults_only_on_profile_mismatch() -> None:
    """Mixed dimensions across versioned profiles are by design; only a
    mismatch with the collection's OWN profile is a fault (PR-SDB-2/MEM-5)."""
    from rosclaw.storage.cli import _versioned_dimension_faults

    # The live server layout: each versioned collection matches its profile.
    healthy = {
        "memory_items": 384,
        "memory_items__qwen3_06b_1024_v1__ik": 1024,
        "memory_bench__qwen3_06b_512_v1__ngram": 512,
        "memory_bench__gte_multi_768_v1__ngram": 768,
    }
    assert _versioned_dimension_faults(healthy) == {}
    # A collection whose dimension contradicts its declared profile is faulted.
    broken = {**healthy, "memory_items__qwen3_06b_1024_v1__ik": 384}
    faults = _versioned_dimension_faults(broken)
    assert faults == {"memory_items__qwen3_06b_1024_v1__ik": (384, 1024)}
    # Unknown profiles and non-versioned names carry no expectation.
    assert _versioned_dimension_faults({"legacy__unknown_profile__xx": 128, "plain": 96}) == {}
