"""Upgrade an existing local queue only after reconciling its original destination."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from unittest.mock import patch

import pytest

from rosclaw.entrypoint import _dispatch
from rosclaw.storage.outbox import OutboxStore

PROJECTION = "active_projection"
HTTP = "seekdb_http"


@pytest.fixture
def legacy(tmp_path, monkeypatch):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://reader:private_sql@localhost/robot")
    monkeypatch.setenv("ROSCLAW_PRACTICE_HTTP_ADAPTER_URL", "https://site.invalid/private_http")
    monkeypatch.delenv("ROSCLAW_SEEKDB_MODE", raising=False)
    config = tmp_path / "config" / "rosclaw.yaml"
    config.parent.mkdir()
    path = tmp_path / "storage" / "outbox.sqlite"
    config.write_text(
        "schema_version: '1.0'\nstorage:\n  outbox:\n    enabled: true\n  retrieval:\n    enabled: true\n"
    )
    with closing(OutboxStore(str(path))) as store:
        job = store.enqueue(
            PROJECTION, {"id": "mem"}, idempotency_key="memory:mem:active_projection:" + "a" * 64,
            entity_type="memory", entity_id="mem",
        )
        store.enqueue(HTTP, {"practice_id": "evt"}, idempotency_key="praxis_event:evt",
                      entity_type="praxis_event", entity_id="evt")
        store.mark_failed(job, "secret error", max_retries=1)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TABLE IF EXISTS outbox_routes")
    return path


def inspect(capsys):
    assert _dispatch(["db", "runtime-outbox"]) == 0
    raw = capsys.readouterr()
    assert not any(v in raw.out + raw.err for v in ("private_sql", "private_http", "secret error"))
    return json.loads(raw.out)


def test_offline_route_recovery_checks_inventory_and_destination(legacy, monkeypatch, capsys):
    initial = legacy.read_bytes()
    with patch("socket.socket.connect", side_effect=AssertionError("must stay offline")):
        info = inspect(capsys)
        assert legacy.read_bytes() == initial
        assert info["routing"] == "unbound"
        assert info["pending"] == info["dead_letters"] == 1
        pin = info["review_sha256"]
        assert len(pin) == 64
        args = ["db", "runtime-outbox", "--bind-existing", pin]
        monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "mysql://other@localhost/other")
        assert _dispatch(args) == 1
        assert legacy.read_bytes() == initial
        assert inspect(capsys)["review_sha256"] != pin
        monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "mysql://other@LOCALHOST:2881/robot")
        assert _dispatch(args) == 0
        assert json.loads(capsys.readouterr().out)["routing"] == "matched"
        assert inspect(capsys)["routing"] == "matched"
        after = legacy.read_bytes()
        monkeypatch.setenv("ROSCLAW_PRACTICE_HTTP_ADAPTER_URL", "https://other.invalid/private_http")
        assert inspect(capsys)["routing"] == "mismatch"
        assert _dispatch(args) == 1
        assert legacy.read_bytes() == after
        assert b"private_sql" not in after and b"private_http" not in after
    with closing(OutboxStore(str(legacy))) as store:
        assert store.stats()["dead_letters"] == store.stats()["pending"] == 1


@pytest.mark.parametrize("change", ["queue", "leased", "missing_lease", "corrupt", "unknown", "wrong_identity"])
def test_inventory_change_requires_new_review(legacy, capsys, change):
    pin = inspect(capsys)["review_sha256"]
    with closing(sqlite3.connect(legacy)) as db, db:
        db.execute({
            "queue": "UPDATE outbox SET status='delivered'",
            "leased": "UPDATE outbox SET status='inflight', lease_owner='x', lease_expires_at=9999999999",
            "missing_lease": "UPDATE outbox SET status='inflight', lease_owner='x', lease_expires_at=NULL",
            "corrupt": "UPDATE outbox_dead_letters SET payload_json='{}'",
            "unknown": "UPDATE outbox SET target='other'",
            "wrong_identity": "UPDATE outbox SET idempotency_key='praxis_event:other'",
        }[change])
    before = legacy.read_bytes()
    assert _dispatch(["db", "runtime-outbox", "--bind-existing", pin]) == 1
    assert legacy.read_bytes() == before
    state = inspect(capsys)
    if change == "queue":
        assert state["review_sha256"] != pin
    else:
        assert "review_sha256" not in state


def test_status_and_doctor_report_changed_runtime_destination(legacy, capsys, monkeypatch):
    pin = inspect(capsys)["review_sha256"]
    assert _dispatch(["db", "runtime-outbox", "--bind-existing", pin]) == 0
    capsys.readouterr()
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "mysql://reader:private_sql@localhost/other")
    before = legacy.read_bytes()
    with patch("rosclaw.storage.factory.StoreFactory.ping", return_value={"connected": False}):
        for command in ("status", "doctor"):
            _dispatch(["db", command, "--json"])
            captured = capsys.readouterr()
            assert "private_sql" not in captured.out + captured.err
            report = json.loads(captured.out)
            assert report["outbox"]["routing"] == "mismatch"
            if command == "doctor":
                assert any("destination" in msg for msg in report["issues"])
    assert legacy.read_bytes() == before


def test_same_index_address_cannot_mix_sql_notifications_and_native_documents(tmp_path):
    from rosclaw.memory.seekdb_client import SeekDBSQLStore
    from rosclaw.storage.seekdb_native import (
        SeekDBEmbeddedRetrievalStore,
        SeekDBServerRetrievalStore,
    )

    sql = SeekDBSQLStore("mysql://reader@localhost/lab")
    native = SeekDBServerRetrievalStore(host="localhost", user="reader", database="lab")
    other = SeekDBEmbeddedRetrievalStore(path=str(tmp_path / "lab"))
    assert len({s.projection_destination() for s in (sql, native, other)}) == 3
    with closing(OutboxStore(str(tmp_path / "queue"))) as store:
        store.bind_route(PROJECTION, sql.projection_destination())
        for wrong in (native, other):
            with pytest.raises(ValueError, match="destination"):
                store.bind_route(PROJECTION, wrong.projection_destination())


@pytest.mark.parametrize("route", [PROJECTION, HTTP])
@pytest.mark.parametrize("fault", ["key", "entity", "payload"])
def test_after_binding_verified_record_cannot_be_switched(legacy, capsys, route, fault):
    from rosclaw.memory.seekdb_client import SeekDBSQLStore
    from rosclaw.practice.config import practice_http_destination

    pin = inspect(capsys)["review_sha256"]
    assert _dispatch(["db", "runtime-outbox", "--bind-existing", pin]) == 0
    capsys.readouterr()
    with closing(OutboxStore(str(legacy), workspace=legacy.parent.parent)) as store:
        if route == PROJECTION:
            store.bind_route(route, SeekDBSQLStore("mysql://u@localhost/robot").projection_destination())
            [event] = store.dead_letters()
            assert store.requeue_dead_letter(event.id)
        else:
            store.bind_route(route, practice_http_destination("https://site.invalid/private_http"))
        with closing(sqlite3.connect(legacy)) as db, db:
            if fault == "payload":
                from rosclaw.contracts.common import fact_digest

                data = {"id": "other"} if route == PROJECTION else {"practice_id": "other"}
                db.execute(
                    "UPDATE outbox SET payload_json=?,payload_sha256=? WHERE target=?",
                    (json.dumps(data), fact_digest(data), route),
                )
            else:
                column = "idempotency_key" if fault == "key" else "entity_id"
                db.execute(f"UPDATE outbox SET {column}='other' WHERE target=?", (route,))
        assert store.claim(owner="specific", target=route) == []
        [dead] = [e for e in store.dead_letters() if e.target == route]
        assert dead.error_log and "identity" in dead.error_log
        with pytest.raises(ValueError, match="identity"):
            store.requeue_dead_letter(dead.id)


def test_review_requires_lease_expiry_then_resumes_by_original_identity(legacy, capsys):
    from rosclaw.practice.config import practice_http_destination

    with (
        closing(OutboxStore(str(legacy))) as queue,
        patch("rosclaw.storage.outbox.time.time", return_value=2000000000.0),
    ):
        [previous] = queue.claim(owner="lost", target=HTTP, lease_sec=60)
    for instant in (2000000000.0, 2000000060.0):
        with patch("rosclaw.storage.outbox.time.time", return_value=instant):
            assert inspect(capsys)["routing"] == "blocked"
    with patch("rosclaw.storage.outbox.time.time", return_value=2000000061.0):
        info = inspect(capsys)
        assert info["routing"] == "unbound" and info["inflight"] == 1
        assert _dispatch(["db", "runtime-outbox", "--bind-existing", info["review_sha256"]]) == 0
        with closing(OutboxStore(str(legacy), workspace=legacy.parent.parent)) as queue:
            queue.bind_route(HTTP, practice_http_destination("https://site.invalid/private_http"))
            [retry] = queue.claim(owner="new", target=HTTP)
            assert retry.id == previous.id and retry.idempotency_key == previous.idempotency_key
            assert retry.payload == previous.payload
