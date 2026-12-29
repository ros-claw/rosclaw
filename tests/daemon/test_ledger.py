"""Durable rosclawd ledger contracts."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from rosclaw.daemon.ledger import (
    DaemonLedger,
    LedgerError,
    LedgerIntegrityError,
    get_daemon_ledger_key_path,
    get_daemon_ledger_path,
)


def test_authenticated_event_survives_ledger_reopen(tmp_path: Path) -> None:
    database = tmp_path / "state" / "daemon-ledger.sqlite3"
    key = tmp_path / "secrets" / "daemon-ledger.key"

    with DaemonLedger(database, key_path=key) as ledger:
        written = ledger.append(
            "PERMIT_REGISTERED",
            entity_kind="PERMIT",
            entity_id="permit-1",
            payload={"permit_id": "permit-1", "max_uses": 1},
        )

    with DaemonLedger(database, key_path=key) as reopened:
        events = reopened.events(entity_kind="PERMIT", entity_id="permit-1")
        status = reopened.status()

    assert [event.to_dict() for event in events] == [written.to_dict()]
    assert status["integrity_verified"] is True
    assert status["key_path"] == str(key.resolve())
    assert status["event_count"] == 2  # LEDGER_CREATED + domain event


def test_read_only_ledger_pages_verified_events_without_mutating_source(tmp_path: Path) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    with DaemonLedger(database) as ledger:
        for value in range(3):
            ledger.append(
                "ACTION_TERMINAL", entity_kind="ACTION", entity_id=str(value), payload={"n": value}
            )
        anchor = ledger.anchor_path
        key = ledger.key_path
    before = {path: path.read_bytes() for path in (database, anchor, key)}
    with DaemonLedger(database, read_only=True) as ledger:
        page = ledger.events(entity_kind="ACTION", after_sequence=1, limit=2)
        assert [event.sequence for event in page] == [2, 3]
        assert [event.sequence for event in ledger.events(after_sequence=3, limit=2)] == [4]
        with pytest.raises(LedgerError, match="read-only"):
            ledger.append("AUDIT", entity_kind="AUDIT", entity_id="x", payload={})
    assert all(path.read_bytes() == data for path, data in before.items())


def test_read_only_ledger_does_not_create_missing_source(tmp_path: Path) -> None:
    database = tmp_path / "missing" / "ledger.sqlite3"
    with pytest.raises(LedgerError, match="does not exist"):
        DaemonLedger(database, read_only=True)
    assert not database.parent.exists()


def test_ledger_refuses_offline_payload_tampering(tmp_path: Path) -> None:
    database = tmp_path / "state" / "daemon-ledger.sqlite3"
    key = tmp_path / "secrets" / "daemon-ledger.key"
    with DaemonLedger(database, key_path=key) as ledger:
        ledger.append(
            "PERMIT_CONSUMED",
            entity_kind="PERMIT",
            entity_id="permit-1",
            payload={"permit_id": "permit-1", "action_id": "action-1"},
        )

    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE ledger_events SET payload_json = ? WHERE sequence = 2",
            ('{"action_id":"attacker-action","permit_id":"permit-1"}',),
        )

    with pytest.raises(LedgerIntegrityError, match="HMAC"):
        DaemonLedger(database, key_path=key)


def test_open_ledger_detects_an_external_sqlite_mutation(tmp_path: Path) -> None:
    database = tmp_path / "state" / "daemon-ledger.sqlite3"
    key = tmp_path / "secrets" / "daemon-ledger.key"
    with DaemonLedger(database, key_path=key) as ledger:
        ledger.append(
            "ACTION_SUBMITTED",
            entity_kind="ACTION",
            entity_id="action-1",
            payload={"action_id": "action-1"},
        )
        with sqlite3.connect(database) as connection:
            connection.execute(
                "UPDATE ledger_events SET payload_json = ? WHERE sequence = 2",
                ('{"action_id":"mutated"}',),
            )

        with pytest.raises(LedgerIntegrityError, match="HMAC"):
            ledger.status()
        with pytest.raises(LedgerError, match="integrity or durable-write"):
            ledger.events()


def test_open_ledger_detects_external_anchor_tampering(tmp_path: Path) -> None:
    database = tmp_path / "state" / "daemon-ledger.sqlite3"
    key = tmp_path / "secrets" / "daemon-ledger.key"
    with DaemonLedger(database, key_path=key) as ledger:
        anchor = json.loads(ledger.anchor_path.read_text(encoding="utf-8"))
        anchor["head_sequence"] = 999
        ledger.anchor_path.write_text(json.dumps(anchor), encoding="utf-8")

        with pytest.raises(LedgerIntegrityError, match="anchor.*HMAC"):
            ledger.status()
        with pytest.raises(LedgerError, match="integrity or durable-write"):
            ledger.events()


def test_ledger_refuses_rollback_to_an_older_valid_chain(tmp_path: Path) -> None:
    database = tmp_path / "state" / "daemon-ledger.sqlite3"
    key = tmp_path / "secrets" / "daemon-ledger.key"
    with DaemonLedger(database, key_path=key) as ledger:
        ledger.append(
            "ACTION_SUBMITTED",
            entity_kind="ACTION",
            entity_id="action-1",
            payload={"action_id": "action-1"},
        )
        ledger.append(
            "ACTION_TERMINAL",
            entity_kind="ACTION",
            entity_id="action-1",
            payload={"action_id": "action-1", "state": "FINISHED"},
        )

    with sqlite3.connect(database) as connection:
        connection.execute("DELETE FROM ledger_events WHERE sequence = 3")

    with pytest.raises(LedgerIntegrityError, match="rollback"):
        DaemonLedger(database, key_path=key)


def test_daemon_ledger_defaults_to_private_workspace_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / "home"))

    assert get_daemon_ledger_path() == tmp_path / "home" / "state" / "daemon" / "ledger.sqlite3"
    assert get_daemon_ledger_key_path() == tmp_path / "home" / "state" / "daemon" / "ledger.key"

    monkeypatch.setenv("ROSCLAW_DAEMON_LEDGER", str(tmp_path / "custom" / "events.db"))
    monkeypatch.setenv("ROSCLAW_DAEMON_LEDGER_KEY", str(tmp_path / "custom" / "events.key"))
    assert get_daemon_ledger_path() == tmp_path / "custom" / "events.db"
    assert get_daemon_ledger_key_path() == tmp_path / "custom" / "events.key"


def test_ledger_rejects_symlink_in_private_path_ancestry(tmp_path: Path) -> None:
    real_root = tmp_path / "real"
    real_root.mkdir(mode=0o700)
    linked_root = tmp_path / "linked"
    linked_root.symlink_to(real_root, target_is_directory=True)

    with pytest.raises(LedgerError, match="symbolic link"):
        DaemonLedger(
            linked_root / "state" / "ledger.sqlite3",
            key_path=linked_root / "state" / "ledger.key",
        )


def test_ledger_rejects_group_readable_machine_key(tmp_path: Path) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    with DaemonLedger(database, key_path=key):
        pass
    key.chmod(0o640)

    with pytest.raises(LedgerError, match="group/world"):
        DaemonLedger(database, key_path=key)


def test_ledger_rejects_signed_anchor_tampering(tmp_path: Path) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    with DaemonLedger(database, key_path=key) as ledger:
        anchor = ledger.anchor_path
    payload = json.loads(anchor.read_text(encoding="utf-8"))
    payload["head_sequence"] = 999
    anchor.write_text(json.dumps(payload), encoding="utf-8")
    anchor.chmod(0o600)

    with pytest.raises(LedgerIntegrityError, match="anchor.*HMAC"):
        DaemonLedger(database, key_path=key)


def test_ledger_rejects_replaced_machine_key(tmp_path: Path) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    with DaemonLedger(database, key_path=key):
        pass
    key.write_bytes(b"x" * 32)
    key.chmod(0o600)

    with pytest.raises(LedgerIntegrityError, match="HMAC"):
        DaemonLedger(database, key_path=key)


def test_anchor_write_failure_does_not_commit_an_unwitnessed_event(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    with DaemonLedger(database, key_path=key) as ledger:

        def fail_anchor(_sequence: int, _event_mac: str) -> None:
            raise OSError("injected anchor durability failure")

        monkeypatch.setattr(ledger, "_write_anchor", fail_anchor)
        with pytest.raises(OSError, match="anchor durability"):
            ledger.append(
                "PERMIT_CONSUMED",
                entity_kind="PERMIT",
                entity_id="permit-1",
                payload={"action_id": "action-1"},
            )
        with pytest.raises(LedgerError, match="integrity or durable-write"):
            ledger.status()
        with sqlite3.connect(database) as connection:
            event_count = connection.execute("SELECT COUNT(*) FROM ledger_events").fetchone()[0]

    assert event_count == 1
    with DaemonLedger(database, key_path=key) as reopened:
        assert reopened.status()["event_count"] == 1


def test_only_one_writable_ledger_and_read_only_exports_remain_available(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    with DaemonLedger(path) as writer:
        status = writer.status()
        with DaemonLedger(path, read_only=True) as snapshot:
            assert snapshot.status()["head_mac"] == status["head_mac"]
        with pytest.raises(LedgerError, match="LEDGER_ALREADY_OWNED"), DaemonLedger(path):
            pytest.fail("opened a second writable ledger")
        assert writer.status() == status
    with DaemonLedger(path) as successor:
        assert successor.status() == status


def test_failed_ledger_open_does_not_hold_writer_lock(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "ledger"
    original = DaemonLedger._open_database

    def refuse(self):
        raise OSError("cannot open")

    monkeypatch.setattr(DaemonLedger, "_open_database", refuse)
    with pytest.raises(OSError, match="cannot open"):
        DaemonLedger(path)
    monkeypatch.setattr(DaemonLedger, "_open_database", original)
    with DaemonLedger(path) as successor:
        assert successor.status()["event_count"] == 1


def test_ledger_refuses_alternate_hard_link_for_an_existing_writer(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    alternate = tmp_path / "other"
    with DaemonLedger(path) as writer:
        before = writer.status()
        alternate.hardlink_to(path)
        with (
            pytest.raises(LedgerError, match="link"),
            DaemonLedger(alternate, key_path=writer.key_path),
        ):
            pytest.fail("opened a second writable ledger through a hard link")
        alternate.unlink()
        assert writer.status() == before


@pytest.mark.parametrize("artifact", ["ledger.key", "ledger.anchor", "ledger.writer"])
def test_ledger_does_not_follow_links_for_private_artifacts(tmp_path, artifact):
    path = tmp_path / "ledger"
    with DaemonLedger(path):
        pass
    target = tmp_path / artifact
    prior = target.read_bytes() if target.exists() else b""
    target.unlink(missing_ok=True)
    source = tmp_path / "elsewhere"
    source.write_bytes(prior)
    source.chmod(0o600)
    target.symlink_to(source)
    with pytest.raises(LedgerError), DaemonLedger(path):
        pytest.fail("opened through a link")
    assert source.read_bytes() == prior


def test_ledger_connection_cannot_be_reused_in_a_fork(tmp_path, monkeypatch):
    import os

    with DaemonLedger(tmp_path / "ledger") as ledger:
        parent = os.getpid()
        with monkeypatch.context() as other_process:
            other_process.setattr(os, "getpid", lambda: parent + 1)
            with pytest.raises(LedgerError, match="process"):
                ledger.append("X", entity_kind="AUDIT", entity_id="Y", payload={})
        assert ledger.status()["event_count"] == 1


@pytest.mark.parametrize("field", ["key_id", "schema_version", "duplicate", "oversize", "extra", "event"])
def test_ledger_rejects_inconsistent_or_ambiguous_records(tmp_path, field):
    path = tmp_path / "state" / "ledger"
    with DaemonLedger(path) as ledger:
        ledger.append("AUDIT", entity_kind="AUDIT", entity_id="a", payload={"seq": 1})
        anchor = ledger.anchor_path
    raw = anchor.read_text()
    if field == "event":
        with sqlite3.connect(path) as connection:
            connection.execute(
                "UPDATE ledger_events SET payload_json = ? WHERE sequence = 2",
                ('{"seq":0,"seq":1}',),
            )
    elif field == "duplicate":
        anchor.write_text(raw.replace('{"', '{"head_sequence":1,"', 1))
    elif field == "oversize":
        anchor.write_text(raw.ljust(65536) + "trailing data")
    else:
        anchor.write_text(json.dumps({**json.loads(raw), field: "not-recorded"}))
    for read_only in (True, False):
        with pytest.raises(LedgerIntegrityError), DaemonLedger(path, read_only=read_only):
            pass
    assert anchor.exists()


@pytest.mark.parametrize("fault", ["nonstring-key", "excess-depth", "invalid-utf8"])
def test_ledger_checks_portable_payload_before_beginning_append(tmp_path, fault):
    path = tmp_path / "state" / "ledger"
    data = {1: "coerced"} if fault == "nonstring-key" else {"word": "\ud800"}
    if fault == "excess-depth":
        data = {}
        for _ in range(130):
            data = {"nested": data}
    with DaemonLedger(path) as ledger:
        original = ledger.anchor_path.read_bytes()
        with pytest.raises(LedgerError):
            ledger.append("AUDIT", entity_kind="AUDIT", entity_id="invalid", payload=data)
        assert ledger.anchor_path.read_bytes() == original
        assert ledger.status()["event_count"] == 1
        ledger.append("AUDIT", entity_kind="AUDIT", entity_id="valid", payload={"v": (1, 2)})
    with DaemonLedger(path, read_only=True) as reader:
        assert reader.events()[-1].payload == {"v": [1, 2]}


def test_reopen_streams_verification_without_materializing_all_rows(tmp_path, monkeypatch):
    path = tmp_path / "state" / "ledger"
    with DaemonLedger(path) as ledger:
        for seq in range(4):
            ledger.append("AUDIT", entity_kind="AUDIT", entity_id=str(seq), payload={"seq": seq})
    original = DaemonLedger._open_database

    class StreamingConnection:
        def __init__(self, connection):
            self.connection = connection

        def __getattr__(self, key):
            return getattr(self.connection, key)

        def execute(self, sql, *args):
            cursor = self.connection.execute(sql, *args)
            if "payload_json" in sql and "SELECT" in sql:
                return (row for row in cursor)
            return cursor

    monkeypatch.setattr(DaemonLedger, "_open_database", lambda self: StreamingConnection(original(self)))
    with DaemonLedger(path, read_only=True) as reader:
        assert [event.payload["seq"] for event in reader.events(entity_kind="AUDIT")] == list(range(4))
