"""Tests for the MySQL-compatible connection pool in SeekDBMySQLClient."""

from __future__ import annotations

import queue
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rosclaw.memory.seekdb_client import SeekDBMySQLClient, _ConnectionPool, _PooledConnection


class FakeConnection:
    """Fake PyMySQL connection that tracks close calls."""

    def __init__(self, name: str = "conn") -> None:
        self.name = name
        self.closed = False
        self.ping_calls = 0
        self.fail_ping = False
        self.in_transaction = False
        self.fail_rollback = False

    def close(self) -> None:
        self.closed = True

    def ping(self, reconnect: bool = False) -> None:
        self.ping_calls += 1
        if self.fail_ping:
            raise ConnectionError("stale connection")

    def rollback(self) -> None:
        if self.fail_rollback:
            raise ConnectionError("could not reset the transaction")
        self.in_transaction = False


def test_pool_creates_connection_on_first_acquire():
    created = []

    def creator():
        conn = FakeConnection(f"c{len(created)}")
        created.append(conn)
        return conn

    pool = _ConnectionPool(creator=creator, pool_size=2)
    with pool.acquire() as conn:
        assert conn is created[0]
        assert not conn.closed
    assert len(created) == 1


def test_pool_reuses_released_connection():
    created = []

    def creator():
        conn = FakeConnection(f"c{len(created)}")
        created.append(conn)
        return conn

    pool = _ConnectionPool(creator=creator, pool_size=2)
    with pool.acquire() as conn1:
        pass
    with pool.acquire() as conn2:
        assert conn2 is conn1
    assert len(created) == 1
    assert conn2.ping_calls == 1


def test_pool_ends_successful_read_transaction_before_reuse():
    pool = _ConnectionPool(creator=FakeConnection, pool_size=1)
    with pool.acquire() as connection:
        connection.in_transaction = True
    with pool.acquire() as reused:
        assert reused is connection
        assert not reused.in_transaction


def test_pool_discards_connection_when_transaction_reset_fails():
    pool = _ConnectionPool(creator=FakeConnection, pool_size=1)
    with pool.acquire() as connection:
        connection.fail_rollback = True
    assert connection.closed
    with pool.acquire() as replacement:
        assert replacement is not connection


def test_pool_discards_unhealthy_released_connection():
    created = []

    def creator():
        conn = FakeConnection(f"c{len(created)}")
        created.append(conn)
        return conn

    pool = _ConnectionPool(creator=creator, pool_size=1)
    with pool.acquire() as conn1:
        pass
    conn1.fail_ping = True

    with pool.acquire() as conn2:
        assert conn2 is not conn1
    assert conn1.closed
    assert len(created) == 2


def test_pool_respects_max_size():
    """The pool should never create more than ``pool_size`` connections."""
    created_count = 0
    gate = threading.Event()

    def creator():
        nonlocal created_count
        created_count += 1
        return FakeConnection(f"c{created_count}")

    pool = _ConnectionPool(creator=creator, pool_size=2)
    # Hold two connections; a third acquire should block until one is released.
    acquired = queue.Queue()

    def hold_connection():
        with pool.acquire() as conn:
            acquired.put(conn)
            gate.wait()

    t1 = threading.Thread(target=hold_connection)
    t2 = threading.Thread(target=hold_connection)
    t1.start()
    t2.start()
    # Wait until both connections are acquired.
    c1 = acquired.get(timeout=1.0)
    c2 = acquired.get(timeout=1.0)
    assert created_count == 2

    blocked_acquired = threading.Event()
    blocked_conn = None

    def blocked_acquire():
        nonlocal blocked_conn
        with pool.acquire() as conn:
            blocked_conn = conn
            blocked_acquired.set()

    t3 = threading.Thread(target=blocked_acquire)
    t3.start()
    # The third thread should not acquire immediately.
    assert not blocked_acquired.wait(0.1)
    assert created_count == 2

    # Release one connection; the blocked thread should acquire it.
    gate.set()
    t1.join(timeout=1.0)
    t2.join(timeout=1.0)
    assert blocked_acquired.wait(1.0)
    assert blocked_conn is c1 or blocked_conn is c2
    t3.join(timeout=1.0)


def test_broken_connection_is_not_returned_to_pool():
    created = []

    def creator():
        conn = FakeConnection(f"c{len(created)}")
        created.append(conn)
        return conn

    pool = _ConnectionPool(creator=creator, pool_size=2)
    with pytest.raises(RuntimeError), pool.acquire():
        assert len(created) == 1
        raise RuntimeError("boom")

    # A subsequent acquire should create a new connection.
    with pool.acquire() as conn2:
        assert conn2 is not created[0]
        assert len(created) == 2


def test_failed_creator_does_not_leak_pool_capacity():
    attempts = 0

    def creator():
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise ConnectionError("server down")
        return FakeConnection("ok")

    pool = _ConnectionPool(creator=creator, pool_size=2, timeout=0.1)
    # First two acquires fail.
    with pytest.raises(ConnectionError), pool.acquire():
        pass  # pragma: no cover
    with pytest.raises(ConnectionError), pool.acquire():
        pass  # pragma: no cover
    # Third acquire should still be allowed to create a connection.
    with pool.acquire() as conn:
        assert conn.name == "ok"
    assert attempts == 3


def test_pool_close_drains_and_closes_connections():
    created = []

    def creator():
        conn = FakeConnection(f"c{len(created)}")
        created.append(conn)
        return conn

    pool = _ConnectionPool(creator=creator, pool_size=2)
    with pool.acquire():
        pass
    pool.close()
    assert all(conn.closed for conn in created)

    # Acquire after close should raise.
    with pytest.raises(RuntimeError, match="closed"), pool.acquire():
        pass  # pragma: no cover


def test_pooled_connection_tracks_broken_state():
    conn = FakeConnection()
    pool = MagicMock()
    pooled = _PooledConnection(pool, conn)
    try:
        with pooled:
            raise ValueError("broken")
    except ValueError:
        pass
    assert pooled._broken is True
    pool._release.assert_called_once_with(conn, True)


def test_mysql_pool_connections_select_configured_database(monkeypatch):
    connect = MagicMock(return_value=FakeConnection())
    fake_pymysql = SimpleNamespace(
        connect=connect,
        cursors=SimpleNamespace(DictCursor=object()),
    )
    monkeypatch.setitem(sys.modules, "pymysql", fake_pymysql)
    client = SeekDBMySQLClient("mysql://robot:secret@db.local:2881/rosclaw_test")

    client._create_raw_connection()
    assert connect.call_args.kwargs["database"] == "rosclaw_test"

    client._open_connection(None)
    assert "database" not in connect.call_args.kwargs


@pytest.mark.parametrize("stage", ["body", "commit"])
def test_rollback_on_broken_link_preserves_original_failure(stage):
    client = SeekDBMySQLClient("seekdb://root@127.0.0.1:12881/test", pool_size=1)
    original = ConnectionError("commit acknowledgement lost") if stage == "commit" else ValueError("conflict")
    first = MagicMock()
    first.rollback.side_effect = ConnectionError("secondary rollback failure")
    if stage == "commit":
        first.commit.side_effect = original
    fresh = MagicMock()
    client._pool = _ConnectionPool(creator=iter([first, fresh]).__next__, pool_size=1)
    client._initialized = True
    with pytest.raises(type(original)) as error, client.row_transaction():
        if stage == "body":
            raise original
    assert error.value is original
    first.rollback.assert_called_once_with()
    first.close.assert_called_once_with()
    assert first.commit.call_count == int(stage == "commit")
    with client.row_transaction(), client._row_write() as active:
        assert active is fresh
    fresh.commit.assert_called_once_with()
    client.disconnect()


def test_schema_check_does_not_lose_cause_if_connection_is_broken(monkeypatch):
    from rosclaw.storage.migrations import MigrationRunner

    client = SeekDBMySQLClient("seekdb://root@127.0.0.1:12881/test", initialize_schema=True)
    connection = MagicMock()
    connection.rollback.side_effect = ConnectionError("rollback disconnected")
    client._pool = _ConnectionPool(creator=lambda: connection)
    monkeypatch.setattr(client, "_open_connection", lambda name: MagicMock())
    monkeypatch.setattr(MigrationRunner, "apply", lambda *a, **kw: [])
    monkeypatch.setattr(client, "check_source_history", MagicMock(side_effect=ValueError("schema gap")))
    with pytest.raises(ValueError, match="schema gap"):
        client.connect()
    connection.close.assert_called_once_with()
    assert not client.is_connected()


@pytest.mark.parametrize("failure", ["transaction", "reset", "creator", "shutdown"])
def test_waiter_wakes_when_no_idle_connection_will_return(failure, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    occupied = threading.Event()
    release = threading.Event()
    waiting = threading.Event()
    first = FakeConnection()
    fresh = FakeConnection()
    connections = iter([first, fresh])

    def creator():
        connection = next(connections)
        if connection is first and failure == "creator":
            occupied.set()
            assert release.wait(5)
            raise ConnectionError("could not connect")
        return connection

    pool = _ConnectionPool(creator, pool_size=1, timeout=1)
    condition = pool._available
    wait = condition.wait

    def watch_wait(timeout):
        waiting.set()
        return wait(timeout)

    monkeypatch.setattr(condition, "wait", watch_wait)

    def owner():
        with pool.acquire() as connection:
            assert connection is first
            occupied.set()
            assert release.wait(5)
            if failure == "transaction":
                raise ConnectionError("broken link")
            if failure == "reset":
                connection.fail_rollback = True

    def read():
        with pool.acquire() as connection:
            return connection

    with ThreadPoolExecutor(max_workers=2) as executor:
        active = executor.submit(owner)
        try:
            assert occupied.wait(3)
            pending = executor.submit(read)
            assert waiting.wait(3)
            if failure == "shutdown":
                pool.close()
                with pytest.raises(RuntimeError, match="closed"):
                    pending.result(timeout=2)
                assert not first.closed
        finally:
            release.set()
        if failure in ("transaction", "creator"):
            with pytest.raises(ConnectionError):
                active.result(timeout=2)
        else:
            active.result(timeout=2)
        if failure != "shutdown":
            assert pending.result(timeout=2) is fresh
        if failure != "creator":
            assert first.closed
    pool.close()


@pytest.mark.parametrize("stage", ["create", "ping", "reset"])
def test_pool_shutdown_during_io_never_reissues_or_leaks_connection(stage):
    conn = FakeConnection()

    def creator():
        if stage == "create":
            pool.close()
        return conn

    pool = _ConnectionPool(creator, pool_size=1)
    if stage != "create":
        with pool.acquire() as borrowed:
            assert borrowed is conn
            if stage == "reset":
                borrowed.rollback = pool.close
            else:
                borrowed.ping = pool.close

    with pytest.raises(RuntimeError, match="closed"), pool.acquire():
        pytest.fail("pool returned a connection after shutdown")
    assert conn.closed


def test_pool_exhaustion_still_times_out_without_leaking_capacity():
    pool = _ConnectionPool(FakeConnection, pool_size=1, timeout=0.02)
    with pool.acquire() as held, pytest.raises(queue.Empty):
        pool.acquire()
    with pool.acquire() as available:
        assert available is held
    pool.close()
