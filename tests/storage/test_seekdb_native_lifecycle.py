from __future__ import annotations

from types import SimpleNamespace

import pytest

from rosclaw.storage import seekdb_native


class _FakeProxy:
    def __init__(self) -> None:
        self.enter_count = 0
        self.exit_count = 0

    def __enter__(self) -> _FakeProxy:
        self.enter_count += 1
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.exit_count += 1

    def create_database(self, name: str) -> None:
        return None

    def list_collections(self) -> list:
        return []


def test_native_store_closes_pyseekdb_proxies(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(seekdb_native, "_EMBEDDED_PROCESS_TARGET", None)
    admin = _FakeProxy()
    client = _FakeProxy()
    pyseekdb = SimpleNamespace(
        AdminClient=lambda **kwargs: admin,
        Client=lambda **kwargs: client,
    )
    monkeypatch.setattr(seekdb_native, "_require_pyseekdb", lambda: pyseekdb)
    store = seekdb_native.SeekDBEmbeddedStore(path=str(tmp_path))

    store.connect()

    assert admin.enter_count == 1
    assert admin.exit_count == 1
    assert client.exit_count == 0

    store.disconnect()
    store.disconnect()

    assert client.exit_count == 1


def test_embedded_store_rejects_process_path_switch(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(seekdb_native, "_EMBEDDED_PROCESS_TARGET", None)
    pyseekdb = SimpleNamespace(
        AdminClient=lambda **kwargs: _FakeProxy(),
        Client=lambda **kwargs: _FakeProxy(),
    )
    monkeypatch.setattr(seekdb_native, "_require_pyseekdb", lambda: pyseekdb)
    first = seekdb_native.SeekDBEmbeddedStore(path=str(tmp_path / "first"))
    second = seekdb_native.SeekDBEmbeddedStore(path=str(tmp_path / "second"))

    first.connect()
    first.disconnect()

    with pytest.raises(RuntimeError, match="one embedded path/database target per process"):
        second.connect()


def test_embedded_store_rejects_process_database_switch(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(seekdb_native, "_EMBEDDED_PROCESS_TARGET", None)
    pyseekdb = SimpleNamespace(
        AdminClient=lambda **kwargs: _FakeProxy(),
        Client=lambda **kwargs: _FakeProxy(),
    )
    monkeypatch.setattr(seekdb_native, "_require_pyseekdb", lambda: pyseekdb)
    first = seekdb_native.SeekDBEmbeddedStore(path=str(tmp_path), database="first")
    second = seekdb_native.SeekDBEmbeddedStore(path=str(tmp_path), database="second")

    first.connect()
    first.disconnect()

    with pytest.raises(RuntimeError, match="one embedded path/database target per process"):
        second.connect()


@pytest.mark.parametrize("actual", ["expected", "other", None])
def test_server_requires_selected_schema_before_exposing_empty_catalog(monkeypatch, actual):
    from unittest.mock import MagicMock

    import pymysql

    connect = MagicMock()
    cursor = connect.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = (actual,)
    monkeypatch.setattr(pymysql, "connect", connect)
    sdk = SimpleNamespace(AdminClient=MagicMock(), Client=MagicMock(return_value=_FakeProxy()))
    monkeypatch.setattr(seekdb_native, "_require_pyseekdb", lambda: sdk)
    store = seekdb_native.SeekDBServerStore(
        user="reader", database="expected", port=12881, unix_socket="/tmp/disposable.sock"
    )
    if actual == "expected":
        store.connect()
        assert store.is_connected()
        store.disconnect()
    else:
        with pytest.raises(ConnectionError, match="schema"):
            store.connect()
        assert not store.is_connected()
        sdk.Client.assert_not_called()
    cursor.execute.assert_called_once_with("SELECT DATABASE()")
    options = connect.call_args.kwargs
    assert options["unix_socket"] == "/tmp/disposable.sock"
    assert options["database"] == "expected" and options["user"] == "reader"
    sdk.AdminClient.assert_not_called()


def test_retrieval_without_an_index_registry_is_retryable_without_ddl():
    from unittest.mock import MagicMock

    store = seekdb_native.SeekDBServerStore(user="reader")
    store._client = MagicMock()
    store._client.get_collection.side_effect = ValueError("Collection 'projection_registry' does not exist")
    with pytest.raises(OSError, match="registry"):
        store.query(seekdb_native.REGISTRY_TABLE)
    store._client.get_collection.side_effect = ValueError("permission denied")
    with pytest.raises(ValueError, match="permission"):
        store.query(seekdb_native.REGISTRY_TABLE)
    store._client.create_collection.assert_not_called()
