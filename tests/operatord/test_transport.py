"""One bounded compatibility call per private socket connection."""

import asyncio
import json
import os
import socket

import pytest

from rosclaw.operator.transport import operator_call
from rosclaw.operatord.enrollment import enroll
from rosclaw.operatord.server import OperatorDaemon


class Unobserved:
    def __init__(self):
        self.calls = 0

    def emergency_stop(self, reason, source):
        self.calls += 1
        return {
            "ok": True,
            "reason": reason,
            "requested_source": source,
            "acknowledged": True,
            "physical_stop_observed": False,
            "stopped": False,
        }


def broker(tmp_path):
    return OperatorDaemon(
        identity=enroll(tmp_path / "identity"),
        socket_path=tmp_path / "run" / "broker",
        daemon_client=Unobserved(),
    )


@pytest.mark.parametrize("kind", ["directory", "file", "link", "active"])
async def test_start_never_replaces_an_existing_path_or_modifies_permissions(tmp_path, kind):
    operator = broker(tmp_path)
    path = operator._path
    path.parent.mkdir(mode=0o700)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        if kind == "active":
            sock.bind(str(path))
            sock.listen()
        elif kind == "file":
            path.write_text("unrelated")
        elif kind == "link":
            path.symlink_to(tmp_path / "target")
        else:
            path.parent.chmod(0o755)
        before = path.lstat().st_ino if kind != "directory" else None
        mode = path.parent.stat().st_mode
        try:
            with pytest.raises((ValueError, OSError)):
                await operator.start()
        finally:
            await operator.stop()
        assert path.parent.stat().st_mode == mode
        if before is not None:
            assert path.lstat().st_ino == before


async def test_stop_never_unlinks_a_replacement(tmp_path):
    operator = broker(tmp_path)
    await operator.start()
    operator._path.unlink()
    operator._path.write_text("new owner")
    await operator.stop()
    assert operator._path.read_text() == "new owner"


async def test_software_stop_ack_is_not_physical_success(tmp_path):
    operator = broker(tmp_path)
    await operator.start()
    try:
        response = await operator_call(operator._path, "estop", {"reason": "request"})
        assert operator._daemon.calls == 1
        assert response["ok"] is False
        assert response["estop"]["physical_stop_observed"] is False
        assert response["estop"]["error_code"] == "STOP_UNVERIFIED"
    finally:
        await operator.stop()


@pytest.mark.parametrize(
    "raw",
    [
        b'{"method":"approvals.confirm_mcp_form","method":"estop","params":{}}',
        b'{"method":"estop","params":0}',
        b'{"method":"estop","params":{"extra":NaN}}',
        b'{"method":"estop","params":{},"other":true}',
        b'{"method":"estop","params":{"reason":"a","reason":"b"}}',
        b'{"method":"estop","params":{"reason":"' + b"a" * 270000 + b'"}}',
    ],
)
async def test_ambiguous_or_malformed_compatibility_request_is_never_dispatched(tmp_path, raw):
    operator = broker(tmp_path)
    await operator.start()
    try:
        reader, writer = await asyncio.open_unix_connection(str(operator._path))
        try:
            writer.write(raw + b"\n")
            await writer.drain()
            reply = await asyncio.wait_for(reader.readline(), timeout=2)
            assert json.loads(reply)["ok"] is False
            assert operator._daemon.calls == 0
        finally:
            writer.close()
    finally:
        await operator.stop()


async def test_foreign_socket_peer_never_dispatches(monkeypatch, tmp_path):
    operator = broker(tmp_path)
    await operator.start()
    try:
        monkeypatch.setattr(
            "rosclaw.operatord.server.peer_credentials",
            lambda w: (f"user:local:{os.geteuid() + 1}", 123),
        )
        result = await operator_call(operator._path, "estop")
        assert not result["ok"]
        assert operator._daemon.calls == 0
    finally:
        await operator.stop()


@pytest.mark.parametrize("kind", ["permission", "duplicate", "stall", "partial", "link", "peer"])
async def test_compatibility_client_only_trusts_an_authenticated_bounded_response(
    tmp_path, kind, monkeypatch
):
    path = tmp_path / "broker"
    sent = []
    finished = asyncio.Event()

    async def respond(reader, writer):
        try:
            request = await reader.readline()
            if request:
                sent.append(request)
                if kind == "stall":
                    await reader.read()
                elif kind == "duplicate":
                    writer.write(b'{"ok":false,"ok":true}\n')
                elif kind == "partial":
                    writer.write(b'{"ok":true}')
                else:
                    writer.write(b'{"ok":true}\n')
                await writer.drain()
        finally:
            writer.close()
            finished.set()

    server = await asyncio.start_unix_server(respond, path=str(path))
    try:
        path.chmod(0o666 if kind == "permission" else 0o600)
        if kind == "link":
            (tmp_path / "alias").symlink_to(path)
            path = tmp_path / "alias"
        if kind == "peer":
            monkeypatch.setattr(
                "rosclaw.operator.transport.peer_credentials",
                lambda w: (f"user:local:{os.geteuid() + 1}", 123),
            )
        with pytest.raises(OSError):
            await asyncio.wait_for(operator_call(path, "estop", timeout_sec=0.1), timeout=2)
        if kind in ("permission", "peer", "link"):
            assert not sent
        else:
            await asyncio.wait_for(finished.wait(), timeout=2)
    finally:
        server.close()
        await server.wait_closed()
