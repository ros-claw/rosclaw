"""Pressure tests only use local sockets and synthetic drivers."""

from __future__ import annotations

import asyncio
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from rosclaw.daemon.client import DaemonClient, DaemonUnavailableError
from rosclaw.daemon.protocol import encode_frame, receive_frame
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.mcp.tools import _audit
from tests.daemon.test_cli import _runtime
from tests.daemon.test_stop_surfaces import Driver, invoke


def test_saturated_listener_reserves_capacity_only_for_stop(tmp_path):
    runtime = _runtime()
    driver = Driver()
    runtime.register_driver("arm", driver)
    server = RosclawDaemon(
        service=DaemonControlPlane(runtime=runtime),
        socket_path=tmp_path / "busy.sock",
        max_clients=1,
        request_timeout_sec=5,
    )
    server.start()
    try:
        with socket.socket(socket.AF_UNIX) as idle:
            idle.connect(str(server.socket_path))
            client = DaemonClient(socket_path=server.socket_path, timeout_sec=0.5)
            for method in ("runtime.status", "runtime.shutdown", "runtime.arm", "action.request"):
                with pytest.raises(DaemonUnavailableError):
                    client.call(method)
            reason = "立即停止🚧" * 200
            result = client.emergency_stop(reason)
            assert result["stopped"] is True and result["reason"] == reason
            assert driver.calls == 1
            assert result["authenticated_peer"]["pid"] == os.getpid()
            assert server._client_threads  # first connection still open
    finally:
        server.stop()


def test_small_fragments_cannot_extend_the_deadline_of_one_frame():
    sending, receiving = socket.socketpair()
    with sending, receiving:
        receiving.settimeout(0.18)
        frame = encode_frame({"body": "text"})

        def slow():
            for chunk in (frame[:2], frame[2:5], frame[5:8], frame[8:]):
                sending.sendall(chunk)
                time.sleep(0.09)

        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(slow)
            with pytest.raises(TimeoutError):
                receive_frame(receiving)
            assert receiving.gettimeout() == pytest.approx(0.18)


def test_mcp_stop_is_independent_of_busy_default_pool(tmp_path, monkeypatch):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    arrived = threading.Event()
    busy = threading.Event()
    release = threading.Event()

    def hold():
        busy.set()
        release.wait(5)

    class Client:
        def emergency_stop(self, reason, *, source):
            arrived.set()
            return {"reason": reason, "requested_source": source}

    async def exercise():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        blocker = loop.run_in_executor(None, hold)
        try:
            assert busy.wait(1)
            result = await asyncio.wait_for(invoke(Client()), timeout=1)
            assert arrived.is_set()
            assert result["ok"] is False  # absent observation
        finally:
            release.set()
            await blocker

    asyncio.run(exercise())


async def test_slow_audit_storage_never_holds_the_event_loop_or_a_stop_reply(monkeypatch):
    from rosclaw.mcp import tools

    release = threading.Event()
    slow = threading.Event()

    def blocked(*args):
        slow.set()
        release.wait(2)

    class Client:
        def emergency_stop(self, reason, *, source):
            return {"reason": reason, "requested_source": source}

    monkeypatch.setattr(tools, "_audit", blocked)
    try:
        begin = time.monotonic()
        response = await invoke(Client())
        assert slow.is_set()
        assert time.monotonic() - begin < 1.0
        assert response["ok"] is False
    finally:
        release.set()


async def test_cancelled_stop_keeps_slot_until_rpc_finishes(monkeypatch):
    from rosclaw.daemon.client import DaemonUnavailableError
    from rosclaw.mcp.adapters import safety_client

    occupied = threading.BoundedSemaphore(1)
    monkeypatch.setattr(safety_client, "_STOP_SLOTS", occupied)
    started = threading.Event()
    finish = threading.Event()
    done = threading.Event()

    def block():
        started.set()
        finish.wait(5)
        done.set()
        return {}

    operation = asyncio.create_task(safety_client.run_stop(block))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        operation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await operation
        with pytest.raises(DaemonUnavailableError) as err:
            await safety_client.run_stop(dict)
        assert err.value.code == "STOP_BUSY"
    finally:
        finish.set()
    assert await asyncio.to_thread(occupied.acquire, timeout=1)
    assert done.is_set()
    occupied.release()
    assert await safety_client.run_stop(dict) == {}


@pytest.mark.parametrize("kind", ["directory_alias", "hardlink", "fifo"])
def test_audit_sink_cannot_redirect_or_block_stop(tmp_path, monkeypatch, kind):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    folder = tmp_path / "logs/mcp"
    folder.parent.mkdir()
    target = tmp_path / "unrelated"
    target.mkdir()
    sentinel = target / "audit.jsonl"
    sentinel.write_text("retain")
    original_mode = target.stat().st_mode
    sink = folder / "audit.jsonl"
    if kind == "directory_alias":
        folder.symlink_to(target)
    else:
        folder.mkdir()
        if kind == "hardlink":
            os.link(sentinel, sink)
        else:
            os.mkfifo(sink)
    worker = threading.Thread(
        target=_audit, args=("trace", "emergency_stop", {}, {"ok": False}, 0), daemon=True
    )
    worker.start()
    worker.join(1)
    if worker.is_alive() and kind == "fifo":
        with os.fdopen(os.open(sink, os.O_NONBLOCK | os.O_RDONLY), "rb"):
            worker.join(1)
        pytest.fail("audit waited on a pipe reader")
    assert not worker.is_alive()
    assert sentinel.read_text() == "retain"
    assert target.stat().st_mode == original_mode
