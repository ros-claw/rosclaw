"""Cancellable stdio for dedicated POSIX host processes.

The SDK owns JSON-RPC, protocol negotiation, tools and session lifespans.
Only the blocking file adapters are replaced on a host pipe.
"""
from __future__ import annotations

import asyncio
import os
import signal
import stat
import sys
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import IO, Any

from anyio import (
    AsyncFile,
    CancelScope,
    ClosedResourceError,
    create_task_group,
    current_time,
    sleep,
    wait_readable,
    wait_writable,
)
from mcp.server.stdio import stdio_server


def _pipes() -> bool:
    try:
        if sys.stdin.fileno() != 0 or sys.stdout.fileno() != 1:
            return False
        modes = [os.fstat(fd).st_mode for fd in (0, 1)]
    except (AttributeError, OSError, ValueError):
        return False
    return all(stat.S_ISFIFO(m) or stat.S_ISSOCK(m) for m in modes)


@contextmanager
def _host_pipe(fd: int, diversion: int, mode: str) -> Iterator[IO[str]]:
    """Keep the MCP channel private while tools and their children are running."""
    import fcntl

    backup = fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 3)
    with os.fdopen(backup, mode, encoding="utf-8") as wire:
        inheritable = os.get_inheritable(fd)
        blocking = os.get_blocking(fd)
        os.dup2(diversion, fd)
        try:
            os.set_blocking(backup, False)
            yield wire
        finally:
            os.set_blocking(backup, blocking)
            os.dup2(backup, fd, inheritable=inheritable)


class _HostOutput(AsyncFile[str]):
    """Write whole messages with cancellable backpressure, without buffering text."""

    def __init__(self, wire: IO[str], scope: CancelScope):
        super().__init__(wire)
        self._scope = scope

    async def write(self, b: str) -> int:
        remaining = memoryview(b.encode("utf-8"))
        fd = self.wrapped.fileno()
        while remaining:
            try:
                remaining = remaining[os.write(fd, remaining):]
            except BlockingIOError:
                await wait_writable(fd)
            except (BrokenPipeError, ConnectionResetError):
                self._scope.cancel()
                raise ClosedResourceError from None
        return len(b)

    async def flush(self) -> None:
        pass


class _HostInput(AsyncFile[str]):
    """Read a host pipe without leaving a thread blocked on a partial line."""

    async def __aiter__(self) -> AsyncIterator[str]:
        fd = self.wrapped.fileno()
        pending = bytearray()
        while True:
            await wait_readable(fd)
            try:
                block = os.read(fd, 65536)
            except BlockingIOError:
                continue
            except ConnectionResetError:
                return
            if not block:
                if pending:
                    yield pending.decode("utf-8", errors="replace")
                return
            for index, part in enumerate(block.split(b"\n")):
                if index:
                    yield pending.decode("utf-8", errors="replace")
                    pending.clear()
                pending.extend(part)


async def _watch_host_reader(fd: int, scope: CancelScope) -> None:
    """Stop on peer loss even when the last reply fitted in the pipe."""
    import select

    if not hasattr(select, "poll"):
        return
    watcher = select.poll()
    # With no requested events poll still reports ERR/HUP/NVAL. In particular,
    # a full pipe (slow host) is not a disconnect. Never block the event loop.
    watcher.register(fd, 0)
    while not watcher.poll(0):
        await sleep(0.1)
    scope.cancel()


async def serve_host(server: Any, fallback: Callable[[], Awaitable[None]]) -> None:
    """Drive the same MCP session over a cancellable pair of host pipes."""
    # The SDK's default readline runs in a worker thread and cannot be
    # cancelled while a host signals shutdown without closing the pipe.
    if os.name != "posix" or threading.current_thread() is not threading.main_thread():
        return await fallback()
    if not _pipes():
        return await fallback()

    loop = asyncio.get_running_loop()
    with (
        open(os.devnull, "rb") as empty,
        _host_pipe(0, empty.fileno(), "r") as incoming,
        _host_pipe(1, 2, "w") as outgoing,
        CancelScope() as scope,
    ):
        previous = {}
        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous[signum] = signal.getsignal(signum)
                loop.add_signal_handler(signum, scope.cancel)
            async with create_task_group() as monitors:
                monitors.start_soon(_watch_host_reader, outgoing.fileno(), scope)
                async with stdio_server(
                    stdin=_HostInput(incoming), stdout=_HostOutput(outgoing, scope),
                ) as (reader, writer):
                    await server.run(reader, writer, server.create_initialization_options())
                    # On EOF let queued writes drain for at most one second.
                    scope.deadline = current_time() + 1.0
                monitors.cancel_scope.cancel()
        finally:
            for signum, handler in previous.items():
                loop.remove_signal_handler(signum)
                signal.signal(signum, handler)
