"""Exercise the stdio transport without process-wide signal or FD changes."""
import asyncio
import os

import pytest

from rosclaw.mcp.stdio import _host_pipe, _HostInput


async def test_fragmented_utf8_and_multiple_lines_are_kept_intact():
    reader, writer = os.pipe()
    with os.fdopen(reader, "r") as stream, os.fdopen(writer, "wb", buffering=0) as sink:
        lines = aiter(_HostInput(stream))
        first = asyncio.create_task(anext(lines))
        sink.write(b"\xe8")
        await asyncio.sleep(0)
        assert not first.done()
        sink.write(b"\xbd\xae\nsecond\r\nlast")
        sink.close()
        assert await asyncio.wait_for(first, 2) == "轮"
        assert [line async for line in lines] == ["second\r", "last"]


def test_private_descriptor_is_restored_even_if_transport_fails():
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb", buffering=0) as source, os.fdopen(writer, "wb", buffering=0) as sink:
        sink.write(b"request")
        with (
            open(os.devnull, "rb") as empty,
            pytest.raises(RuntimeError, match="disconnect"),
            _host_pipe(reader, empty.fileno(), "r") as wire,
        ):
            assert not os.get_inheritable(wire.fileno())
            assert not os.get_blocking(wire.fileno())
            assert source.read(1) == b""
            raise RuntimeError("disconnect")
        assert os.get_blocking(reader)
        assert not os.get_inheritable(reader)
        assert source.read(7) == b"request"
