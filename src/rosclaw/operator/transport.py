"""Local Unix transport shared by the Operator Broker and its clients."""

from __future__ import annotations

import asyncio
import json
import socket
import struct
from pathlib import Path

from rosclaw.contracts.common import ValidationError

# Bound each JSONL request before dispatch.
MAX_REQUEST_BYTES = 256 * 1024


def peer_credentials(conn: asyncio.StreamWriter) -> tuple[str, int]:
    """SO_PEERCRED → (user:local:<uid>, pid)。取不到时 fail closed。"""
    sock = conn.get_extra_info("socket")
    if sock is None:
        raise ValidationError("peer identity unavailable")
    try:
        creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
        pid, uid, _ = struct.unpack("3i", creds)
        return f"user:local:{uid}", pid
    except (AttributeError, OSError) as exc:
        raise ValidationError(f"peer identity unavailable: {exc}") from exc


async def operator_call(socket_path: Path, method: str, params: dict | None = None) -> dict:
    """Client helper（TUI/CLI 共用）：一次 JSONL 请求。"""
    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    try:
        writer.write(
            json.dumps({"method": method, "params": params or {}}, ensure_ascii=False).encode()
            + b"\n"
        )
        await writer.drain()
        line = await reader.readline()
        return json.loads(line)  # type: ignore[no-any-return]
    finally:
        writer.close()
        await writer.wait_closed()
