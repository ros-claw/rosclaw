"""Local Unix transport shared by the Operator Broker and its clients."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import stat
import struct
from pathlib import Path

from rosclaw.contracts.common import ValidationError
from rosclaw.utils.files import parse_json_object, private_directory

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


async def operator_call(
    socket_path: Path, method: str, params: dict | None = None, *, timeout_sec: float = 12.0
) -> dict:
    """One request to this UID's compatibility service. A lost reply is inconclusive."""
    body = (
        json.dumps(
            {"method": method, "params": params if params is not None else {}}, allow_nan=False
        ).encode()
        + b"\n"
    )
    if len(body) > MAX_REQUEST_BYTES:
        raise OSError("Operator request too large")
    try:
        async with asyncio.timeout(timeout_sec):
            with private_directory(socket_path.parent) as directory:
                meta = os.stat(socket_path.name, dir_fd=directory, follow_symlinks=False)
                if (
                    not stat.S_ISSOCK(meta.st_mode)
                    or stat.S_IMODE(meta.st_mode) != 0o600
                    or meta.st_uid != os.geteuid()
                ):
                    raise OSError("Unsafe operator socket")
            reader, writer = await asyncio.open_unix_connection(
                str(socket_path), limit=MAX_REQUEST_BYTES
            )
            try:
                if peer_credentials(writer)[0] != f"user:local:{os.geteuid()}":
                    raise OSError("Unexpected operator peer")
                writer.write(body)
                await writer.drain()
                line = await reader.readline()
                if not line.endswith(b"\n") or len(line) > MAX_REQUEST_BYTES:
                    raise OSError("Invalid operator response")
                return parse_json_object(line)
            finally:
                writer.close()
                await writer.wait_closed()
    except (ValueError, ValidationError, RecursionError) as exc:
        raise OSError("Invalid operator channel") from exc
