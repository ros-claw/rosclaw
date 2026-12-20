"""Revision-bound Limo workers and one-shot goal publication channel."""

from __future__ import annotations

import json
import re
import socket
import subprocess
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

PROTOCOL = "rosclaw.limo.dispatch.v2"
MAX_FRAME = 4096
PublicationAuthority = Callable[[str, str, str, Callable[[float], bool]], bool]
Grant = Callable[[Callable[[float], bool], str], bool]


def locked_worker_source(source: Path, revision: str, relative: Path, limit: int) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Invalid Limo worker revision")
    path = source / relative
    if path.resolve() != source.resolve() / relative or path.is_symlink():
        raise ValueError("Limo worker must be a checked-out regular file")
    try:
        if not path.is_file():
            raise ValueError("Limo worker is missing from the adapter")
        blob = subprocess.check_output(
            [
                "git",
                "--no-replace-objects",
                "-C",
                str(source),
                "show",
                f"{revision}:{relative.as_posix()}",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        if not blob or len(blob) > limit or path.read_bytes() != blob:
            raise ValueError("Limo worker does not match the locked revision")
        return blob.decode("utf-8")
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise ValueError("Limo worker could not be verified") from exc


class LimoDispatchChannel:
    def __init__(self, channel: socket.socket, action_id: str, generation: str):
        channel.setblocking(False)
        self._socket = channel
        self._identity = {
            "protocol": PROTOCOL,
            "action_id": action_id,
            "daemon_generation": generation,
        }
        self._buffer = bytearray()
        self._answered = False
        self.committed_goal: str | None = None

    @property
    def commit_possible(self) -> bool:
        return self.committed_goal is not None

    def poll(self, recorded_goal: Callable[[], str], grant: Grant) -> bool:
        if self._answered:
            return False
        try:
            chunk = self._socket.recv(MAX_FRAME + 1 - len(self._buffer))
        except BlockingIOError:
            return False
        except OSError:
            chunk = b""
        self._buffer.extend(chunk)
        if chunk and len(self._buffer) <= MAX_FRAME and b"\n" not in self._buffer:
            return False
        self._answered = True
        try:
            if not chunk or len(self._buffer) > MAX_FRAME or self._buffer.count(b"\n") != 1:
                return False
            if not self._buffer.endswith(b"\n"):
                return False
            request = decode_limo_json(self._buffer.decode("utf-8"), limit=MAX_FRAME)
            goal = recorded_goal()
            identity = {**self._identity, "ros_goal_id": goal}
            if request != {**identity, "type": "prepare"}:
                return False

            def send(expires: float) -> bool:
                reply = {**identity, "type": "commit", "expires_monotonic": expires}
                if self.commit_possible or expires <= time.monotonic() or not self._write(reply):
                    return False
                self.committed_goal = goal
                return True

            if grant(send, goal):
                return self.commit_possible
            if not self.commit_possible:
                self._write({**identity, "type": "reject"})
            return False
        except (ValueError, OSError):
            return False
        finally:
            with suppress(OSError):
                self._socket.shutdown(socket.SHUT_WR)

    def _write(self, frame: dict) -> bool:
        data = json.dumps(frame, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        if len(data) > MAX_FRAME:
            return False
        try:
            return self._socket.send(data) == len(data)
        except OSError:
            return False


def decode_limo_json(data: str, *, limit: int = 262_144) -> dict[str, Any]:
    """Accept just one unambiguous object that can survive a durable UTF-8 round trip."""
    if len(data) > limit or len(data.encode("utf-8")) > limit:
        raise ValueError("Worker output exceeded byte limit")
    try:
        value = json.loads(data, object_pairs_hook=_unique_pairs)
        if not isinstance(value, dict):
            raise ValueError("Expected a Limo JSON object")
        # Also catches overflow literals such as 1e999 and escaped lone surrogates.
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        return value
    except RecursionError as exc:
        raise ValueError("Limo JSON exceeds nesting limit") from exc


def _unique_pairs(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate Limo JSON keys")
    return result
