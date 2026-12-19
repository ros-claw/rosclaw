"""Optional chunk ranges bound to the immutable Practice fact at offline import."""

from __future__ import annotations

import hashlib
import os
import re
import struct
from collections.abc import Callable
from itertools import pairwise
from typing import Any, BinaryIO

_MAX_ENTRIES = 16384
_PREFIX = struct.Struct("<BQ")
# MCAP opcode 0x06, followed by start/end time, decoded size, CRC, codec and data length.
_CHUNK = 0x06
_CHUNK_HEADER = struct.Struct("<QQQII")
_MIN_SIZE = _PREFIX.size + _CHUNK_HEADER.size + 8


def build_chunk_index(
    source: BinaryIO,
    digest: str,
    *,
    expected_event_count: int,
    on_message: Callable[[bytes, int, int], None] | None = None,
) -> list[list[Any]]:
    """Index the single-channel MCAP format emitted by the Practice writer."""
    try:
        from mcap.exceptions import McapError
        from mcap.records import Channel, Chunk, Message
        from mcap.stream_reader import StreamReader
        from zstandard import ZstdError
    except ImportError as exc:
        raise ValueError("install rosclaw[recording] to index recording windows") from exc

    from rosclaw.sandbox.replay_analysis import _MAX_CHUNK_BYTES, _chunk_items, _is_practice_channel

    rows: list[list[Any]] = []
    message_count = 0
    channel = None
    before = os.fstat(source.fileno())
    try:
        for record in StreamReader(
            source, emit_chunks=True, validate_crcs=True, record_size_limit=_MAX_CHUNK_BYTES
        ).records:
            if isinstance(record, Message):
                raise ValueError("unframed MCAP message")
            if not isinstance(record, Chunk):
                continue
            if len(rows) >= _MAX_ENTRIES:
                raise ValueError("too many chunks for one Practice fact")
            size = _MIN_SIZE + len(record.compression.encode()) + len(record.data)
            offset = source.tell() - size
            raw = os.pread(source.fileno(), size, offset)
            if len(raw) != size or _PREFIX.unpack_from(raw) != (_CHUNK, size - _PREFIX.size):
                raise ValueError("invalid chunk boundary")
            times = []
            for item in _chunk_items(record):
                if isinstance(item, Channel):
                    if not _is_practice_channel(item) or (channel and channel != item):
                        raise ValueError("expected one Practice channel")
                    channel = item
                if isinstance(item, Message):
                    if not channel or channel.id != item.channel_id:
                        raise ValueError("unknown Practice channel")
                    if on_message is not None:
                        on_message(item.data, item.log_time, item.sequence)
                    times.append(item.log_time)
            if not times:
                raise ValueError("empty Practice chunk")
            message_count += len(times)
            rows.append(
                [
                    min(times),
                    max(times),
                    offset,
                    size,
                    record.uncompressed_size,
                    hashlib.sha256(raw).hexdigest(),
                ]
            )
    except (McapError, ZstdError, struct.error, OverflowError, EOFError) as exc:
        raise ValueError("invalid MCAP recording") from exc
    if message_count != expected_event_count:
        raise ValueError("MCAP event count disagrees with recording catalog")
    source.seek(0)
    actual = hashlib.file_digest(source, "sha256").hexdigest()
    after = os.fstat(source.fileno())
    if not rows or before.st_ctime_ns != after.st_ctime_ns or actual != digest:
        raise ValueError("recording changed during indexing or has no chunks")
    validate_chunk_index({"chunks_v1": rows, "size_bytes": after.st_size})
    return rows


def validate_chunk_index(asset: dict[str, Any]) -> None:
    rows = asset["chunks_v1"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= _MAX_ENTRIES:
        raise ValueError("invalid recording chunk index")
    last = 8
    for row in rows:
        if not isinstance(row, list) or len(row) != 6 or not all(type(x) is int for x in row[:5]):
            raise ValueError("invalid recording chunk entry")
        start, end, offset, size, decoded, digest = row
        if not (
            0 <= start <= end < 2**64
            and last <= offset
            and size >= _MIN_SIZE
            and decoded > 0
            and offset + size <= asset["size_bytes"]
            and isinstance(digest, str)
            and re.fullmatch("[0-9a-f]{64}", digest)
        ):
            raise ValueError("invalid recording chunk range")
        last = offset + size


def discovery_window(asset: dict[str, Any], end_ns: int, limit: int) -> tuple[int, int | None]:
    """Find a page start and inclusive earlier cursor without reading any payload."""
    if "chunks_v1" not in asset:
        if asset["size_bytes"] > limit:
            raise OverflowError("stream discovery requires an index for large recordings")
        return 0, None
    validate_chunk_index(asset)
    chunks = asset["chunks_v1"]
    # Include the channel definition once. A timestamp shared by adjacent
    # chunks must stay on the same page, even if that means a smaller page.
    remaining = limit - max(chunks[0][3:5])
    if remaining < 0:
        raise OverflowError("channel chunk exceeds budget")
    if any(a[1] > b[0] for a, b in pairwise(chunks)):
        raise ValueError("recording chunk times regress")
    latest = -1
    for start, end, _, size, decoded, _ in reversed(chunks[1:]):
        if start > end_ns:
            continue
        remaining -= max(size, decoded)
        if remaining < 0:
            if end >= latest:
                raise OverflowError("recording timestamp exceeds budget")
            return end + 1, end
        latest = max(latest, min(end_ns, end))
    return 0, None


def read_chunks(
    source: BinaryIO, asset: dict[str, Any], start_ns: int, end_ns: int, limit: int
) -> list[bytes]:
    validate_chunk_index(asset)
    if os.fstat(source.fileno()).st_size != asset["size_bytes"]:
        raise ValueError("recording size changed")
    # The first chunk defines the channel for all following messages.
    selected = []
    for i, (start, end, offset, size, decoded, digest) in enumerate(asset["chunks_v1"]):
        if i and (end < start_ns or start > end_ns):
            continue
        limit -= max(size, decoded)
        if limit < 0:
            raise OverflowError("recording window exceeds budget")
        selected.append((offset, size, decoded, digest))

    # Check the entire window before loading even its channel definition.
    chunks = []
    for offset, size, decoded, digest in selected:
        raw = os.pread(source.fileno(), size, offset)
        if (
            len(raw) != size
            or hashlib.sha256(raw).hexdigest() != digest
            or _PREFIX.unpack_from(raw) != (_CHUNK, size - _PREFIX.size)
            or _CHUNK_HEADER.unpack_from(raw, _PREFIX.size)[2] != decoded
        ):
            raise ValueError("recording chunk integrity error")
        chunks.append(raw)
    return chunks
