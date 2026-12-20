"""Verify the bytes identified by camera observations and their receipts."""

from __future__ import annotations

import hashlib
import io
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from rosclaw.utils.files import regular_file

# Bound both compressed inputs and decoder allocations before opening a PNG.
MAX_PNG_BYTES = 32 * 1024 * 1024
PNG_CHUNK_BYTES = 512 * 1024
_MAX_PIXELS = 4096 * 2160
_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
_IEND = b"\x00\x00\x00\x00IEND\xaeB\x60\x82"


def decode_png(data: bytes, name: str, size: tuple[int, int], *, pixels: bool = False) -> bytes:
    """Check one bounded RGB or depth plane, optionally returning RGB8 or uint16 LE."""
    from PIL import Image

    if (
        name not in ("color", "depth")
        or len(data) > MAX_PNG_BYTES
        or rgbd_dimensions({"width": size[0], "height": size[1], "aligned": True}) is None
        or not data.startswith(_PNG)
        or not data.endswith(_IEND)
        or data[24:26] != (b"\x08\x02" if name == "color" else b"\x10\x00")
        or (int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")) != size
    ):
        raise ValueError(f"Invalid RGB-D {name} PNG header, dimensions or end marker")
    stream = io.BytesIO(data)
    try:
        with Image.open(stream, formats=["PNG"]) as image:
            image.verify()
            # Pillow verifies through the IEND type. Its CRC must be the last four bytes.
            if stream.tell() != len(data) - 4:
                raise ValueError(f"Unexpected data after {name} PNG")
        with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
            if image.size != size or getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"Expected a single {name} frame")
            image.load()
            if name == "depth" and image.getbbox() is None:
                raise ValueError("No depth samples")
            if not pixels:
                return b""
            if name == "depth" and image.mode == "I":
                # Pillow 10 may expose 16-bit grayscale PNGs as 32-bit integer images.
                return image.convert("I;16").tobytes()
            if image.mode != ("I;16" if name == "depth" else "RGB"):
                raise ValueError(f"Unexpected {name} channel layout")
            return image.tobytes()
    except (OSError, SyntaxError, EOFError, RuntimeError, IndexError, TypeError) as exc:
        raise ValueError(f"Undecodable RGB-D {name} PNG") from exc


def capture_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.year in (1, 9999):
        return None
    return parsed


def rgbd_dimensions(metrics: Any) -> tuple[int, int] | None:
    """Validate the dimensions claimed by a capture, receipt or verification report."""
    if not isinstance(metrics, dict) or metrics.get("aligned") is not True:
        return None
    width, height = metrics.get("width"), metrics.get("height")
    if not (
        type(width) is int
        and type(height) is int
        and 0 < width <= 4096
        and 0 < height <= 4096
        and width * height <= _MAX_PIXELS
    ):
        return None
    return width, height


def verify_rgbd(
    directory: Path,
    metrics: dict[str, Any],
    *,
    window: tuple[datetime, datetime] | None = None,
    planes: dict[str, bytes] | None = None,
) -> dict[str, str]:
    """Decode both planes and hash the same bytes, without following links."""
    dimensions = rgbd_dimensions(metrics)
    if dimensions is None:
        raise ValueError("Invalid RGB-D dimensions")
    hashes = {}
    for name in ("color", "depth"):
        with regular_file(directory / f"{name}.png", None) as (handle, size):
            info = os.fstat(handle.fileno())
            if info.st_nlink != 1 or not 0 < size <= MAX_PNG_BYTES:
                raise ValueError(f"Invalid RGB-D {name} file size or link count")
            if window:
                modified = datetime.fromtimestamp(info.st_mtime, UTC)
                tolerance = timedelta(seconds=5)
                if window[0] - modified > tolerance or modified - window[1] > tolerance:
                    raise ValueError(f"{name} artifact timestamp is outside the execution window")
            data = handle.read(size + 1)
            if len(data) != size:
                raise ValueError(f"Incomplete RGB-D {name} file")
            decode_png(data, name, dimensions)
            hashes[name] = "sha256:" + hashlib.sha256(data).hexdigest()
            if planes is not None:
                planes[name] = data
    return hashes
