"""Read one logical recording in JsonlWriter order, including its active tail."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NoReturn


def recording_lines(path: Path) -> Iterator[tuple[Path, int, str]]:
    """Check segment numbering before yielding the first line."""
    parts = [part for part in path.parent.glob(path.name + ".*") if part.suffix[1:].isdigit()]
    parts.sort(key=lambda part: int(part.suffix[1:]))
    for index, part in enumerate(parts, start=1):
        if part.name != f"{path.name}.{index:03d}":
            raise ValueError(f"missing or misnumbered recording segment {index:03d}")
    for part in [*parts, path]:
        with part.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                yield part, number, line


def _reject_nonfinite(value: str) -> NoReturn:
    raise ValueError(f"non-finite JSON number {value}")


_STRICT_DECODER = json.JSONDecoder(parse_constant=_reject_nonfinite)


def iter_recording_events(
    path: Path, *, on_line: Callable[[bytes], object] | None = None, strict_numbers: bool = True
) -> Iterator[dict[str, Any]]:
    """Optionally hash the input as it is read, independent of segment boundaries."""
    decode = _STRICT_DECODER.decode if strict_numbers else json.loads
    for part, number, line in recording_lines(path):
        if on_line is not None:
            on_line(line.encode())
        try:
            event = decode(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{part.name} line {number}: invalid JSON") from exc
        if not isinstance(event, dict):
            raise ValueError(f"{part.name} line {number}: event is not an object")
        yield event
