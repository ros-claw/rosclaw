"""Tests for JsonlWriter."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from rosclaw.practice.storage.events import iter_recording_events
from rosclaw.practice.writers.jsonl_writer import JsonlWriter


def test_write_creates_file():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "events.jsonl"
        writer = JsonlWriter(path)
        writer.write({"event": 1})
        writer.close()
        assert path.exists()
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["event"] == 1


def test_multiple_records():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "events.jsonl"
        with JsonlWriter(path) as writer:
            for i in range(3):
                writer.write({"i": i})
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 3
        assert [json.loads(line)["i"] for line in lines] == [0, 1, 2]


@pytest.mark.parametrize("bad", [
    object(), {"payload": {1: "other", "1": "mine"}}, {"value": object()},
    {"value": float("nan")}, {"value": float("inf")},
])
def test_invalid_records_cannot_corrupt_the_next_offset(tmp_path, bad):
    path = tmp_path / "events.jsonl"
    with JsonlWriter(path) as writer:
        writer.write({"ok": True})
        prior = writer.bytes_written
        for write in (writer.write, writer.write_atomic):
            with pytest.raises((ValueError, TypeError)):
                write(bad)
            assert writer.bytes_written == prior
        assert writer.write({"ok": False}) == prior
    assert list(iter_recording_events(path)) == [{"ok": True}, {"ok": False}]


def test_quality_diagnostics_can_report_nan_but_cannot_choose_an_identity(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text('{"task_id":"wrong","task_id":"right","sensor":NaN}\n')
    with pytest.raises(ValueError, match="line 1"):
        list(iter_recording_events(path, strict_numbers=False))


def test_rotation():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "events.jsonl"
        writer = JsonlWriter(path, rotate_mb=0.001)  # ~1KB
        for _ in range(100):
            writer.write({"payload": "x" * 100})
        writer.close()
        assert path.exists()
        rotated = list(Path(tmp).glob("events.jsonl.*"))
        assert len(rotated) >= 1


def test_write_atomic():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "meta.jsonl"
        writer = JsonlWriter(path)
        writer.write_atomic({"meta": True})
        writer.close()
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert json.loads(lines[0])["meta"] is True


def test_offsets_follow_the_actual_utf8_append(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "events.jsonl"
    path.write_bytes(b"{}\n")
    records = [{"frame": f"雷达-{i}"} for i in range(100)]
    writer = JsonlWriter(path)
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            offsets = list(pool.map(writer.write, records))
    finally:
        writer.close()
    with path.open("rb") as raw:
        for offset, expected in zip(offsets, records, strict=True):
            raw.seek(offset)
            assert json.loads(raw.readline()) == expected
