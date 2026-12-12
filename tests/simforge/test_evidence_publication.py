"""Golden byte formats and publication failures in the actual report producers."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from rosclaw.simforge import cli, g1_feedback_validation, phase3_run, phase4_run


@pytest.mark.parametrize(
    ("publish", "ascii_only", "newline"),
    [
        (phase3_run._atomic_json, False, False),
        (g1_feedback_validation._atomic_json, True, True),
        (phase4_run._write_json, False, True),
        (cli._atomic_json, True, False),
    ],
)
def test_existing_format_and_valid_last_commit(tmp_path, publish, ascii_only, newline):
    report = tmp_path / "report.json"
    payload = {"位姿": [1.5, 2, -4], "confirmed": False}
    publish(report, payload)
    expected = json.dumps(payload, ensure_ascii=ascii_only, indent=2, sort_keys=True)
    original = (expected + ("\n" if newline else "")).encode()
    assert report.read_bytes() == original
    with pytest.raises(ValueError):
        publish(report, {"measurement": float("nan")})
    assert report.read_bytes() == original
    assert list(tmp_path.iterdir()) == [report]


def test_interleaved_publishers_have_independent_staging_files(tmp_path, monkeypatch):
    destination = tmp_path / "report.json"
    destination.write_text("{}")
    sentinel = tmp_path / "report.json.tmp"
    sentinel.write_text("other writer")
    barrier = Barrier(2, timeout=5)
    replace = os.replace

    def synchronize(source, target):
        barrier.wait()
        return replace(source, target)

    monkeypatch.setattr(os, "replace", synchronize)
    values = [{"sample": i, "data": str(i) * 100000} for i in range(2)]
    with ThreadPoolExecutor(max_workers=2) as workers:
        list(workers.map(lambda value: phase3_run._atomic_json(destination, value), values))
    assert json.loads(destination.read_bytes()) in values
    assert sentinel.read_text() == "other writer"
    assert set(tmp_path.iterdir()) == {destination, sentinel}


def test_failed_rename_does_not_publish_or_leave_a_partial_file(tmp_path, monkeypatch):
    report = tmp_path / "episode.json"
    report.write_text("original")

    def fail(*args):
        raise OSError("publication failed")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="publication failed"):
        phase3_run._atomic_json(report, {"value": 5})
    assert report.read_text() == "original"
    assert list(tmp_path.iterdir()) == [report]


def test_feedback_report_can_create_its_destination_directory(tmp_path):
    report = tmp_path / "evidence" / "out.json"
    g1_feedback_validation._atomic_json(report, {"passed": False})
    assert json.loads(report.read_text()) == {"passed": False}
