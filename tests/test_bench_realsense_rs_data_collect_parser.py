"""Tests for ``rosclaw bench realsense`` and the rs-data-collect parser."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from rosclaw.bench.realsense import bench_realsense, parse_rs_data_collect
from rosclaw.cli import cmd_bench_realsense


class TestBenchRealSenseRsDataCollectParser:
    """Phase I rs-data-collect parser tests."""

    def test_parse_json_lines(self):
        stdout = json.dumps(
            {
                "color_frames": 120,
                "depth_frames": 120,
                "fps": 30.0,
                "drops": 0,
                "usb_mode": "USB3",
            }
        )
        result = parse_rs_data_collect(stdout)
        assert result["color_frames"] == 120
        assert result["depth_frames"] == 120
        assert result["fps"] == 30.0
        assert result["drops"] == 0
        assert result["usb_mode"] == "USB3"
        assert result["degraded"] is False

    def test_parse_human_readable_output(self):
        stdout = """
        color frames: 95
        depth frames: 95
        FPS: 23.75
        Drops: 5
        USB mode: USB2
        """
        result = parse_rs_data_collect(stdout)
        assert result["color_frames"] == 95
        assert result["depth_frames"] == 95
        assert result["fps"] == 23.75
        assert result["drops"] == 5
        assert result["usb_mode"] == "USB2"
        assert result["degraded"] is True

    def test_parse_empty_output_marks_condition_unknown(self):
        result = parse_rs_data_collect("")
        assert result["color_frames"] == 0
        assert result["depth_frames"] == 0
        assert result["degraded"] is None


class TestBenchRealSenseNoStub:
    """Recorded observations cannot imply permission to open a camera."""

    def test_no_input_is_a_structured_failure_without_any_hardware_call(
        self, tmp_path, monkeypatch, capsys
    ):
        import sys

        class Trap:
            attempts = 0

            def __getattr__(self, key):
                self.attempts += 1
                raise RuntimeError("unexpected camera access")

        import subprocess

        camera = Trap()
        monkeypatch.setitem(sys.modules, "pyrealsense2", camera)
        monkeypatch.setattr(subprocess, "run", lambda *a, **kw: camera.subprocess)
        args = SimpleNamespace(duration=0.1, output=str(tmp_path), json=True)
        code = cmd_bench_realsense(args)
        assert camera.attempts == 0
        assert code != 0
        report = json.loads(capsys.readouterr().out)
        assert report["ok"] is False and report["errors"] == ["INPUT_REQUIRED"]
        assert report["physical_execution"] is False
        assert report == json.loads((tmp_path / "report.json").read_text())

    def test_cli_reports_exact_private_offline_input(self, tmp_path, capsys):
        import hashlib
        import stat

        raw = tmp_path / "input"
        raw.write_bytes(b'{"color_frames": 21,"depth_frames": 20,"elapsed_s": 1.0}')
        args = SimpleNamespace(duration=None, output=str(tmp_path), input=str(raw), json=True)
        assert cmd_bench_realsense(args) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["schema_version"] == "rosclaw.bench.realsense.v2"
        assert report["status"] == "analyzed"
        assert report["execution_mode"] == "REPLAY"
        assert report["usable_for_real_execution"] is False
        assert report["source_sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
        assert report["drops"] is None and report["aggregate"]["drop_count"] is None
        saved = tmp_path / "report.json"
        assert report == json.loads(saved.read_bytes())
        assert stat.S_IMODE(saved.stat().st_mode) == 0o600

    def test_cli_text_and_legacy_duration(self, tmp_path, capsys):
        raw = tmp_path / "input"
        raw.write_text("color frames: 22\ndepth frames: 22\n")
        args = SimpleNamespace(duration=2, output=str(tmp_path), input=str(raw), json=False)
        assert cmd_bench_realsense(args) == 0
        output = capsys.readouterr().out
        assert "offline" in output.lower() and "11" in output
        report = json.loads((tmp_path / "report.json").read_bytes())
        assert report["elapsed_source"] == "operator"

    @pytest.mark.parametrize("kind", ["symlink", "fifo", "oversize", "missing", "invalid_bytes"])
    def test_invalid_sources_yield_no_observations(self, tmp_path, kind):
        import os

        source = tmp_path / "input"
        if kind == "symlink":
            target = tmp_path / "record"
            target.write_text('{"color_frames":4,"depth_frames":4}')
            source.symlink_to(target)
        elif kind == "fifo":
            os.mkfifo(source)
        elif kind == "oversize":
            with source.open("wb") as stream:
                stream.truncate(8 * 1024 * 1024 + 1)
        elif kind == "invalid_bytes":
            source.write_bytes(b"\xff\x00")
        report = bench_realsense(1, tmp_path, input_path=source)
        assert report["ok"] is False and report["errors"]
        assert report["status"] == "failed"
        assert report["aggregate"]["total_frame_count"] == 0

    def test_input_cannot_be_replaced_or_reused_as_output(self, tmp_path, capsys):
        source = tmp_path / "report.json"
        original = b'{"color_frames":4,"depth_frames":4}'
        source.write_bytes(original)
        args = SimpleNamespace(input=str(source), output=str(tmp_path), duration=1, json=True)
        assert cmd_bench_realsense(args) != 0
        assert json.loads(capsys.readouterr().out)["ok"] is False
        assert source.read_bytes() == original

    def test_output_directory_alias_refused(self, tmp_path, capsys):
        source = tmp_path / "input"
        source.write_text("color frames: 22\ndepth frames: 22\n")
        other = tmp_path / "other"
        other.mkdir()
        directory = tmp_path / "output"
        directory.symlink_to(other)
        args = SimpleNamespace(input=str(source), output=str(directory), duration=1, json=True)
        assert cmd_bench_realsense(args) != 0
        assert json.loads(capsys.readouterr().out)["errors"] == ["REPORT_WRITE_FAILED"]
        assert not list(other.iterdir())
