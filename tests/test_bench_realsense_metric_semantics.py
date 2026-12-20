"""Verify RealSense bench report exposes stream-level metrics."""

from __future__ import annotations

import json

import pytest

from rosclaw.bench.realsense import bench_realsense, parse_rs_data_collect


class TestBenchRealSenseMetricSemantics:
    """P2 bench metric semantics verification."""

    def test_parser_includes_stream_and_aggregate_fields(self):
        stdout = json.dumps(
            {
                "color_frames": 120,
                "depth_frames": 130,
                "fps": 25.0,
                "drops": 2,
                "usb_mode": "USB3",
            }
        )
        result = parse_rs_data_collect(stdout)
        assert "streams" in result
        assert "aggregate" in result
        assert result["streams"]["color"]["frame_count"] == 120
        assert result["streams"]["depth"]["frame_count"] == 130
        assert result["aggregate"]["total_frame_count"] == 250
        assert result["aggregate"]["drop_count"] == 2

    def test_elapsed_overrides_requested_duration_and_global_fps(self, tmp_path):
        source = tmp_path / "record"
        source.write_text(
            json.dumps({"color_frames": 50, "depth_frames": 60, "fps": 31, "elapsed_s": 2.0})
        )
        report = bench_realsense(4.0, tmp_path, input_path=source)
        assert report["streams"]["color"]["fps"] == 25.0
        assert report["streams"]["depth"]["fps"] == 30.0
        assert report["aggregate"]["average_fps"] == 27.5
        assert report["aggregate"]["total_frame_count"] == 110
        assert report["elapsed_source"] == "record"
        assert report["duration_requested_sec"] == 4.0
        assert report["fps"] == 31
        assert report["streams"]["color"]["drop_rate"] is None
        assert report == json.loads((tmp_path / "report.json").read_text())

    def test_missing_time_cannot_populate_per_stream_rates(self):
        result = parse_rs_data_collect('{"fps": 30, "color_frames": 60, "depth_frames": 50}')
        assert result["aggregate"]["average_fps"] is None
        assert result["streams"]["depth"]["fps"] is None
        assert result["degraded"] is None

    def test_device_degradation_cannot_be_erased_by_usb_mode(self):
        for usb, flag in (("USB3", True), ("USB2.1", False)):
            result = parse_rs_data_collect(json.dumps({"usb_mode": usb, "degraded": flag}))
            assert result["degraded"] is True

    @pytest.mark.parametrize("duration", [None, 0, -3, False, float("nan"), float("inf")])
    def test_invalid_or_missing_time_cannot_be_accepted(self, tmp_path, duration):
        source = tmp_path / "record"
        source.write_text("color frames: 7\ndepth frames: 6")
        report = bench_realsense(duration, tmp_path, input_path=source)
        assert report["ok"] is False and report["errors"]
        json.dumps(report, allow_nan=False)

    @pytest.mark.parametrize(
        "data",
        [
            "",
            "camera missing",
            "color frames: 7",
            "depth frames: 7",
            "color frames: 0\ndepth frames: 2",
            "color frames: -7\ndepth frames: 2",
            "color frames: 7.1\ndepth frames: 2",
            "color 640 x 480\ndepth 640 x 480",
            "color frames: 7\ndepth frames: 2\ndrops: -1",
            "color frames: 7\ndepth frames: 2\nFPS: 4.5.6",
            "color frames: 7\ndepth frames: 2\nFPS: -1",
            "color frames: 7\ndepth frames: 2\ncolor frames: 13",
            '{"color_frames":2,"depth_frames":4,"drops":true}',
            '{"color_frames":2,"depth_frames":4,"ok":false}',
            '{"color_frames":2,"depth_frames":4,"errors":["timeout"]}',
            '{"color_frames":2,"depth_frames":4,"elapsed_s":1e308}',
            '{"color_frames":2,"depth_frames":4,"fps":1e999}',
            '{"color_frames":2,"depth_frames":4,"fps":NaN}',
            '{"color_frames":2,"depth_frames":4,"degraded":"false"}',
            '{"color_frames":2,"depth_frames":4,"drops":-1}',
            '{"color_frames":2,"depth_frames":4,"drops":0,"drops":2}',
            '{"color_frames":2,"depth_frames":4,"elapsed_s":-1}',
            '{"color_frames":2,"depth_frames":4,"elapsed_s":1e-320}',
            '{"color_frames":2,"depth_frames":4,"color_arrivals_s":[1.0]}',
            '{"color_frames":2,"depth_frames":4,"color_arrivals_s":[0.2, 0.1]}',
            '{"color_frames":2,"depth_frames":4,"color_arrivals_s":[0.2, 0.2]}',
            '{"color_frames":2,"depth_frames":4,"color_arrivals_s":[0.2, 2.1]}',
            '{"color_frames":true,"depth_frames":4}',
            '{"color_frames":-1,"depth_frames":4}',
            '{"color_frames":2.2,"depth_frames":4}',
            '{"color_frames":"2","depth_frames":4}',
            '{"color_frames":2,"depth_frames":4}\n{"color_frames":22,"depth_frames":14}',
            '{"color_frames":2,"depth_frames":4}\ncolor frames: 1',
        ],
    )
    def test_bad_or_partial_input_cannot_pass(self, tmp_path, data):
        source = tmp_path / "input"
        source.write_text(data)
        result = bench_realsense(2, tmp_path, input_path=source)
        assert not result["ok"] and result["errors"]
        assert result["physical_execution"] is False
        assert result == json.loads((tmp_path / "report.json").read_bytes())

    def test_recorded_arrivals_assess_window_edges_without_fabricating_drops(self, tmp_path):
        source = tmp_path / "input"
        source.write_text(
            json.dumps(
                {
                    "color_frames": 3,
                    "depth_frames": 2,
                    "color_arrivals_s": [1.1, 1.2, 1.3],
                    "depth_arrivals_s": [0.3, 1.7],
                    "elapsed_s": 3.0,
                    "target_fps": 10.0,
                }
            )
        )
        result = bench_realsense(None, tmp_path, input_path=source)
        color = result["streams"]["color"]
        assert result["ok"] and result["degraded"]
        assert color["drop_rate"] == 0.9
        assert color["max_gap_ms"] == 1700
        assert color["jitter_ms"] == 0
        assert result["streams"]["depth"]["max_gap_ms"] == 1400
        assert result["aggregate"]["drop_count"] is None

    def test_p99_nearest_rank_and_boundary_of_missing_seconds(self):
        from rosclaw.bench.realsense import _interval_stats

        times = [i / 100 for i in range(100)] + [2.0]
        stats = _interval_stats(times, elapsed=2.0)
        assert stats["inter_frame_p99_ms"] == 10.0
        assert stats["max_gap_ms"] == 1010.0
        assert _interval_stats([0.1], 3.0)["max_gap_ms"] == 2900.0


def test_interval_stats_reports_acceptance_fields() -> None:
    """RS-01 acceptance fields: drop rate, P99, max gap, jitter."""
    from rosclaw.bench.realsense import _interval_stats

    # 10 frames at perfect 30 fps over 0.3 s -> no drops, ~33.3 ms intervals.
    arrivals = [i / 30.0 for i in range(10)]
    stats = _interval_stats(arrivals, elapsed=0.3)
    assert stats["frame_count"] == 10
    assert stats["drop_rate"] == 0.0
    assert 33.0 <= stats["inter_frame_p99_ms"] <= 34.0
    assert 33.0 <= stats["max_gap_ms"] <= 34.0
    assert stats["jitter_ms"] < 1.0

    # One 1.2 s hole: max_gap surfaces the >1 s no-frame violation and the
    # missing frames count into the drop rate.
    gapped = [0.0, 0.033, 0.066, 1.266, 1.3, 1.333]
    stats = _interval_stats(gapped, elapsed=1.333)
    assert stats["max_gap_ms"] >= 1200.0
    assert stats["drop_rate"] > 0.5


def test_interval_stats_degenerate_inputs() -> None:
    from rosclaw.bench.realsense import _interval_stats

    assert _interval_stats([], 1.0)["max_gap_ms"] is None
    assert _interval_stats([0.5], 1.0)["drop_rate"] is None
