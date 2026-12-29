"""Replay must preserve step alignment, provenance and the next valid frame."""

import json
import os
import tracemalloc

import pytest

from rosclaw.contracts.observation import observation_kind
from rosclaw.core.event_bus import EventBus
from rosclaw.sense.collectors.file_replay_collector import FileReplayCollector
from rosclaw.sense.config import SenseConfig
from rosclaw.sense.runtime import SenseRuntime

ROW = {"robot_id": "r", "timestamp": 0, "source": "imu"}


def test_robot_selection_is_checked_before_exposing_an_observation(tmp_path):
    path = tmp_path / "captures.jsonl"
    path.write_text(json.dumps(ROW) + "\n" + json.dumps({**ROW, "robot_id": "R"}))
    collector = FileReplayCollector(str(path), robot_id="R")
    other = collector.collect()
    assert other.robot_id == "R" and observation_kind(other.source) == "unavailable"
    assert not other.raw
    collector.step()
    selected = collector.collect()
    assert selected.source == "file_replay:imu" and selected.robot_id == "R"


@pytest.mark.parametrize(
    "payload",
    [
        {"energy": {"battery_percent": "97"}},
        {"energy": {"battery_percent": True}},
        {"energy": {"power_mode": None}},
        {"energy": {"voltage": 10**400}},
        {"energy": {"battery_percent": {}}},
        {"energy": {"invalid_key": True}},
        {"imu": {"angular_velocity": [0, False, 1]}},
        {"joints": {"arm": {"temperature_c": "42"}}},
        {"joints": {"arm": {"health": None}}},
        {"contact": {"tip": {"contact": 1}}},
        {"compute": {"cpu_usage_percent": "20"}},
        {"balance": {"support_margin": True}},
        {"communication": {"heartbeat_ok": "false"}},
        {"perception": {"camera_obstructed": "false"}},
    ],
)
def test_malformed_sensor_data_does_not_publish_or_cache_a_usable_sample(tmp_path, payload):
    path = tmp_path / "telemetry.jsonl"
    path.write_text(json.dumps({**ROW, **payload}) + "\n" + json.dumps(ROW))
    config = SenseConfig(robot_id="r", collector="file_replay", replay_path=str(path), update_hz=0)
    runtime = SenseRuntime(config, EventBus())
    runtime.initialize()
    try:
        sense = runtime.tick()
        assert sense.evidence["observation_kind"] == "unavailable"
        assert sense.overall_status != "ready"
        sample = runtime.get_latest_state()
        assert sample.source == "file_replay:empty"
        assert not sample.raw and sample.energy.battery_percent is None
        runtime._collector.step()
        assert runtime.tick().evidence["observation_kind"] == "historical_replay"
        assert runtime.get_latest_state().timestamp == 0
    finally:
        runtime.stop()


def test_valid_integer_sensor_values_do_not_round_the_clock_or_reuse_mutable_samples(tmp_path):
    path = tmp_path / "recording.jsonl"
    row = {
        **ROW,
        "timestamp": 2**53 + 1,
        "raw": {"key": [1, 2]},
        "imu": {"angular_velocity": [1, -0.4, 2]},
        "energy": {"battery_percent": 95, "voltage": None},
        "contact": {"tip": {"contact": False, "confidence": 0.5}},
        "joints": {"arm": {"temperature_c": 45}},
    }
    path.write_text(json.dumps(row))
    collector = FileReplayCollector(str(path))
    sample = collector.collect()
    assert sample.timestamp == 2**53 + 1
    assert sample.contact["tip"].contact is False and sample.energy.battery_percent == 95
    sample.raw["key"].append(3)
    sample.joints["arm"].temperature_c = 102
    again = collector.collect()
    assert again.raw["key"] == [1, 2] and again.joints["arm"].temperature_c == 45


def test_first_sample_does_not_materialize_a_whole_session(tmp_path):
    path = tmp_path / "session.jsonl"
    with path.open("wb") as sink:
        row = json.dumps({**ROW, "raw": {"pad": "x" * 2048}}).encode() + b"\n"
        for _ in range(8192):
            sink.write(row)
    active = tracemalloc.is_tracing()
    if not active:
        tracemalloc.start()
    try:
        start = tracemalloc.get_traced_memory()[0]
        collector = FileReplayCollector(str(path))
        assert collector.collect().timestamp == 0
        assert tracemalloc.get_traced_memory()[0] - start < path.stat().st_size // 4
    finally:
        if not active:
            tracemalloc.stop()


def test_overlong_rows_preserve_one_step_and_ignore_blank_lines(tmp_path):
    path = tmp_path / "session.jsonl"
    long = " " * (2**20 * 2 + 11)
    path.write_text(
        "\n".join(
            [
                long,
                json.dumps(ROW),
                json.dumps({**ROW, "raw": {"x": long}}),
                "",
                json.dumps({**ROW, "timestamp": 7}),
                " ",
            ]
        )
    )
    collector = FileReplayCollector(str(path))
    collector.step()  # skip the first nonblank frame even before collect()
    assert observation_kind(collector.collect().source) == "unavailable"
    collector.step()
    assert collector.collect().timestamp == 7
    collector.step()
    assert collector.collect().timestamp == 0


@pytest.mark.parametrize("change", ["same-size", "replace", "append", "delete"])
def test_replay_cannot_change_recording_at_an_active_cursor(tmp_path, change):
    path = tmp_path / "capture.jsonl"
    path.write_text(json.dumps(ROW))
    reader = FileReplayCollector(str(path))
    assert reader.collect().timestamp == 0
    other = json.dumps({**ROW, "timestamp": 9})
    if change == "delete":
        path.unlink()
    elif change == "append":
        with path.open("a") as stream:
            stream.write("\n" + other)
    elif change == "replace":
        alt = tmp_path / "other"
        alt.write_text(other)
        os.replace(alt, path)
    else:
        path.write_text(other)
    assert observation_kind(reader.collect().source) == "unavailable"
    reader.step()
    assert observation_kind(reader.collect().source) == "unavailable"
    if change in ("same-size", "replace"):
        assert FileReplayCollector(str(path)).collect().timestamp == 9


def test_replay_refuses_nonregular_sources_and_links(tmp_path):
    path = tmp_path / "capture.jsonl"
    path.write_text(json.dumps(ROW))
    link = tmp_path / "alias.jsonl"
    link.symlink_to(path)
    for bad in (link, tmp_path):
        assert observation_kind(FileReplayCollector(str(bad)).collect().source) == "unavailable"


def test_oversize_without_newline_cannot_be_misread_as_the_next_step(tmp_path):
    path = tmp_path / "session.jsonl"
    path.write_text(json.dumps(ROW) + "\n" + "x" * (2**20 + 1))
    collector = FileReplayCollector(str(path))
    assert collector.collect().timestamp == 0
    collector.step()
    assert observation_kind(collector.collect().source) == "unavailable"
    collector.step()
    assert collector.collect().timestamp == 0


def test_replay_open_does_not_wait_for_a_pipe_writer(tmp_path):
    import subprocess
    import sys

    path = tmp_path / "pipe"
    os.mkfifo(path)
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "from rosclaw.sense.collectors import FileReplayCollector; import sys; "
            "assert FileReplayCollector(sys.argv[1]).collect().source == 'file_replay:empty'",
            str(path),
        ],
        check=True,
        timeout=10,
    )


def test_runtime_configuration_does_not_inherit_another_robots_sample(tmp_path):
    path = tmp_path / "replay.jsonl"
    path.write_text(json.dumps({**ROW, "raw": {"private": "other sensor"}}))
    config = SenseConfig(robot_id="cart", collector="file_replay", replay_path=str(path), update_hz=0)
    runtime = SenseRuntime(config, EventBus())
    runtime.initialize()
    try:
        assert runtime.tick().evidence["observation_kind"] == "unavailable"
        latest = runtime.get_latest_state()
        assert latest.robot_id == "cart" and not latest.raw
    finally:
        runtime.stop()


def test_frame_limit_excludes_the_line_terminator(tmp_path):
    from rosclaw.sense.collectors.file_replay_collector import MAX_REPLAY_ROW_BYTES

    path = tmp_path / "boundary.jsonl"
    data = json.dumps(ROW).encode().ljust(MAX_REPLAY_ROW_BYTES, b" ")
    path.write_bytes(data + b"\n" + data + b" \n" + data)
    replay = FileReplayCollector(str(path))
    for _ in range(2):
        assert replay.collect().timestamp == 0
        replay.step()
        assert observation_kind(replay.collect().source) == "unavailable"
        replay.step()
        assert replay.collect().timestamp == 0
        replay.step()
