"""Recorder tests using a cached SenseRuntime with no device or transport."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rosclaw.core.event_bus import EventBus
from rosclaw.practice.adapters.sense_adapter import SenseAdapter
from rosclaw.practice.config import PracticeConfig, SourceConfig
from rosclaw.practice.coordinator import PracticeCoordinator
from rosclaw.practice.schemas import PracticeEventEnvelope
from rosclaw.sense.config import SenseConfig
from rosclaw.sense.runtime import SenseRuntime
from rosclaw.sense.schemas import BodyState, FootContactState, IMUState, JointState


def _state(**fields):
    return BodyState(
        **{
            "robot_id": "duck",
            "source": "dds:fixture",
            "timestamp": time.time() - 0.1,
            "joints": {"a": JointState(position_rad=0), "b": JointState(torque_nm=0.2)},
            "imu": IMUState(angular_velocity=[-1.5, 0, 1.25]),
            "contact": {"left_foot": FootContactState(contact=False, confidence=0.9)},
            **fields,
        }
    )


def _sense(state):
    collector = Mock()
    collector.collect.return_value = state
    runtime = SenseRuntime(
        SenseConfig(robot_id="duck", collector="dds", update_hz=0, publish_events=False),
        EventBus(),
        collector=collector,
        observation_max_age_ms=2000,
    )
    runtime.tick()
    return runtime, collector


def _config(tmp_path):
    return PracticeConfig(
        robot_id="duck",
        data_root=str(tmp_path),
        publish_to_event_bus=False,
        sources=SourceConfig(runtime=True, dds=True, agent=False),
    )


def test_explicit_mock_is_distinct_from_missing_or_ambiguous_dds(tmp_path):
    coordinator = PracticeCoordinator(_config(tmp_path))
    try:
        with pytest.raises(ValueError, match="SenseRuntime"):
            coordinator.initialize()
        assert coordinator.session is None
    finally:
        coordinator.catalog.close()
    with pytest.raises(ValueError, match="SenseRuntime"):
        SenseAdapter("duck", sense_runtime=object())
    runtime, _ = _sense(_state())
    with pytest.raises(ValueError, match="mock"):
        SenseAdapter("duck", sense_runtime=runtime, mock=True)
    adapter = SenseAdapter("duck", mock=True)
    assert not adapter.health().healthy
    adapter.start(SimpleNamespace(practice_id="p"))
    events = list(adapter.poll())
    assert events
    assert all(e.quality["observation_kind"] == "synthetic" for e in events)
    assert all(e.quality["usable_for_real_execution"] is False for e in events)
    assert adapter.health().healthy
    adapter.stop()
    assert not adapter.health().healthy


def test_sensor_uses_cached_snapshot_once_and_preserves_missing_channels():
    state = _state()
    runtime, collector = _sense(state)
    adapter = SenseAdapter("duck", sense_runtime=runtime)
    adapter.start(SimpleNamespace(practice_id="p"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        events = sum(pool.map(lambda _: list(adapter.poll()), range(8)), [])
    collector.collect.assert_called_once()
    assert len(events) == 3
    by_type = {e.event_type: e.payload for e in events}
    joint = by_type["dds.joint_state"]
    assert joint["joint_names"] == ["a", "b"]
    assert joint["position"] == [0.0, None] and joint["effort"] == [None, 0.2]
    assert joint["velocity"] == [None, None]
    assert by_type["dds.imu"] == {"angular_velocity_xyz": [-1.5, 0, 1.25]}
    assert by_type["dds.foot_contact"] == {"left_contact": False, "left_confidence": 0.9}
    assert len({e.timestamp_ns for e in events}) == 1
    for e in events:
        assert e.received_timestamp_ns == e.timestamp_ns
        assert abs(e.source_timestamp_ns / 1e9 - state.timestamp) < 1e-6
        assert e.source_timestamp_ns < e.timestamp_ns
        assert e.quality["source"] == state.source
        assert e.quality["observation_kind"] == "unverified"
        assert e.quality["usable_for_real_execution"] is False
    for item in (_state(timestamp=state.timestamp - 0.01), _state(source="dds:other")):
        collector.collect.return_value = item
        runtime.tick()
        assert not list(adapter.poll())
    collector.collect.return_value = _state()
    runtime.tick()
    assert len(list(adapter.poll())) == 3


@pytest.mark.parametrize(
    "fields",
    [
        {"source": "mock:normal"},
        {"source": "dds:stub"},
        {"source": "file_replay:duck"},
        {"source": "ros2:unavailable"},
        {"source": "sense:degraded"},
        {"source": ""},
        {"robot_id": "other"},
        {"timestamp": 1.0},
        {"timestamp": 9e9},
        {"joints": {"a": JointState()}, "imu": IMUState(), "contact": {}},
        {"imu": IMUState(angular_velocity=[0, 0])},
        {"imu": IMUState(angular_velocity=[0, 0, float("nan")])},
        {"imu": IMUState(angular_velocity=[0, 0, False])},
        {"contact": {"left_foot": FootContactState(contact=True, confidence=2)}},
    ],
)
def test_invalid_or_nonlive_sample_is_never_written_as_a_measurement(fields):
    state = _state(**fields)
    runtime = SimpleNamespace(
        get_latest_state=lambda: state,
        observation_freshness=lambda s: (s.timestamp == 1, 0),
        config=SenseConfig(collector="dds"),
        robot_id="duck",
    )
    adapter = SenseAdapter("duck", sense_runtime=runtime)
    adapter.start(SimpleNamespace(practice_id="p"))
    assert not list(adapter.poll())
    assert not adapter.health().healthy


def test_requested_dds_needs_real_samples_even_with_other_events(tmp_path):
    config = _config(tmp_path)
    runtime, _ = _sense(_state(source="dds:stub"))
    config.sense_runtime = runtime
    coordinator = PracticeCoordinator(config)
    coordinator.initialize()
    coordinator.start()
    try:
        coordinator.emit_event(
            PracticeEventEnvelope(
                practice_id=coordinator.session.practice_id,
                robot_id="duck",
                source="runtime",
                event_type="runtime.action",
            )
        )
        coordinator.tick()
    finally:
        coordinator.stop()
    summary = coordinator.summary
    assert summary.outcome == "FAILED"
    assert "dds_observations_missing" in summary.failure_labels
    path = tmp_path / "sessions" / summary.practice_id / "raw" / "events.jsonl"
    assert all(json.loads(row)["source"] != "dds" for row in path.read_text().splitlines())


def test_external_adapter_cannot_turn_a_fault_into_a_measurement(tmp_path):
    config = _config(tmp_path)
    coordinator = PracticeCoordinator(config)
    adapter = Mock(source_name="dds")
    adapter.poll.return_value = []
    coordinator.register_adapter(adapter)
    coordinator.initialize()
    coordinator.start()
    try:
        args = {
            "source": "dds",
            "practice_id": coordinator.session.practice_id,
            "event_type": "dds.imu",
            "robot_id": "duck",
            "payload": {"angular_velocity_xyz": [1, 2, 3]},
        }
        adapter.poll.return_value = [
            PracticeEventEnvelope(**(args | change))
            for change in (
                {"event_type": "dds.collect_error"},
                {"quality": {"source": "mock:normal"}},
                {"quality": {"observation_kind": "historical_replay"}},
                {"robot_id": "other"},
                {"practice_id": "other"},
            )
        ]
        coordinator.tick()
        adapter.poll.side_effect = RuntimeError("private")
        coordinator.tick()
    finally:
        coordinator.stop()
    summary = coordinator.summary
    assert summary.outcome == "FAILED"
    assert {"dds_invalid_event", "dds_poll_failed", "dds_observations_missing"} <= set(
        summary.failure_labels
    )
    assert "private" not in str(summary)
    path = tmp_path / "sessions" / summary.practice_id / "raw" / "events.jsonl"
    assert all(json.loads(row)["source"] != "dds" for row in path.read_text().splitlines())


@pytest.mark.parametrize("failed_writer", [True, False])
def test_configured_sense_requires_durable_observations(tmp_path, failed_writer):
    config = _config(tmp_path)
    runtime, collector = _sense(_state())
    config.sense_runtime = runtime
    coordinator = PracticeCoordinator(config)
    coordinator.initialize()
    coordinator.start()
    try:
        if failed_writer:
            coordinator._writer.write = Mock(side_effect=OSError("full disk"))
            collector.collect.return_value = _state()
            runtime.tick()
        coordinator.tick()
    finally:
        coordinator.stop()
    summary = coordinator.summary
    if failed_writer:
        assert summary.outcome == "FAILED"
        assert "recording_write_failed" in summary.failure_labels
    else:
        assert summary.outcome == "SUCCESS"
        assert summary.event_count == 5
        path = tmp_path / "sessions" / summary.practice_id / "raw" / "events.jsonl"
        events = [json.loads(row) for row in path.read_text().splitlines()]
        assert {e["event_type"] for e in events if e["source"] == "dds"} == {
            "dds.imu",
            "dds.joint_state",
            "dds.foot_contact",
        }
