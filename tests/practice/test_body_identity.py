"""Coordinator and recorder must use the same instance before the first skill."""

import json

import yaml

from rosclaw.practice.config import PracticeConfig, RecorderConfig, SourceConfig
from rosclaw.practice.coordinator import PracticeCoordinator
from rosclaw.practice.recorder import PracticeRecorder
from rosclaw.runtime.bus import RuntimeBus


def test_body_identity_survives_recording_without_a_body_event(tmp_path):
    bus = RuntimeBus()
    recorder = PracticeRecorder(
        bus,
        data_root=tmp_path,
        publish_to_event_bus=False,
        config=RecorderConfig(telemetry_enabled=False),
    )
    config = PracticeConfig(
        data_root=str(tmp_path),
        robot_id="rig",
        body_id="hand_3",
        publish_to_event_bus=False,
        sources=SourceConfig(agent=False, runtime=True),
    )
    coordinator = PracticeCoordinator(config, runtime_bus=bus, recorder=recorder)
    try:
        recorder.initialize()
        recorder.start()
        coordinator.initialize()
        coordinator.start()
        session = coordinator.session
        assert session.metadata["body_id"] == "hand_3"
        config.body_id = "hand_4"
        manifest = session.session_dir / "manifest.yaml"
        assert yaml.safe_load(manifest.read_text())["body_id"] == "hand_3"
    finally:
        coordinator.stop()
        recorder.stop()
    assert yaml.safe_load(manifest.read_text())["body_id"] == "hand_3"
    episode = json.loads((session.session_dir / "episode.json").read_text())
    assert episode["body_id"] == "hand_3"
    assert (
        episode["episode_id"]
        == yaml.safe_load(manifest.read_text())["episode_id"]
        == session.episode_id
    )
