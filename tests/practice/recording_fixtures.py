"""Run a complete recording for the query, distillation and projection tests."""

from contextlib import ExitStack
from typing import Any

from rosclaw.core.event_bus import EventBus
from rosclaw.practice.config import PracticeConfig, SourceConfig
from rosclaw.practice.coordinator import PracticeCoordinator
from rosclaw.practice.recorder import PracticeRecorder
from rosclaw.practice.schemas import PracticeEventEnvelope
from rosclaw.runtime.bus import RuntimeBus


def run_session_with_events(tmp: str, events: list[dict[str, Any]]) -> str:
    bus = RuntimeBus(EventBus())
    recorder = PracticeRecorder(bus, data_root=tmp, publish_to_event_bus=False)
    cfg = PracticeConfig(
        robot_id="test_bot",
        task_name="ok_contact",
        data_root=tmp,
        sources=SourceConfig(agent=True, runtime=True),
        mock=True,
        publish_to_event_bus=False,
    )
    coord = PracticeCoordinator(cfg, runtime_bus=bus, recorder=recorder)
    with ExitStack() as cleanup:
        for component in (recorder, coord):
            component.initialize()
            cleanup.callback(component.stop)
            component.start()
        assert coord.session is not None
        practice_id = coord.session.practice_id
        for sample in events:
            assert sample["practice_id"] == "prac_1"
            coord.emit_event(PracticeEventEnvelope(**{**sample, "practice_id": practice_id}))
    assert coord.summary is not None and coord.summary.practice_id == practice_id
    return practice_id
