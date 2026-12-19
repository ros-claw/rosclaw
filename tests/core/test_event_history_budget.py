"""A burst of camera frames must not turn the event history into a media store."""

import pytest

from rosclaw.core.event_bus import Event, EventBus, EventPriority


def test_large_frames_evict_history_without_dropping_subscriber_events():
    bus = EventBus(history_byte_limit=10240)
    seen = []
    bus.subscribe("#", lambda event: seen.append(event.topic))
    bus.publish(Event("estop", {}, priority=EventPriority.CRITICAL))
    for i in range(20):
        bus.publish(Event("camera", {"payload": [{"image": "x" * 5500, "i": i}]}))
    assert seen == ["estop"] + ["camera"] * 20
    assert [event.payload["payload"][0]["i"] for event in bus.get_history()] == [19]
    assert bus._priority_history[0].topic == "estop"
    stats = bus.get_stats()
    assert 5500 <= stats["history_bytes"] <= stats["history_byte_limit"]
    assert stats["metrics"]["dropped_events"] == 20
    bus.clear_history("camera")
    assert bus.get_stats()["history_bytes"] == 0
    assert len(bus._priority_history) == 1


def test_oversize_does_not_erase_recent_history_or_skip_delivery():
    bus = EventBus(history_byte_limit=4096)
    seen = []
    bus.subscribe("bulk", seen.append)
    bus.publish(Event("other", {}))
    bus.publish(Event("bulk", {}, metadata={"pixels": bytes(5000)}))
    assert len(seen) == 1
    assert [e.topic for e in bus.get_history()] == ["other"]
    assert bus.get_stats()["metrics"]["dropped_events"] == 1
    bus.clear_history()
    assert bus.get_stats()["history_bytes"] == 0
    with pytest.raises(ValueError):
        EventBus(history_byte_limit=-1)
