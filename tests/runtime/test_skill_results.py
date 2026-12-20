from __future__ import annotations

import importlib
from typing import Any

import pytest

from rosclaw.core.event_bus import Event, EventBus
from rosclaw.runtime.plugin import get_runtime_plugin
from rosclaw.skill_manager.executor import SkillExecutor
from rosclaw.skill_manager.registry import SkillEntry, SkillRegistry


@pytest.fixture
def initialized(tmp_path):
    from rosclaw.body.resolver import BodyResolver
    from rosclaw.memory.seekdb_client import InMemoryKnowledgeStore

    bus = EventBus()
    registry = SkillRegistry(event_bus=bus)
    registry.initialize()
    store = InMemoryKnowledgeStore()
    store.connect()
    executor = SkillExecutor(
        bus, registry, seekdb_client=store, body_resolver=BodyResolver(workspace=tmp_path)
    )
    executor.initialize()
    completed: list[dict[str, Any]] = []
    bus.subscribe("skill.execution.complete", lambda e: completed.append(e.payload))
    try:
        yield executor, registry, completed, store
    finally:
        executor.stop()
        registry.stop()
        store.disconnect()


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (None, "error"),
        ("success", "error"),
        ({}, "error"),
        ({"status": None}, "error"),
        ({"status": []}, "error"),
        ({"status": "failed"}, "error"),
        ({"status": "cancelled"}, "error"),
        ({"status": "queued"}, "error"),
        ({"status": "dispatched"}, "error"),
        ({"done": False}, "error"),
        ({"ok": 1}, "error"),
        ({"status": "success", "ok": False}, "error"),
        ({"ok": True, "done": False}, "error"),
        ({"status": "success", "error": "timed out"}, "error"),
        ({"status": "error", "ok": True}, "error"),
        ({"status": "blocked", "reason": "not available"}, "blocked"),
        ({"status": "degraded"}, "degraded"),
        ({"status": "success"}, "success"),
        ({"ok": True}, "success"),
        ({"done": True}, "success"),
    ],
)
def test_result_is_explicit_and_counted_once(initialized, reply, expected):
    executor, registry, events, store = initialized
    entry = SkillEntry("fixture", "test", "programmed", handler=lambda p: reply)
    registry.register(entry)
    for i in (1, 2):
        result = executor.execute("fixture")
        assert not executor.is_executing()
        assert result["status"] == expected
        assert len(events) == i and events[-1]["result"]["status"] == expected
        assert entry.execution_count == i
        assert entry.success_rate == float(expected == "success")
        (row,) = store.query("skill_metadata", filters={"skill_id": "fixture"})
        assert (row["success_count"], row["failure_count"]) == (
            (i, 0) if expected == "success" else (0, i)
        )


@pytest.mark.parametrize("name", ["pick", "place", "provider_invoke", "sandbox_run", "unbound"])
def test_unbound_skill_does_not_dispatch_or_hide_an_installed_handler(initialized, name):
    from rosclaw.runtime import handlers

    executor, registry, events, _ = initialized
    for module in ("manipulation", "provider", "sandbox"):
        if hasattr(handlers, module):
            importlib.reload(getattr(handlers, module))
    entry = SkillEntry(name, "unbound", "programmed")
    registry.register(entry)
    result = executor.execute(name)
    assert result["status"] == "blocked"
    assert result["reason"] == "SKILL_HANDLER_UNAVAILABLE"
    assert events[0]["result"]["status"] == "blocked"
    assert not get_runtime_plugin().get_handler(name)
    entry.handler = lambda _: {"status": "success", "value": "local"}
    assert executor.execute(name)["handler_result"]["value"] == "local"
    assert entry.execution_count == 2 and entry.success_rate == 0.5


@pytest.mark.parametrize("failure", ["query", "insert"])
def test_store_failure_does_not_mask_or_replay_the_outcome(initialized, monkeypatch, failure):
    executor, registry, completed, store = initialized
    calls = []

    def run(params):
        calls.append(params)
        return {"status": "blocked", "reason": "not available"}

    def broken(*args, **kwargs):
        raise RuntimeError("db offline")

    if failure == "query":
        monkeypatch.setattr(store, "claim_row", lambda *args: False)
    monkeypatch.setattr(store, failure, broken)
    entry = SkillEntry("fixture", "test", "programmed", handler=run)
    registry.register(entry)
    result = executor.execute("fixture")
    assert result["status"] == "blocked"
    assert result["reason"] == "not available"
    assert result["metadata_persisted"] is False
    assert not executor.is_executing()
    assert calls == [{}]
    assert len(completed) == 1 and completed[0]["result"]["status"] == "blocked"
    assert entry.execution_count == 1 and entry.success_rate == 0


def test_external_completion_keeps_its_own_statistics(initialized):
    executor, registry, _, _ = initialized
    entry = SkillEntry("fixture", "test", "programmed")
    registry.register(entry)
    executor.event_bus.publish(
        Event(
            topic="skill.execution.complete",
            source="external",
            payload={"skill_name": "fixture", "result": {"status": "success"}},
        )
    )
    assert entry.execution_count == 1 and entry.success_rate == 1


def test_explicit_version_keeps_its_own_statistics(initialized):
    executor, registry, _, _ = initialized
    old = SkillEntry("fixture", "test", "programmed", handler=lambda _: {"ok": True})
    new = SkillEntry("fixture", "test", "programmed", version="1.1.0")
    old_id = registry.register(old)
    registry.register(new)
    assert executor.execute(old_id)["status"] == "success"
    assert old.execution_count == 1 and old.success_rate == 1
    assert new.execution_count == 0


def test_exception_in_completion_delivery_does_not_leave_a_running_skill(initialized, monkeypatch):
    executor, registry, _, _ = initialized
    publish = executor.event_bus.publish

    def interrupt(event):
        if event.topic == "skill.execution.complete":
            raise RuntimeError("event bus unavailable")
        return publish(event)

    monkeypatch.setattr(executor.event_bus, "publish", interrupt)
    entry = SkillEntry("fixture", "test", "programmed", handler=lambda _: {"ok": True})
    registry.register(entry)
    result = executor.execute("fixture")
    assert result["status"] == "success" and result["completion_published"] is False
    assert entry.execution_count == 1 and not executor.is_executing()


@pytest.mark.parametrize("state", ["missing", "unknown", "degraded", "not_ready", "offline"])
def test_declared_readiness_requires_matching_usable_observation(initialized, state):
    from types import SimpleNamespace

    executor, registry, events, _ = initialized
    calls = []
    readiness = SimpleNamespace(capabilities={})
    if state == "offline":

        def get(**kwargs):
            raise TimeoutError("offline")
    else:
        if state != "missing":
            readiness.capabilities["fixture"] = SimpleNamespace(
                capability="fixture", status=state, reasons=[state], failed_requirements=[]
            )

        def get(**kwargs):
            return readiness

    executor._sense_interface = SimpleNamespace(get_readiness=get)
    registry.register(
        SkillEntry(
            "fixture",
            "test",
            "programmed",
            handler=lambda _: calls.append(1),
            metadata={"requires_body_sense": {"camera_fps_min": 10}, "safety_level": "high"},
        )
    )
    result = executor.execute("fixture")
    assert result["status"] == "blocked" and result["reason"] == "blocked_by_body_sense"
    assert calls == events == [] and not executor.is_executing()


def test_start_and_completion_have_one_private_episode_id_per_attempt(initialized):
    executor, registry, events, _ = initialized
    starts = []
    executor.event_bus.subscribe("skill.execution.start", lambda e: starts.append(e.payload))
    registry.register(SkillEntry("fixture", "test", "programmed", handler=lambda _: {"ok": True}))
    for i in (0, 1):
        result = executor.execute("fixture", {"episode_id": "forged"})
        assert starts[i]["episode_id"] == events[i]["episode_id"] == result["episode_id"]
        assert result["episode_id"] != "forged"
        assert events[i]["duration_sec"] == result["duration_sec"] >= 0.0
    assert starts[0]["episode_id"] != starts[1]["episode_id"]


def test_interrupted_start_does_not_call_handler_or_leave_a_running_skill(initialized, monkeypatch):
    executor, registry, events, _ = initialized
    calls = []

    def interrupt(event):
        if event.topic == "skill.execution.start":
            raise RuntimeError("event bus unavailable")

    monkeypatch.setattr(executor.event_bus, "publish", interrupt)
    entry = SkillEntry("fixture", "test", "programmed", handler=lambda _: calls.append(1))
    registry.register(entry)
    result = executor.execute("fixture")
    assert result["status"] == "error" and "event bus" in result["error"]
    assert calls == events == [] and entry.execution_count == 0 and not executor.is_executing()


def test_concurrent_completions_in_start_order_do_not_restore_a_finished_skill(initialized):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    executor, registry, _, store = initialized
    executor._seekdb = None
    started, finish = [threading.Event() for _ in range(2)], [threading.Event() for _ in range(2)]

    def handler(p):
        started[p["i"]].set()
        assert finish[p["i"]].wait(timeout=5.0)
        return {"ok": True}

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = []
        try:
            for i in (0, 1):
                name = f"skill{i}"
                registry.register(SkillEntry(name, "test", "programmed", handler=handler))
                futures.append(pool.submit(executor.execute, name, {"i": i}))
                assert started[i].wait(timeout=3.0)
            finish[0].set()
            assert futures[0].result(timeout=3.0)["status"] == "success"
            assert executor.current_skill == "skill1" and executor.is_executing()
        finally:
            for event in finish:
                event.set()
    assert futures[1].result()["status"] == "success"
    assert not executor.is_executing()


@pytest.mark.parametrize("order", ["recorder_first", "critic_first"])
@pytest.mark.parametrize("status", ["success", "error", "blocked", "degraded"])
def test_terminal_skill_events_form_one_episode_in_either_subscription_order(
    initialized, tmp_path, status, order
):
    import json

    from rosclaw.critic.basic_critic import BasicCritic
    from rosclaw.practice.episode_recorder import EpisodeRecorder

    executor, registry, _, _ = initialized
    bus = executor.event_bus
    recorder = EpisodeRecorder("fixture", bus, artifact_base_dir=str(tmp_path))
    critic = BasicCritic("fixture", bus)
    modules = [recorder, critic] if order == "recorder_first" else [critic, recorder]
    for module in modules:
        module.initialize()
    try:
        registry.register(
            SkillEntry("fixture", "test", "programmed", handler=lambda _: {"status": status})
        )
        result = executor.execute("fixture")
        assert result["status"] == status
        assert recorder.active_episode_count == 0
        (folder,) = (tmp_path / "episodes").iterdir()
        assert folder.name == result["episode_id"]
        meta = json.loads((folder / "metadata.json").read_text())
        assert meta["status"] == {"error": "failed"}.get(status, status)
        assert (meta["reward"] > 0) == (status == "success")
    finally:
        for module in reversed(modules):
            module.stop()


@pytest.mark.parametrize("order", ["recorder_first", "critic_first"])
@pytest.mark.parametrize("status", ["success", "failed"])
def test_runtime_judgment_does_not_duplicate_or_reverse_a_terminal_outcome(
    initialized, tmp_path, status, order
):
    import json

    from rosclaw.critic.basic_critic import BasicCritic
    from rosclaw.practice.episode_recorder import EpisodeRecorder

    executor, registry, _, _ = initialized
    bus = executor.event_bus
    recorder = EpisodeRecorder("fixture", bus, artifact_base_dir=str(tmp_path))
    critic = BasicCritic("fixture", bus)
    modules = [recorder, critic] if order == "recorder_first" else [critic, recorder]
    for module in modules:
        module.initialize()
    entry = SkillEntry("runtime", "test", "programmed")
    registry.register(entry)
    base = {"episode_id": "ep_runtime", "skill_name": "runtime"}
    ok = status == "success"
    try:
        bus.publish(Event(topic="skill.execution.start", payload=base, source="runtime"))
        bus.publish(
            Event(
                topic="skill.execution.complete",
                payload={
                    **base,
                    "praxis_pending": True,
                    "result": {"status": "ok" if ok else "error"},
                },
                source="runtime",
            )
        )
        bus.publish(
            Event(
                topic="rosclaw.critic.success.detected",
                payload={
                    **base,
                    "success": ok,
                    "status": status.upper(),
                    "reward": 1.0 if ok else -1.0,
                },
                source="critic",
            )
        )
        assert recorder.active_episode_count == 1
        bus.publish(
            Event(
                topic="praxis.completed" if ok else "praxis.failed",
                payload={
                    **base,
                    "outcome": {"reward": 1.0 if ok else -1.0, "status": status.upper()},
                },
                source="runtime",
            )
        )
        assert recorder.active_episode_count == 0
        (folder,) = (tmp_path / "episodes").iterdir()
        assert folder.name == "ep_runtime"
        assert json.loads((folder / "metadata.json").read_text())["status"] == status
        assert entry.execution_count == 1 and entry.success_rate == float(ok)
    finally:
        for module in reversed(modules):
            module.stop()


@pytest.mark.parametrize(
    "signal",
    [
        {"outcome": {"status": "FAILED"}},
        {"outcome": {"status": "FIXTURE_COMPLETED"}},
        {"outcome": {"reward": True}},
        {"outcome": {"reward": float("nan")}},
        {"outcome": {"status": "success", "ok": False}},
        {"outcome": None},
    ],
)
def test_praxis_without_consistent_completion_evidence_cannot_raise_rates(initialized, signal):
    executor, registry, _, _ = initialized
    entry = SkillEntry("fixture", "test", "programmed")
    registry.register(entry)
    executor.event_bus.publish(
        Event(
            topic="praxis.completed",
            payload={"skill_name": "fixture", "episode_id": "case", **signal},
        )
    )
    assert entry.success_rate == 0


def test_explicit_version_cannot_be_silently_routed_to_a_different_plugin(initialized):
    executor, registry, _, _ = initialized
    from rosclaw.runtime.plugin import RuntimeSkillPlugin

    plugin = RuntimeSkillPlugin()
    executor._runtime_plugin = plugin
    old = SkillEntry(
        "fixture", "test", "programmed", handler=lambda _: {"status": "blocked"}, version="1.9.0"
    )
    current = SkillEntry("fixture", "test", "programmed", version="1.10.0")
    old_id = registry.register(old)
    current_id = registry.register(current)
    plugin.register("fixture", lambda _: {"status": "success"})
    assert registry.get("fixture") is current
    assert executor.execute(old_id)["status"] == "blocked"
    assert executor.execute(current_id)["status"] == "blocked"
    plugin.register(current_id, lambda _: {"ok": True})
    assert executor.execute(current_id)["status"] == "success"
    assert executor.execute("fixture")["status"] == "success"


def test_rollback_retires_newer_handlers_and_champion_references(initialized):
    executor, registry, _, _ = initialized
    calls = []
    entries = {}
    for version in ("1.10.0", "1.10.0-rc.1", "1.9.0", "1.9.0-rc.1"):
        entry = SkillEntry(
            "rolling",
            "test",
            "programmed",
            version=version,
            handler=lambda _, v=version: calls.append(v) or {"ok": True},
        )
        entries[version] = registry.register(entry)
    executor._runtime_plugin.register(
        "rolling", lambda _: calls.append("unversioned") or {"ok": True}
    )
    assert registry.promote(entries["1.10.0"], "sim_champion")
    assert registry.rollback("rolling", "1.9.0")
    assert registry.get_champion("rolling", "sim_champion") is None
    assert registry.get("rolling").version == "1.9.0"
    assert [r["version"] for r in registry.list_lineage("rolling")] == [
        "1.9.0-rc.1",
        "1.9.0",
        "1.10.0-rc.1",
        "1.10.0",
    ]
    for version in ("1.10.0", "1.10.0-rc.1"):
        assert registry.get(entries[version]).champion_level == "deprecated"
        blocked = executor.execute(entries[version])
        assert blocked["status"] == "blocked" and blocked["reason"] == "SKILL_DEPRECATED"
    assert executor.execute("rolling")["status"] == "success"
    assert calls == ["1.9.0"]


def test_unversioned_plugin_does_not_override_a_versioned_choice(initialized):
    executor, registry, _, _ = initialized
    sid = registry.register(SkillEntry("fixture", "test", "programmed"))
    executor._runtime_plugin.register("fixture", lambda _: {"status": "success"})
    assert executor.execute(sid)["status"] == "blocked"
    assert executor.execute("fixture")["status"] == "success"
