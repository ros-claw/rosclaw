"""Fault visibility, component state and capability gates must agree."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from rosclaw.body.compiler import EffectiveBodyCompiler
from rosclaw.body.notes import MaintenanceLog
from rosclaw.body.registry import BodyRegistryError
from rosclaw.body.resolver import BodyResolver
from rosclaw.body.safety import SafetyInvariantEngine
from rosclaw.body.schema import BodyYaml, EurdfProfile, MaintenanceEvent
from rosclaw.body.service import BodyInstanceService

BODY = "lab-01"
CAPS = ["get_state", "walk", "visual_navigation", "scan_workspace", "reach", "turn"]


def definition():
    return BodyYaml(
        body_instance={"id": BODY}, agent_policy={"safety_sensitive_capabilities": ["turn"]}
    )


def effective(*events, body=None):
    model = EurdfProfile(
        "mobile",
        "1",
        "lab",
        "mobile",
        "test",
        sensors=[{"name": "head_camera"}, {"name": "range"}],
        actuators=[{"name": "arm"}],
        capability_hints={"actions": CAPS},
    )
    return EffectiveBodyCompiler().compile(
        model, body or definition(), maintenance_events=list(events)
    )


def opened(key="x", severity="critical", kind="fault", component="head_camera"):
    return MaintenanceEvent(
        body_instance_id=BODY,
        type=kind,
        severity=severity,
        event_id="open-" + key,
        component=component,
        affects=[component],
        result={"fault_id": key, "status": "open"},
        summary="unplugged",
    )


def closed(key="x", component="head_camera"):
    return MaintenanceEvent(
        body_instance_id=BODY,
        type="repair",
        component=component,
        result={"fault_id": key, "status": "resolved"},
        summary="repaired",
    )


@pytest.mark.parametrize("level", ["low", "medium", "warning", "high", "critical"])
@pytest.mark.parametrize("kind", ["incident", "safety", "fault"])
def test_levels_are_visible_and_recovery_is_scoped(level, kind):
    event = opened(severity=level, kind=kind)
    active = effective(event)
    assert [(f["id"], f["severity"], f["status"]) for f in active.known_faults] == [
        ("x", level, "open")
    ]
    caps = active.capabilities
    assert "get_state" in caps["enabled"]
    if level in ("warning", "high", "critical"):
        assert active.sensors["head_camera"]["status"] == "unavailable"
        assert {"visual_navigation", "scan_workspace"} <= set(caps["blocked"])
    if level in ("high", "critical"):
        assert {"walk", "turn", "reach"} <= set(caps["blocked"])
    repaired = effective(event, closed())
    assert repaired.known_faults[0]["status"] == "resolved"
    assert repaired.sensors == effective().sensors
    assert repaired.capabilities == effective().capabilities


def test_a_safety_note_needs_an_explicit_repair():
    incident = MaintenanceEvent(
        body_instance_id=BODY,
        type="safety",
        severity="critical",
        affects=["head_camera"],
        message="bad image",
    )
    repaired = closed(incident.event_id)
    assert effective(incident).known_faults[0]["status"] == "open"
    assert effective(incident, repaired).sensors == effective().sensors
    assert (
        effective(incident, MaintenanceEvent(type="repair")).sensors == effective(incident).sensors
    )


def test_all_active_events_contribute_and_last_repair_does_not_override_instance():
    body = definition()
    body.installed_components = {"sensors": {"head_camera": {"status": "unavailable"}}}
    a = opened("one", kind="incident")
    b = opened("two", kind="safety")
    assert "walk" in effective(a, b, closed("one")).capabilities["blocked"]
    final = effective(a, b, closed("one"), closed("two"), body=body)
    assert final.capabilities == effective(body=body).capabilities
    assert final.sensors["head_camera"]["status"] == "unavailable"


def test_body_policy_faults_keep_their_restrictions():
    body = definition()
    body.known_faults = {
        "faults": [
            {
                "id": "x",
                "component": "range",
                "severity": "high",
                "status": "open",
                "disables": ["turn"],
            }
        ]
    }
    assert "turn" in effective(body=body).capabilities["blocked"]
    with pytest.raises(BodyRegistryError):
        effective(closed("x", component="range"), body=body)


def test_safety_invariants_read_the_same_journal_as_compilation():
    engine = SafetyInvariantEngine()
    base = {"enabled": ["get_state"], "degraded": ["walk", "turn"], "disabled": []}
    result = engine.apply(definition(), [opened()], None, base)
    assert {"walk", "turn"} <= set(result["disabled"])
    assert not set(result["disabled"]).intersection(result["degraded"])
    result = engine.apply(definition(), [opened(), closed()], None, base)
    assert not result["disabled"]


@pytest.mark.parametrize(
    "events",
    [
        [opened(), replace(closed(), body_instance_id="other")],
        [opened(), replace(closed(), component="arm")],
        [opened(), replace(closed(), result={"fault_id": "x", "status": "failed"})],
        [opened(), replace(closed(), result={"fault_id": "x"})],
        [opened(), opened("x", severity="low")],
        [opened(), closed(), closed()],
        [closed()],
        [replace(opened(), body_instance_id="different")],
        [replace(opened(), severity="typo")],
        [replace(opened(), result={"fault_id": "x", "status": "resolved"})],
        [replace(opened(), result={"fault_id": ""})],
        [replace(opened(), result={"fault_id": 1})],
        [opened(), replace(opened("y"), event_id="open-x")],
        [opened(), replace(closed(), event_id="open-x")],
        [opened(), replace(closed(), before={"fault_id": "other"})],
        [opened(), replace(closed(), after={"status": "fault"})],
        [replace(opened(), after={"fault_id": "other"})],
        [replace(opened(), after={"severity": "low"})],
        [opened(kind="safety", severity="info")],
    ],
)
def test_ambiguous_fault_or_resolution_cannot_be_applied(events):
    with pytest.raises(BodyRegistryError):
        effective(*events)


@pytest.fixture
def linked(tmp_path):
    BodyInstanceService(workspace=tmp_path).create_or_init(
        robot="unitree-g1", name=BODY, mode="single"
    )
    return BodyResolver(tmp_path)


def test_old_fault_cannot_fall_out_of_view(linked):
    log = MaintenanceLog(linked.maintenance_log_path)
    log.append(replace(opened(component="left_knee_joint"), requires_skill_recheck=True))
    initial = linked.get_effective_body()
    note = json.dumps(MaintenanceEvent(type="note", body_instance_id=BODY, summary="ok").to_dict())
    with log.log_path.open("a") as stream:
        stream.write((note + "\n") * 1100)
    after = linked.get_effective_body()
    assert after.known_faults == initial.known_faults
    assert after.effective_body_hash == initial.effective_body_hash
    assert len(log.read_events(limit=50)) == 50
    assert "open-x" in {e.event_id for e in log.events_affecting_skills()}


@pytest.mark.parametrize(
    "line",
    [
        "{broken",
        "null",
        "{}",
        "[]",
        '{"type":"safety","severity":"critical","type":"note"}',
        '{"type":"safety","affects":"head"}',
        '{"type":"fault","result":null}',
        '{"type":"incident","severity":"high","result":{"fault_id":"old"}}',
        '{"type":"mispelled","severity":"critical"}',
    ],
)
def test_malformed_journal_does_not_become_a_healthy_body(linked, line):
    path = linked.maintenance_log_path
    with path.open("a") as stream:
        stream.write(line + "\n")
    before = path.read_bytes()
    with pytest.raises(BodyRegistryError):
        linked.get_effective_body()
    assert path.read_bytes() == before


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_no_read_or_write_through_maintenance_links(linked, tmp_path, link):
    path = linked.maintenance_log_path
    target = path.rename(tmp_path / "external.log")
    if link == "symlink":
        path.symlink_to(target)
    else:
        path.hardlink_to(target)
    before = target.read_bytes()
    with pytest.raises(BodyRegistryError):
        linked.get_effective_body()
    with pytest.raises(BodyRegistryError):
        MaintenanceLog(path).append(opened())
    assert target.read_bytes() == before


def test_critical_fault_restricts_limo_motion_but_keeps_observation_and_stop():
    caps = [
        "limo.navigate_to_pose",
        "limo.set_initial_pose",
        "limo.observe.odom",
        "emergency_stop",
        "cancel_action",
    ]
    result = SafetyInvariantEngine().apply(definition(), [opened()], None, {"enabled": caps})
    assert set(result["disabled"]) == set(caps[:2])


def test_requirement_for_a_journal_is_not_erased_by_truncation(linked):
    path = linked.maintenance_log_path
    path.write_bytes(b"")
    with pytest.raises(BodyRegistryError):
        linked.get_effective_body()
    path.unlink()
    with pytest.raises(BodyRegistryError):
        linked.get_effective_body()


@pytest.mark.parametrize("mutation", ["remove", "replace", "undo_repair"])
def test_published_fault_history_cannot_disappear_on_refresh(linked, mutation):
    journal = MaintenanceLog(linked.maintenance_log_path)
    prefix = journal.log_path.read_bytes()
    journal.append(opened())
    if mutation == "undo_repair":
        prefix = journal.log_path.read_bytes()
        journal.append(closed())
    linked.refresh_all_artifacts()
    before = linked.effective_body_path.read_bytes()
    journal.log_path.write_bytes(prefix)
    if mutation == "replace":
        journal.append(opened(severity="low"))
    with pytest.raises(BodyRegistryError):
        linked.refresh_all_artifacts()
    assert before == linked.effective_body_path.read_bytes()


def test_empty_fault_never_resolves_by_id_only():
    with pytest.raises(BodyRegistryError):
        effective(opened(), closed(component=""))


@pytest.mark.parametrize("status", ["resolved", "failed", "open"])
def test_cannot_hide_a_fault_inside_a_maintenance_note(linked, status):
    log = MaintenanceLog(linked.maintenance_log_path)
    log.append(opened())
    log.append(
        MaintenanceEvent(
            type="maintenance",
            body_instance_id=BODY,
            component="head_camera",
            result={"fault_id": "x", "status": status},
        )
    )
    assert linked.get_effective_body().known_faults[0]["status"] == "open"


def fault_cli(linked, *args):
    import argparse

    from rosclaw.body.cli import dispatch_body_command

    opts = {
        "workspace": str(linked.workspace),
        "body": BODY,
        "body_command": "fault",
        "fault_command": args[0],
    }
    if args[0] == "add":
        opts.update(component="left_knee_joint", summary="thermal cutout", severity="high")
    else:
        opts.update(fault_id=args[1], summary="repaired")
    return dispatch_body_command(argparse.Namespace(**opts))


def test_resolution_of_nonexistent_fault_is_a_noop(linked):
    before = linked.maintenance_log_path.read_bytes()
    assert fault_cli(linked, "resolve", "missing") == 1
    assert linked.maintenance_log_path.read_bytes() == before


def test_structured_risk_declarations_are_applied_to_named_capabilities():
    body = definition()
    body.agent_policy["physical_execution_requires_sandbox"] = False
    body.capabilities = {"enabled": [{"id": "deploy", "risk_level": "high"}]}
    assert "deploy" in effective(body=body).capabilities["degraded"]
    assert "deploy" in effective(opened(), body=body).capabilities["blocked"]
    base = body.get_capabilities_spec()
    assert "deploy" in SafetyInvariantEngine().apply(body, [opened()], None, base)["disabled"]


@pytest.mark.parametrize(
    "bad",
    [
        closed("y"),
        closed(component="arm"),
        opened(),
        replace(closed(), body_instance_id="other"),
        opened("empty", component=""),
        opened("bad", severity="bad"),
    ],
)
def test_invalid_sdk_append_does_not_corrupt_the_journal(linked, bad):
    log = MaintenanceLog(linked.maintenance_log_path)
    log.append(opened())
    before = log.log_path.read_bytes()
    with pytest.raises(BodyRegistryError):
        log.append(bad)
    assert log.log_path.read_bytes() == before
    assert linked.get_effective_body().known_faults[0]["status"] == "open"


def test_resolution_is_serialized_under_the_log_lock(linked):
    log = MaintenanceLog(linked.maintenance_log_path)
    log.append(opened())
    start = threading.Barrier(2)

    def resolve():
        start.wait(timeout=5)
        try:
            log.write_resolution_event(BODY, "x", "head_camera", "tested")
        except BodyRegistryError:
            return False
        return True

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(lambda _: resolve(), range(2))) == [False, True]
    assert linked.get_effective_body().known_faults[0]["status"] == "resolved"
    assert len(log.read_events(type_filter="repair")) == 1


def test_closed_fault_cannot_be_resolved_again(linked):
    assert fault_cli(linked, "add") == 0
    key = linked.get_effective_body().known_faults[0]["id"]
    assert fault_cli(linked, "resolve", key) == 0
    before = linked.maintenance_log_path.read_bytes()
    assert fault_cli(linked, "resolve", key) == 1
    assert linked.maintenance_log_path.read_bytes() == before


def test_fault_command_refreshes_body_agent_and_skill_views(linked):
    assert fault_cli(linked, "add") == 0
    model = linked.get_effective_body()
    key = model.known_faults[0]["id"]
    for state in ("open", "resolved"):
        live = linked.get_effective_body()
        assert live.known_faults[0]["status"] == state
        safety = json.loads((linked.generated_dir / "safety.summary.json").read_bytes())
        assert safety["open_faults"] == ([key] if state == "open" else [])
        assert linked.get_skill_compatibility().effective_body_hash == live.effective_body_hash
        assert key in linked.embodiment_md_path.read_text()
        assert (
            json.loads(linked.effective_body_path.read_bytes())["effective_body_hash"]
            == live.effective_body_hash
        )
        if state == "open":
            assert fault_cli(linked, "resolve", key) == 0


@pytest.mark.parametrize(
    "target",
    [
        "EMBODIMENT.md",
        "BODY.md",
        "generated",
        "generated/safety.summary.json",
        "skill_compatibility.yaml",
    ],
)
def test_render_cannot_follow_links(linked, tmp_path, target):
    item = linked.body_dir / ("refs/" + target if target.startswith("generated") else target)
    dest = item.rename(tmp_path / "operator-data")
    before = (
        {p.name: p.read_bytes() for p in dest.glob("*")} if dest.is_dir() else dest.read_bytes()
    )
    item.symlink_to(dest, target_is_directory=dest.is_dir())
    with pytest.raises(BodyRegistryError):
        linked.refresh_all_artifacts()
    assert before == (
        {p.name: p.read_bytes() for p in dest.glob("*")} if dest.is_dir() else dest.read_bytes()
    )


def test_no_extension_after_torn_line(linked):
    path = linked.maintenance_log_path
    with path.open("ab") as stream:
        stream.write(b'{"type":"fault"')
    before = path.read_bytes()
    assert fault_cli(linked, "add") == 1
    assert path.read_bytes() == before
