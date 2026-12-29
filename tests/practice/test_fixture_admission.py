"""Fixture import must not report dropped or foreign events as recorded."""

import json
from types import SimpleNamespace

import pytest

from rosclaw.cli import cmd_practice_record
from rosclaw.practice.evidence import load_episode_evidence
from rosclaw.practice.storage.layout import PracticeLayout
from tests.test_practice_v2_evidence_bridge import FIXTURE


def args_for(tmp_path, fixture):
    path = tmp_path / "input.json"
    path.write_text(fixture if isinstance(fixture, str) else json.dumps(fixture))
    return SimpleNamespace(fixture=path, out=tmp_path / "records", json=True)


@pytest.mark.parametrize(
    "bad",
    [
        "practice_id",
        "task_id",
        "skill_id",
        "episode_id",
        "session_id",
        "robot_id",
        "tenant_id",
        "site_id",
        "project_id",
        "policy_id",
        "event_id",
        "utc",
        "bool_time",
        "source",
        "schema_version",
        "empty_pid",
        "duplicate_key",
        "nan",
        "object",
        "non_event",
    ],
)
def test_reject_entire_invalid_fixture_before_claiming_directory(tmp_path, bad, capsys):
    document = json.loads(FIXTURE.read_bytes())
    document.update(tenant_id="lab", site_id="north", project_id="survey")
    first, last = document["events"][0], document["events"][-1]
    if bad == "event_id":
        last["event_id"] = first["event_id"]
    elif bad == "utc":
        last["timestamp_utc"] = first["timestamp_utc"]
    elif bad == "bool_time":
        last["timestamp_ns"] = True
    elif bad == "empty_pid":
        document["practice_id"] = ""
    elif bad == "duplicate_key":
        document = '{"task_id":"wrong",' + json.dumps(document)[1:]
    elif bad == "nan":
        last["payload"]["count"] = float("nan")
    elif bad == "object":
        document = []
    elif bad == "non_event":
        document["events"][-1] = []
    else:
        last[bad] = "wrong"
    args = args_for(tmp_path, document)
    assert cmd_practice_record(args) == 1
    assert not capsys.readouterr().out
    assert not (args.out / "indexes/practice_catalog.sqlite").exists()
    assert not (args.out / "sessions").exists()


def test_fixture_record_reads_the_sealed_record_before_returning_success(tmp_path, capsys):
    doc = json.loads(FIXTURE.read_bytes())
    scope = {"tenant_id": "lab", "site_id": "north", "project_id": "survey"}
    args = args_for(tmp_path, {**doc, **scope})
    assert cmd_practice_record(args) == 0
    result = json.loads(capsys.readouterr().out)
    proof = load_episode_evidence(result["episode_id"], args.out)
    assert proof.found and proof.event_count == result["event_count"] == len(doc["events"])
    assert all(proof.scope[k] == v for k, v in scope.items())
    assert all(all(frame[k] == v for k, v in scope.items()) for frame in proof.events)
    assert cmd_practice_record(args) == 1
    assert not capsys.readouterr().out
    assert PracticeLayout(args.out).load_export_events(result["practice_id"]) == proof.events


def test_jsonl_failure_cannot_be_reported_as_success(tmp_path, monkeypatch, capsys):
    from rosclaw.practice.writers.jsonl_writer import JsonlWriter

    args = args_for(tmp_path, json.loads(FIXTURE.read_bytes()))
    send = JsonlWriter.write

    def fail(self, event):
        if event["event_type"] == "failure_event":
            raise OSError("fixture storage unavailable")
        return send(self, event)

    monkeypatch.setattr(JsonlWriter, "write", fail)
    assert cmd_practice_record(args) == 1
    assert not capsys.readouterr().out


def test_fixture_detects_silent_write_change_with_equal_python_value(tmp_path, monkeypatch, capsys):
    from rosclaw.practice.writers.jsonl_writer import JsonlWriter

    doc = json.loads(FIXTURE.read_bytes())
    doc["events"][-1]["payload"]["count"] = 1
    args = args_for(tmp_path, doc)
    write = JsonlWriter.write

    def corrupt(self, event):
        if event["event_id"] == doc["events"][-1]["event_id"]:
            event["payload"]["count"] = True
        return write(self, event)

    monkeypatch.setattr(JsonlWriter, "write", corrupt)
    assert cmd_practice_record(args) == 1
    assert not capsys.readouterr().out


@pytest.mark.parametrize("field", ["event_type", "trace_id", "body_id", "action_id", "event_id"])
def test_fixture_denies_blank_identity_before_any_io(tmp_path, field, capsys):
    doc = json.loads(FIXTURE.read_bytes())
    doc["events"][-1][field] = "  "
    args = args_for(tmp_path, doc)
    assert cmd_practice_record(args) == 1
    assert not capsys.readouterr().out and not args.out.exists()


@pytest.mark.parametrize("key", ["site_id", "policy_id", "task_id", "episode_id"])
def test_invalid_nested_stop_identity_does_not_end_capture(tmp_path, key):
    from rosclaw.practice.recorder import PracticeRecorder
    from rosclaw.runtime import RuntimeBus, RuntimeEvent

    scope = {
        "practice_id": "recording",
        "robot_id": "arm",
        "site_id": "west",
        "policy_id": "v2",
        "task_id": "lift",
        "episode_id": "a",
    }
    rec = PracticeRecorder(RuntimeBus(), data_root=tmp_path)
    rec.initialize()
    rec.start()
    try:
        rec.on_event(RuntimeEvent(type="practice.start", payload=scope))
        rec.on_event(
            RuntimeEvent(
                type="practice.stop",
                payload=scope,
                metadata={"session_metadata": {key: "other"}},
            )
        )
        assert rec.session and not rec.summary
    finally:
        rec.stop()
