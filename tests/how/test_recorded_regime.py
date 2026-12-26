"""Historical regimes are bound to the capture that supplied the measurements."""

import argparse
import json

import pytest

from rosclaw.how.choreography.cli import cmd_how_replay_patch
from rosclaw.how.selective import cli as how
from rosclaw.memory.regime import cli as regime
from rosclaw.memory.regime.session_samples import extract_samples, resolve_session_dir
from rosclaw.memory.seekdb_client import InMemoryStructuredStore
from tests.memory.v2.regime.test_session_envelopes import (
    T0,
    _round_event,
    _telemetry_event,
    _write_session,
)


def _capture(root, practice="p", **values):
    path = _write_session(root, practice, temp_start=25, temp_end=41)
    raw = path / "raw/events.jsonl"
    events = [json.loads(line) for line in raw.read_text().splitlines()]
    events[0].update(values)
    raw.write_text("".join(json.dumps(event) + "\n" for event in events))
    return path


def _args(root, **values):
    return argparse.Namespace(data_root=str(root), failure="joint_not_reached", **values)


def test_status_and_replay_have_the_same_source_time_and_scope(tmp_path, capsys):
    scope = {
        "robot_id": "rig-B",
        "task_id": "stress",
        "skill_id": "gesture",
        "tenant_id": "T",
        "project_id": "P",
        "site_id": "S",
        "policy_id": "B",
    }
    _capture(tmp_path, **scope)
    args = _args(tmp_path)
    assert regime.cmd_regime_status(args) == 0
    snapshot = json.loads(capsys.readouterr().out)
    result = snapshot["regime"]
    assert result["timestamp"] == T0 + 132
    assert result["session_elapsed_sec"] == 72
    assert all(result[k] == v for k, v in scope.items())
    assert snapshot["recording"]["session_id"] == "sess_p"
    assert regime.cmd_regime_replay(args) == 0
    replay = json.loads(capsys.readouterr().out)
    assert replay["recording"] == snapshot["recording"]
    assert replay["timeline"][-1]["timestamp"] == result["timestamp"]
    assert replay["timeline"][-1]["regime_label"] == result["regime_label"]
    assert regime.cmd_regime_explain(args) == 0
    assert json.loads(capsys.readouterr().out)["recording"] == snapshot["recording"]


@pytest.mark.parametrize(
    "overrides",
    [{"robot_id": "other"}, {"hand": "left"}, {"body_id": "rh56_right_02"}, {"task_id": "other"}],
)
def test_status_cannot_relabel_recorded_telemetry(tmp_path, capsys, overrides):
    _capture(tmp_path)
    assert regime.cmd_regime_status(_args(tmp_path, **overrides)) != 0
    result = json.loads(capsys.readouterr().out)
    assert result["error"] and "regime" not in result


@pytest.mark.parametrize("case", ["other-task", "other-practice", "no-rounds"])
def test_patch_replay_requires_matching_recording_and_observations(tmp_path, capsys, case):
    _write_session(
        tmp_path, "p", temp_start=22, temp_end=36, rounds=0 if case == "no-rounds" else 8
    )
    if case != "no-rounds":
        raw = tmp_path / "sessions/p/raw/events.jsonl"
        events = [json.loads(line) for line in raw.read_text().splitlines()]
        events[0]["task_id" if case == "other-task" else "practice_id"] = "foreign"
        raw.write_text("".join(json.dumps(event) + "\n" for event in events))
    patch = tmp_path / "patch.json"
    patch.write_text('{"inter_round_cooldown_sec": 3}')
    assert cmd_how_replay_patch(_args(tmp_path, practice_id="p", patch=str(patch))) != 0
    assert not json.loads(capsys.readouterr().out).get("allowed_for_real_experiment")


def test_replay_rejects_alias_and_wrong_declared_id(tmp_path, capsys):
    path = _capture(tmp_path, practice_id="foreign")
    for key in ("..", "../sessions/p", str(path), "."):
        with pytest.raises(ValueError):
            resolve_session_dir(tmp_path, key)
    assert regime.cmd_regime_replay(_args(tmp_path, practice_id="p")) != 0
    assert "error" in json.loads(capsys.readouterr().out)


def test_health_check_after_round_cannot_change_history():
    events = [_round_event(1, T0), _telemetry_event(44, T0 + 1)]
    assert extract_samples(events)[0].temperature_c is None
    events.insert(0, _telemetry_event(29, T0 - 5))
    assert extract_samples(events)[0].temperature_c == 29


@pytest.mark.parametrize("invalid", [True, float("inf"), float("nan")])
def test_invalid_time_and_temperature_are_not_observations(invalid):
    event = _round_event(1, T0)
    event["payload"]["round"]["started_at"] = invalid
    assert not extract_samples([event])
    check = _telemetry_event(33, T0)
    check["payload"]["right"]["temperature_c"] = {"thumb": invalid}
    assert extract_samples([check, _round_event(2, T0)])[0].temperature_c is None


def test_decide_reads_one_snapshot_for_timing_and_retrieval(tmp_path, monkeypatch, capsys):
    _capture(tmp_path, tenant_id="t", skill_id="s", policy_id="v1")
    store = InMemoryStructuredStore()
    store.connect()
    monkeypatch.setattr(how, "_open_knowledge", lambda args: (store, "memory"))
    from pathlib import Path

    original = Path.open
    reads = []

    def counted(self, *args, **kwargs):
        if self.name == "events.jsonl":
            reads.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counted)
    assert how.cmd_how_decide(_args(tmp_path, body="rh56_right_01")) == 0
    output = json.loads(capsys.readouterr().out)
    assert len(reads) == 1
    assert output["recording"]["policy_id"] == "v1"
    assert output["regime"]["timestamp"] == T0 + 132
    assert output["action"] == "ABSTAIN"


def test_missing_or_conflicting_capture_cannot_contribute_to_a_decision(
    tmp_path, monkeypatch, capsys
):
    def unexpected(*args):
        raise AssertionError("a recording mismatch must fail before opening a store")

    monkeypatch.setattr(how, "_open_knowledge", unexpected)
    args = _args(tmp_path, body="rh56_right_01", robot_id="rig-B")
    for case in ("missing", "other"):
        if case == "other":
            _capture(tmp_path)
        assert how.cmd_how_decide(args) != 0
        report = json.loads(capsys.readouterr().out)
        assert report["action"] == "ABSTAIN" and report["error"]


def test_policy_is_exact_for_intervention_candidates():
    from rosclaw.memory.models import MemoryItem
    from rosclaw.memory.retrieval import InterventionScope

    item = MemoryItem("failure", "rig", "jam", "blocked", policy_id="V1")
    for policy_id in [None, "v1", "V1"]:
        scope = InterventionScope(None, None, None, None, policy_id=policy_id)
        assert scope.accepts(item) == (policy_id == "V1")


def test_replayed_decisions_do_not_enter_execution_metrics(tmp_path, monkeypatch, capsys):
    _capture(tmp_path)
    store = InMemoryStructuredStore()
    store.connect()
    monkeypatch.setattr(how, "_open_knowledge", lambda args: (store, "memory"))
    assert how.cmd_how_decide(_args(tmp_path, body="rh56_right_01")) == 0
    replay = json.loads(capsys.readouterr().out)
    ledger = how.SelectiveRiskLedger(store, domain="FIXTURE")
    assert ledger.metrics()["eligible"] == 0
    (row,) = store.query("selective_intervention_ledger")
    assert replay["evidence_domain"] == row["evidence_domain"] == "REPLAY"
    assert row["source_ref"] == replay["source_ref"] and row["source_ref"]
    assert not ledger.record_outcome(row["id"], "helpful")
