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


def _composite_capture(root, sides):
    path = _capture(root, body_id="rh56_rps_robot")
    raw = path / "raw/events.jsonl"
    data = list(map(json.loads, raw.read_text().splitlines()))
    for index, side in enumerate(sides, 1):
        data[2 * index - 1]["payload"]["left"] = {"temperature_c": {"index": 52}}
        info = data[2 * index]["payload"]["round"]
        if side is not None:
            info["robot_hand"] = side
    raw.write_text("".join(json.dumps(x) + "\n" for x in data))
    return raw, data


@pytest.mark.parametrize("sides", [["right"] * 10, [None] * 10, ["left"] * 9 + ["invalid"]])
def test_composite_header_cannot_attest_arbitrary_hand(tmp_path, capsys, sides):
    _composite_capture(tmp_path, sides)
    assert regime.cmd_regime_status(_args(tmp_path, hand="left")) == 2
    assert "regime" not in json.loads(capsys.readouterr().out)


def test_composite_replay_and_timing_use_the_same_rounds(tmp_path, capsys):
    from rosclaw.how.choreography.cli import _rounds_from_events
    from rosclaw.memory.regime.session_samples import recorded_regime_inputs

    raw, _ = _composite_capture(tmp_path, ["right", "left"] * 5)
    scope, events, samples = recorded_regime_inputs(raw.parents[1], hand="left")
    assert scope["body_id"] == "rh56_left_01"
    assert [s.evidence_ref for s in samples] == [f"evt_{i:04d}" for i in (2, 4, 6, 8, 10)]
    assert [s.temperature_c for s in samples] == [52] * 5
    assert all(s.gesture_interval_sec == 16 for s in samples[1:])
    assert [r.started_at for r in _rounds_from_events(events)] == [s.timestamp for s in samples]
    assert regime.cmd_regime_replay(_args(tmp_path, hand="left")) == 0
    assert json.loads(capsys.readouterr().out)["rounds"] == 5


@pytest.mark.parametrize("link", ["id", "time"])
def test_gesture_link_binds_a_round_without_hand_fields(tmp_path, capsys, link):
    raw, data = _composite_capture(tmp_path, [None] * 10)
    events = [data[0]]
    for i in range(2, len(data), 2):
        end = data[i]
        rnd = end["payload"]["round"]["round_id"]
        start = {
            "event_type": "rps.stress.round.started",
            "payload": {"round_id": rnd},
            "timestamp_ns": end["timestamp_ns"] - 1000_000_000,
        }
        gesture = {
            "event_type": "rps.gesture.executed",
            "payload": {"hand": "right"},
            "timestamp_ns": end["timestamp_ns"] - 500_000_000,
        }
        if link == "id":
            gesture["payload"]["round_id"] = rnd
        else:
            events.append(start)
        events.extend([gesture, end])
    raw.write_text("".join(json.dumps(x) + "\n" for x in events))
    assert regime.cmd_regime_status(_args(tmp_path, hand="right")) == 0
    assert json.loads(capsys.readouterr().out)["sample_count"] == 10
    assert regime.cmd_regime_status(_args(tmp_path, hand="left")) == 2


@pytest.mark.parametrize("case", ["payload", "gesture", "time", "side", "duplicate"])
def test_contradictory_side_or_incomplete_round_blocks_backfill(tmp_path, case):
    from rosclaw.memory.regime.session_envelopes import build_session_envelopes
    from tests.memory.v2.regime.test_session_envelopes import _seed_memory

    raw, data = _composite_capture(tmp_path, ["right"] * 10)
    first = data[2]["payload"]["round"]
    if case == "payload":
        data[2]["payload"]["hand"] = "left"
    elif case == "gesture":
        data.append(
            {
                "event_type": "rps.gesture.executed",
                "payload": {"hand": "left", "round_id": first["round_id"]},
            }
        )
    elif case == "time":
        first["started_at"] = False
    elif case == "side":
        data[1]["payload"]["right"]["hand"] = "left"
    else:
        data[4]["payload"]["round"]["round_id"] = first["round_id"]
    raw.write_text("".join(json.dumps(x) + "\n" for x in data))
    store = InMemoryStructuredStore()
    store.connect()
    _seed_memory(store, "p")
    assert not build_session_envelopes(raw.parents[1], store)["ok"]
    assert store.count("memory_applicability") == 0


def test_raw_samples_never_mix_known_hands_or_treat_the_header_as_optional(tmp_path):
    _, events = _composite_capture(tmp_path, ["right", "left"] * 5)
    assert len(extract_samples(events, hand="right")) == 5
    assert len(extract_samples(events, hand="left")) == 5
    single = [_round_event(1, T0)]
    single[0]["payload"]["round"]["hand"] = "right"
    assert not extract_samples(single, hand="left")
    with pytest.raises(ValueError):
        extract_samples([events[0], _round_event(1, T0)], hand="left")


def test_recorder_rejects_temperature_from_unrelated_sensor_body(tmp_path, capsys):
    raw, data = _composite_capture(tmp_path, ["right"] * 10)
    data[1]["payload"]["right"]["body_id"] = "rh56_right_02"
    raw.write_text("".join(json.dumps(x) + "\n" for x in data))
    assert regime.cmd_regime_replay(_args(tmp_path)) == 2
    assert "timeline" not in json.loads(capsys.readouterr().out)


def test_bundled_contract_survives_chdir_without_trusting_local_lookalikes(
    tmp_path, monkeypatch, capsys
):
    _capture(tmp_path)
    monkeypatch.chdir(tmp_path)
    patch = tmp_path / "patch"
    patch.write_text('{"inter_round_cooldown_sec":1}')
    for directory in ("regimes", "choreography"):
        path = tmp_path / "configs" / directory / "rh56_rps_v1.yaml"
        path.parent.mkdir(parents=True)
        path.write_text("unknown: should_be_ignored")
    assert regime.cmd_regime_status(_args(tmp_path)) == 0
    assert json.loads(capsys.readouterr().out)["sample_count"] == 10
    for name in (None, "rh56_rps_v1"):
        args = _args(tmp_path, practice_id="p", patch=str(patch), contract=name)
        assert cmd_how_replay_patch(args) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["contract_id"] == "rh56_rps_v1"
        assert out["validation"]["allowed"]
        assert out["replay_only"] and not out["allowed_for_real_experiment"]


@pytest.mark.parametrize("key", ["config", "choreography_contract"])
@pytest.mark.parametrize("contents", [None, "[]", "broken: [", "unknown: 1"])
def test_missing_or_malformed_explicit_config_fails_before_ledger(
    tmp_path, monkeypatch, capsys, key, contents
):
    _capture(tmp_path)
    path = tmp_path / "custom.yaml"
    if contents is not None:
        path.write_text(contents)
    monkeypatch.setattr(
        how, "_open_knowledge", lambda args: pytest.fail("unexpected ledger access")
    )
    args = _args(tmp_path, body="rh56_right_01", **{key: str(path)})
    assert how.cmd_how_decide(args) == 2
    decision = json.loads(capsys.readouterr().out)
    assert decision["action"] == "ABSTAIN" and decision["error"]
    if key == "config":
        assert regime.cmd_regime_replay(args) == 2
        assert json.loads(capsys.readouterr().out)["error"]


def test_replay_never_qualifies_unidentified_or_partial_history(tmp_path, capsys):
    from tests.how.test_replay_patch import _write_session as anonymous

    anonymous(tmp_path, "anon")
    patch = tmp_path / "patch"
    patch.write_text('{"inter_round_cooldown_sec":1}')
    args = _args(tmp_path, practice_id="anon", patch=str(patch))
    assert cmd_how_replay_patch(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["validation"]["allowed"] and report["replay_only"]
    assert not report["allowed_for_real_experiment"]
    path = tmp_path / "sessions/anon/raw/events.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    del rows[10]["payload"]["round"]["started_at"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert cmd_how_replay_patch(args) == 2
    assert json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize(
    "entry",
    [
        "regime_thresholds: {temperature_hot_c: .nan}",
        "regime_thresholds: {short_window_rounds: true}",
        "regime_thresholds: {failure_rate_warn: -1}",
        "regime_thresholds: {short_window_rounds: 1}\nregime_matcher: {abstain_below: .nan}",
        "regime_thresholds: {short_window_rounds: 1}\nregime_matcher: {feature_scales: {temperature_c: 0}}",
    ],
)
def test_invalid_thresholds_never_start_retrieval(tmp_path, capsys, monkeypatch, entry):
    _capture(tmp_path)
    path = tmp_path / "custom.yaml"
    path.write_text(entry)
    monkeypatch.setattr(how, "_open_knowledge", lambda args: pytest.fail("unexpected retrieval"))
    args = _args(tmp_path, body="rh56_right_01", config=str(path))
    assert how.cmd_how_decide(args) == 2
    assert json.loads(capsys.readouterr().out)["action"] == "ABSTAIN"


def test_observed_round_duration_cannot_be_erased_by_contract_midpoints(tmp_path, capsys):
    _capture(tmp_path)
    patch = tmp_path / "patch"
    patch.write_text('{"inter_round_cooldown_sec":1}')
    path = tmp_path / "sessions/p/raw/events.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    for i, event in enumerate(rows[2::2]):
        info = event["payload"]["round"]
        info.update(started_at=T0 + 30 * i, ended_at=T0 + 30 * i + 29)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert cmd_how_replay_patch(_args(tmp_path, practice_id="p", patch=str(patch))) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["validation"]["total_round_budget_preserved"]


def test_one_measured_budget_breach_survives_the_median(tmp_path, capsys):
    _capture(tmp_path)
    patch = tmp_path / "patch"
    patch.write_text('{"inter_round_cooldown_sec":1}')
    path = tmp_path / "sessions/p/raw/events.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    rows[-1]["payload"]["round"]["ended_at"] += 24
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert cmd_how_replay_patch(_args(tmp_path, practice_id="p", patch=str(patch))) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["observed_max_round_ms"] == 25500
    assert not report["validation"]["total_round_budget_preserved"]


@pytest.mark.parametrize("broken", ["duration", "phase", "window", "range"])
def test_invalid_contract_cannot_supply_a_positive_timing_check(tmp_path, capsys, broken):
    import yaml

    from rosclaw.body.rh56.resources import rh56_config_path

    _capture(tmp_path)
    patch = tmp_path / "patch"
    patch.write_text('{"inter_round_cooldown_sec":1}')
    config = tmp_path / "contract.yaml"
    contract = yaml.safe_load(rh56_config_path("choreography/rh56_rps_v1.yaml").read_text())[
        "contract"
    ]
    if broken == "duration":
        contract["maximum_round_duration_ms"] = float("inf")
    elif broken == "phase":
        contract["phases"].append(contract["phases"][-1])
    elif broken == "window":
        contract["reveal_window_start_ms"] = "invalid"
    else:
        contract["patchable_parameters"]["inter_round_cooldown_sec"]["max"] = {}
    config.write_text(yaml.safe_dump(contract))
    args = _args(tmp_path, practice_id="p", patch=str(patch), contract=str(config))
    assert cmd_how_replay_patch(args) == 2
    assert json.loads(capsys.readouterr().out)["error"]
