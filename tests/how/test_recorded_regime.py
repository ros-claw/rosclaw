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
    assert result["timestamp"] == T0 + 133.5
    assert result["session_elapsed_sec"] == 73.5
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
    from rosclaw.practice.storage import events

    original = events.regular_file
    reads = []

    def counted(path, *args, **kwargs):
        if path.name == "events.jsonl":
            reads.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(events, "regular_file", counted)
    assert how.cmd_how_decide(_args(tmp_path, body="rh56_right_01")) == 0
    output = json.loads(capsys.readouterr().out)
    assert len(reads) == 1
    assert output["recording"]["policy_id"] == "v1"
    assert output["regime"]["timestamp"] == T0 + 133.5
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


def _feedback_for(event, number):
    from rosclaw.practice.schemas import PhysicalFeedbackPayload, PracticeEventEnvelope

    row = event["payload"]["round"]
    stamp = row["started_at"] + 0.5
    event["timestamp_ns"] = int(row["ended_at"] * 1e9)
    body = "rh56_right_01"
    frame = PhysicalFeedbackPayload(
        frame_id=f"frame_{number}", timestamp=stamp, body_id=body,
        target={"thumb": 380, "index": 500}, actual={"thumb": 403, "index": 498},
        position_error={"thumb": -23, "index": 2},
        metadata={
            "round_id": row["round_id"], "position_unit": "rh56_rs485_raw", "phase": "verification",
        },
    )
    return PracticeEventEnvelope(
        practice_id="p", session_id="sess_p", robot_id="rh56_rps_robot",
        event_type="physical_feedback_event", body_id=body, task_id="rh56_rps",
        event_id=f"feedback_{number}", timestamp_ns=int(stamp * 1e9), source="runtime",
        payload=frame.model_dump(),
    ).model_dump()


def _hot_recording(root):
    p = _write_session(root, "p", temp_start=56, temp_end=57)
    raw = p / "raw/events.jsonl"
    events = []
    for n, line in enumerate(raw.read_text().splitlines()):
        event = json.loads(line)
        if event["event_type"] == "rps.stress.round.resolved":
            events.append(_feedback_for(event, n))
        events.append(event)
    raw.write_text("".join(json.dumps(event) + "\n" for event in events))
    return raw


def test_verification_feedback_reaches_regime_and_how_with_its_own_evidence(tmp_path, capsys, monkeypatch):
    raw = _hot_recording(tmp_path)
    args = _args(tmp_path)
    assert regime.cmd_regime_status(args) == 0
    snapshot = json.loads(capsys.readouterr().out)["regime"]
    assert snapshot["position_error_p95"] == 23
    # The resolution carries the outcome; it was logged one second after feedback.
    assert snapshot["timestamp"] == T0 + 133.5
    assert "position_error" not in snapshot["missing_features"]
    assert {"feedback_20", "evt_0010"} <= set(snapshot["evidence_refs"])
    assert regime.cmd_regime_replay(args) == 0
    timeline = json.loads(capsys.readouterr().out)["timeline"]
    assert timeline[0]["timestamp"] == T0 + 61.5
    assert timeline[-1]["timestamp"] == snapshot["timestamp"]
    assert timeline[-1]["position_error_p95"] == 23
    store = InMemoryStructuredStore()
    store.connect()
    monkeypatch.setattr(how, "_open_knowledge", lambda args: (store, "memory"))
    for prompt, joint, expected in (
        ("拇指热机 冷却", None, 23), ("食指热机 冷却", None, 2), ("热漂移", "index", 2),
        ("middle 热机 冷却", None, None),
    ):
        args.failure, args.joint = prompt, joint
        assert how.cmd_how_decide(args) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["replay_only"] and report["action"] == "ABSTAIN"
        assert report["regime"]["position_error_p95"] == expected
        assert ("feedback_20" in report["regime"]["evidence_refs"]) == (expected is not None)
    assert raw.is_file()


@pytest.mark.parametrize("change", [
    "no_round", "wrong_round", "future", "early", "source_clock", "unit", "phase", "wrong_hand",
    "missing_ref", "missing_target", "inconsistent", "nonfinite", "bool", "not_raw", "timeout",
    "non_runtime", "other_capture", "no_record_time", "other_task", "other_action",
])
def test_unbound_verification_frame_never_becomes_position_evidence(change):
    event = _round_event(1, T0)
    event["body_id"] = "rh56_right_01"
    frame = _feedback_for(event, 1)
    payload = frame["payload"]
    if change == "no_round":
        del payload["metadata"]["round_id"]
    elif change == "wrong_round":
        payload["metadata"]["round_id"] = "other"
    elif change in ("early", "future"):
        payload["timestamp"] = T0 + (-1 if change == "early" else 2)
        frame["timestamp_ns"] = int(payload["timestamp"] * 1e9)
    elif change == "source_clock":
        payload["timestamp"] = 0.5
    elif change == "unit":
        payload["metadata"]["position_unit"] = "rad"
    elif change == "phase":
        payload["metadata"]["phase"] = "moving"
    elif change == "wrong_hand":
        payload["body_id"] = frame["body_id"] = "rh56_left_01"
    elif change == "missing_ref":
        del frame["event_id"]
    elif change == "missing_target":
        del payload["target"]
    elif change == "inconsistent":
        payload["position_error"]["thumb"] = 23
    elif change == "nonfinite":
        payload["position_error"]["thumb"] = float("inf")
    elif change == "bool":
        payload["actual"]["index"] = True
    elif change == "not_raw":
        payload["target"]["thumb"] = 2000
    elif change == "timeout":
        payload["serial_timeout"] = True
    elif change == "non_runtime":
        frame["source"] = "agent"
    elif change == "other_capture":
        event["session_id"] = "sess_x"
    elif change == "no_record_time":
        del frame["timestamp_ns"]
    elif change == "other_task":
        event["task_id"] = "other"
    elif change == "other_action":
        event["action_id"] = "another-action"
    (sample,) = extract_samples([frame, event])
    assert sample.position_error is None


@pytest.mark.parametrize("change", ["duplicate_round", "reused_frame", "reused_event", "body", "round", "alias", "meta"])
def test_conflicting_verification_frames_fail_closed(tmp_path, capsys, change):
    raw = _hot_recording(tmp_path)
    events = [json.loads(line) for line in raw.read_text().splitlines()]
    one, two = events[2], events[5]
    if change == "duplicate_round":
        events.insert(2, dict(one, event_id="other", payload=dict(one["payload"], frame_id="other")))
    elif change == "reused_frame":
        two["payload"]["frame_id"] = one["payload"]["frame_id"]
    elif change == "reused_event":
        two["event_id"] = one["event_id"]
    elif change == "body":
        one["payload"]["body_id"] = "rh56_left_01"
    elif change == "alias":
        one["event_id"] = events[3]["event_id"]
    elif change == "meta":
        one["payload"]["metadata"]["hand"] = "left"
    else:
        one["payload"]["round_id"] = "other"
    raw.write_text("".join(json.dumps(event) + "\n" for event in events))
    assert regime.cmd_regime_status(_args(tmp_path)) == 2
    assert "error" in json.loads(capsys.readouterr().out)


@pytest.mark.integration
def test_recorded_thermal_review_rechecks_the_sql_history_after_removal(
    disposable_seekdb_database, tmp_path, monkeypatch, capsys
):
    from rosclaw.memory.models import MemoryItem
    from rosclaw.memory.regime import ApplicabilityEnvelope, ApplicabilityStore
    from rosclaw.memory.repository import MemoryRepository
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    port, database = disposable_seekdb_database
    url = f"seekdb://root@127.0.0.1:{port}/{database}"
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / "home"))
    raw = _hot_recording(tmp_path)
    original = raw.read_bytes()
    args = _args(tmp_path, body="rh56_right_01", seekdb_url=url, no_vector=True)

    def review(prompt, action, p95):
        args.failure = prompt
        assert how.cmd_how_decide(args) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["evidence_domain"] == "REPLAY" and result["action"] == action
        assert result["regime"]["position_error_p95"] == p95
        assert result["decision"]["suggested_patch"] is None
        if action == "SUGGEST":
            assert result["retrieval"]["memory_id"] == "prior-thumb"
            assert "thermal_history_review" in result["reason_codes"]
            assert "embedding_provider_degraded_high_risk" in result["reason_codes"]
        else:
            assert result["retrieval"]["memory_id"] is None

    client = SeekDBSQLStore(url, initialize_schema=True)
    client.connect()
    try:
        repo = MemoryRepository(client)
        for joint in ("thumb", "index"):
            memory_id = repo.store(MemoryItem(
                memory_type="failure", robot_id="rh56_rps_robot", title=f"{joint} 热退化",
                document=f"{joint} 热漂移 joint_not_reached", memory_id=f"prior-{joint}",
                body_id=args.body, task_id="rh56_rps", joint_name=joint,
                failure_type="joint_not_reached", outcome="failure", evidence_refs=[f"trial-{joint}"],
                metadata={"recovery_hint": "增加回合间冷却"},
            ))
            ApplicabilityStore(client).upsert(ApplicabilityEnvelope(
                memory_id=memory_id, body_ids=[args.body], task_ids=["rh56_rps"], joints=[joint],
                temperature_min=55, temperature_max=60, regime_labels=["THERMAL_TRACKING_DEGRADATION"],
                envelope_type="validated", evidence_count=4, success_count=3, confidence=0.85,
            ))
        review("拇指热机 冷却", "SUGGEST", 23)
        review("食指热机 冷却", "ABSTAIN", 2)
        review("如果拇指未到位", "ABSTAIN", 23)
        review("中指热机 冷却", "ABSTAIN", None)
        assert repo.forget("prior-thumb")[0]
        assert repo.get("prior-thumb") is None
        review("拇指热机 冷却", "ABSTAIN", 23)
        assert how.SelectiveRiskLedger(client, domain="HARDWARE").metrics()["eligible"] == 0
        assert how.SelectiveRiskLedger(client, domain="REPLAY").metrics()["eligible"] == 5
        assert raw.read_bytes() == original
    finally:
        client.disconnect()


def _clocked_recording(root):
    raw = _hot_recording(root)
    rows = list(map(json.loads, raw.read_text().splitlines()))
    for i, frame in enumerate(rows[2::3]):
        ns = frame["timestamp_ns"]
        frame.update(
            stream_id="right-verification",
            clock_id="utc",
            clock_epoch=8,
            source_timestamp_ns=ns,
            source_sequence=i,
            sync_error_ns=0,
            received_timestamp_ns=ns,
            persisted_timestamp_ns=ns + 10_000_000,
            frame_id="right-base",
            calibration_revision="v1",
        )
    return raw, rows


def _write_rows(raw, rows):
    raw.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("clock_epoch", 9, "clock_epoch"),
        ("clock_epoch", True, "clock_epoch"),
        ("clock_id", "monotonic", "clock_id"),
        ("clock_id", "host_utc", "clock_id"),
        ("source_sequence", 8, "source_sequence"),
        ("source_sequence", 11, "source_sequence_gap"),
        ("source_sequence", None, "source_sequence"),
        ("stream_id", "different-hand", "stream_id"),
        ("source_timestamp_ns", int(T0 * 1e9), "source_timestamp_ns"),
        ("source_timestamp_ns", "123", "source_timestamp_ns"),
        ("received_timestamp_ns", int((T0 + 132.5) * 1e9) - 1, "received_timestamp_ns"),
        ("persisted_timestamp_ns", int((T0 + 134) * 1e9), "persisted_timestamp_ns"),
        ("sync_error_ns", 500_000_001, "sync_error_ns"),
        ("frame_id", "other", "frame_id"),
        ("calibration_revision", "v2", "calibration_revision"),
    ],
)
def test_clock_conflict_stops_replay_before_retrieval(
    tmp_path, monkeypatch, capsys, field, value, reason
):
    raw, rows = _clocked_recording(tmp_path)
    rows[-2][field] = value
    _write_rows(raw, rows)
    monkeypatch.setattr(how, "_open_knowledge", lambda args: pytest.fail("read rejected recording"))
    args = _args(tmp_path)
    assert regime.cmd_regime_replay(args) == 2
    assert reason in json.loads(capsys.readouterr().out)["error"]
    assert how.cmd_how_decide(args) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["action"] == "ABSTAIN" and reason in result["error"]


def test_valid_capture_clock_reports_distinct_source_and_result_availability(tmp_path, capsys):
    raw, rows = _clocked_recording(tmp_path)
    rows[-1]["persisted_timestamp_ns"] = rows[-1]["timestamp_ns"] + 100_000_000
    _write_rows(raw, rows)
    assert regime.cmd_regime_status(_args(tmp_path)) == 0
    snapshot = json.loads(capsys.readouterr().out)
    assert snapshot["regime"]["timestamp"] == T0 + 133.6
    assert snapshot["regime"]["position_error_p95"] == 23
    assert snapshot["verification"]["clock_epoch"] == 8
    assert snapshot["verification"]["source_timestamp_ns"] == rows[-2]["timestamp_ns"]
    assert snapshot["verification"]["source_sequence"] == 9
    assert snapshot["verification"]["persisted_timestamp_ns"] == rows[-2]["persisted_timestamp_ns"]
    assert snapshot["verification"]["status"] == "observed"


@pytest.mark.parametrize("change", ["missing", "stale", "serial_timeout", "missing_joint"])
def test_latest_position_gap_cannot_borrow_previous_p95(tmp_path, capsys, change):
    raw, rows = _clocked_recording(tmp_path)
    frame = rows[-2]
    if change == "missing":
        del rows[-2]
    elif change == "serial_timeout":
        frame["payload"]["serial_timeout"] = True
    elif change == "missing_joint":
        frame["payload"]["position_error"] = {}
    else:
        frame["persisted_timestamp_ns"] = frame["timestamp_ns"] + 500_000_001
    _write_rows(raw, rows)
    assert regime.cmd_regime_replay(_args(tmp_path)) == 0
    history = json.loads(capsys.readouterr().out)["timeline"]
    assert history[-2]["position_error_p95"] == 23
    assert history[-1]["position_error_p95"] is None
    assert history[-1]["verification"]["status"] == change
    assert regime.cmd_regime_status(_args(tmp_path)) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["verification"] == history[-1]["verification"]
    assert "position_error" in report["regime"]["missing_features"]
    assert not any(ref.startswith("feedback_") for ref in report["regime"]["evidence_refs"])


def test_tracking_recovers_with_new_evidence_only(tmp_path, capsys):
    raw, rows = _clocked_recording(tmp_path)
    rows[-5]["payload"]["serial_timeout"] = True
    payload = rows[-2]["payload"]
    payload["actual"]["thumb"] = 381
    payload["position_error"]["thumb"] = -1
    _write_rows(raw, rows)
    assert regime.cmd_regime_status(_args(tmp_path)) == 0
    snapshot = json.loads(capsys.readouterr().out)["regime"]
    assert snapshot["position_error_p95"] == 2
    assert [ref for ref in snapshot["evidence_refs"] if ref.startswith("feedback_")] == [
        "feedback_20"
    ]


def test_recorder_order_cannot_be_repaired_by_sorting_rounds(tmp_path, capsys):
    raw = _hot_recording(tmp_path)
    rows = list(map(json.loads, raw.read_text().splitlines()))
    rows[-4], rows[-1] = rows[-1], rows[-4]
    _write_rows(raw, rows)
    assert regime.cmd_regime_status(_args(tmp_path)) == 2
    assert "round" in json.loads(capsys.readouterr().out)["error"]


def test_stale_health_cannot_supply_the_last_temperature(tmp_path, capsys):
    raw = _hot_recording(tmp_path)
    rows = list(map(json.loads, raw.read_text().splitlines()))
    _write_rows(raw, rows[:-9] + [r for r in rows[-9:] if r["event_type"] != "health_check"])
    assert regime.cmd_regime_status(_args(tmp_path)) == 0
    snapshot = json.loads(capsys.readouterr().out)["regime"]
    assert snapshot["temperature_c"] is None
    assert snapshot["temperature_slope_c_per_min"] is None
    assert "temperature_c" in snapshot["missing_features"]


@pytest.mark.parametrize("kind", ["round", "health", "feedback"])
def test_capture_epoch_change_cannot_enter_envelope(tmp_path, kind):
    from rosclaw.memory.regime.session_envelopes import build_session_envelopes
    from tests.memory.v2.regime.test_session_envelopes import _seed_memory

    raw, rows = _clocked_recording(tmp_path)
    start = {"round": 3, "health": 1, "feedback": 2}[kind]
    for i, item in enumerate(rows[start::3]):
        item.update(
            clock_id="utc",
            clock_epoch=8,
            source_sequence=i,
            source_timestamp_ns=item["timestamp_ns"],
            stream_id=kind,
        )
    rows[start - 4]["clock_epoch"] = 9
    _write_rows(raw, rows)
    store = InMemoryStructuredStore()
    store.connect()
    _seed_memory(store, "p")
    report = build_session_envelopes(raw.parents[1], store)
    assert not report["ok"] and "clock_epoch" in report["reason"]
    assert store.count("memory_applicability") == 0


def test_late_health_event_cannot_rewrite_observations():
    prior = _round_event(1, T0)
    assert extract_samples([prior, _telemetry_event(57, T0)])[0].temperature_c is None
    body = _telemetry_event(57, T0)
    body.update(
        clock_epoch=2,
        clock_id="utc",
        source_sequence=1,
        stream_id="health",
        source_timestamp_ns=int((T0 - 21) * 1e9),
    )
    assert extract_samples([body, prior])[0].temperature_c is None
    body.update(
        source_timestamp_ns=body["timestamp_ns"], persisted_timestamp_ns=body["timestamp_ns"] + 1
    )
    assert extract_samples([body, prior])[0].temperature_c is None


@pytest.mark.parametrize("bad", ["round", "health", "verification", "timestamp_utc"])
def test_late_or_inconsistent_capture_is_rejected(tmp_path, capsys, bad):
    raw, rows = _clocked_recording(tmp_path)
    if bad == "round":
        rows[-1]["received_timestamp_ns"] = True
    elif bad == "health":
        rows[-3]["timestamp_ns"] = int(T0 * 1e9)
    elif bad == "timestamp_utc":
        rows[-2]["timestamp_utc"] = rows[-5]["timestamp_utc"]
    else:
        rows[-2], rows[-1] = rows[-1], rows[-2]
    _write_rows(raw, rows)
    assert regime.cmd_regime_status(_args(tmp_path)) == 2
    assert "error" in json.loads(capsys.readouterr().out)


def test_threshold_is_inclusive_and_log_times_remain_exact(tmp_path, capsys):
    raw, rows = _clocked_recording(tmp_path)
    frame = rows[-2]
    frame["persisted_timestamp_ns"] = frame["timestamp_ns"] + 500_000_000
    _write_rows(raw, rows)
    assert regime.cmd_regime_status(_args(tmp_path)) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["verification"]["status"] == "observed"
    assert result["verification"]["age_upper_bound_ns"] == 500_000_000
    frame["sync_error_ns"] = 1
    _write_rows(raw, rows)
    assert regime.cmd_regime_status(_args(tmp_path)) == 0
    stale = json.loads(capsys.readouterr().out)
    assert stale["verification"]["status"] == "stale"
    assert stale["verification"]["age_upper_bound_ns"] == 500_000_001
    assert stale["regime"]["position_error_p95"] is None


@pytest.mark.parametrize("fault", ["none", "gap", "epoch", "stale"])
def test_runtime_recorder_and_mcap_preserve_feedback_clock(tmp_path, fault):
    from datetime import UTC, datetime, timedelta

    from rosclaw.memory.regime.session_samples import recorded_regime_inputs
    from rosclaw.practice.config import RecorderConfig
    from rosclaw.practice.recorder import PracticeRecorder
    from rosclaw.practice.storage.layout import PracticeLayout
    from rosclaw.runtime import RuntimeBus
    from rosclaw.runtime.event import RuntimeEvent

    reader = pytest.importorskip("mcap.reader")
    body = "rh56_right_01"
    base = datetime.fromtimestamp(T0, UTC)
    bus = RuntimeBus()
    recorder = PracticeRecorder(
        bus,
        data_root=tmp_path,
        config=RecorderConfig(mcap_enabled=True),
        publish_to_event_bus=False,
    )
    recorder.initialize()
    recorder.start()
    try:
        bus.publish(
            RuntimeEvent(
                type="practice.start",
                source="test",
                body_id=body,
                timestamp=base,
                payload={"practice_id": "clock", "robot_id": "lab", "task_id": "rh56_rps"},
            )
        )
        for i in range(2):
            offset = timedelta(seconds=8 * i + 1)
            end = _round_event(i, T0 + offset.total_seconds())
            frame = _feedback_for(end, i)
            source_ns = frame["timestamp_ns"]
            delay = 501 if fault == "stale" and i else 25
            recorder.record_sample(
                RuntimeEvent(
                    type="physical_feedback_event",
                    source="runtime",
                    body_id=body,
                    timestamp=base + offset + timedelta(milliseconds=500 + delay),
                    payload=frame["payload"],
                    metadata={
                        "clock_id": "utc",
                        "clock_epoch": 3 + (i if fault == "epoch" else 0),
                        "stream_id": "test-rh56",
                        "source_timestamp_ns": source_ns,
                        "source_sequence": i * (2 if fault == "gap" else 1),
                        "sync_error_ns": 50,
                        "frame_id": "hand-base",
                    },
                )
            )
            recorder.record_sample(
                RuntimeEvent(
                    type=end["event_type"],
                    source="runtime",
                    body_id=body,
                    timestamp=base + offset + timedelta(seconds=1.5),
                    payload=end["payload"],
                )
            )
        bus.publish(
            RuntimeEvent(
                type="practice.stop",
                source="test",
                timestamp=base + timedelta(seconds=12),
                payload={"outcome": "SUCCESS"},
            )
        )
    finally:
        recorder.stop()
    layout = PracticeLayout(tmp_path)
    raw = layout.events_jsonl_path("clock")
    rows = list(map(json.loads, raw.read_text().splitlines()))
    with layout.mcap_path("clock").open("rb") as f:
        messages = [m for _, _, m in reader.make_reader(f).iter_messages(log_time_order=False)]
    assert len(rows) == len(messages) == 4
    assert [json.loads(m.data) for m in messages] == rows
    assert rows[2]["source_timestamp_ns"] == source_ns
    assert messages[2].log_time - source_ns == delay * 1_000_000
    if fault in {"gap", "epoch"}:
        with pytest.raises(
            ValueError, match="source_sequence_gap" if fault == "gap" else "clock_epoch"
        ):
            recorded_regime_inputs(raw.parents[1], hand="right")
    else:
        scope, _, samples = recorded_regime_inputs(raw.parents[1], hand="right")
        assert scope["task_id"] == "rh56_rps"
        assert samples[0].position_error == 23
        assert samples[1].position_error == (None if fault == "stale" else 23)
        assert samples[1].available_at == T0 + 10.5
        assert samples[1].verification["age_upper_bound_ns"] == delay * 1_000_000 + 50


def test_temperature_gap_resets_slope_qualification(tmp_path, capsys):
    raw = _hot_recording(tmp_path)
    rows = list(map(json.loads, raw.read_text().splitlines()))
    # A fresh short fragment must not inherit the pre-gap window length.
    for event in rows[1::3]:
        event["payload"]["right"]["temperature_c"] = {"thumb": 40}
    rows[-9]["payload"]["right"]["temperature_c"] = {}
    rows[-3]["payload"]["right"]["temperature_c"] = {"thumb": 48}
    rows = [r for r in rows if r["event_type"] != "physical_feedback_event"]
    for event in rows[2::2]:
        event["payload"]["round"].update(
            robot_gesture_verified=True, result="draw", robot_gesture_failure_reason=None
        )
    _write_rows(raw, rows)
    assert regime.cmd_regime_status(_args(tmp_path)) == 0
    snapshot = json.loads(capsys.readouterr().out)["regime"]
    assert snapshot["temperature_c"] == 48
    assert snapshot["regime_label"] == "COLD_HEALTHY"


def test_backfill_does_not_extrapolate_slope_through_missing_rounds():
    from rosclaw.memory.regime.session_envelopes import features_from_samples

    events = [
        _telemetry_event(42, T0),
        _round_event(1, T0),
        _round_event(2, T0 + 40),
        _telemetry_event(47, T0 + 80),
        _round_event(3, T0 + 80),
    ]
    features = features_from_samples(extract_samples(events))
    assert (features.temperature_min, features.temperature_max) == (42, 47)
    assert features.temperature_slope is None


def test_recorder_does_not_disclose_a_result_before_its_commit(tmp_path, capsys):
    raw, rows = _clocked_recording(tmp_path)
    rows[3]["persisted_timestamp_ns"] = rows[4]["timestamp_ns"] + 1
    _write_rows(raw, rows)
    assert regime.cmd_regime_status(_args(tmp_path)) == 2
    assert "overlap" in json.loads(capsys.readouterr().out)["error"]


def test_round_start_cannot_be_after_its_resolved_record(tmp_path, capsys):
    raw, rows = _clocked_recording(tmp_path)
    rows[-1]["timestamp_ns"] -= 2_000_000_000
    _write_rows(raw, rows)
    assert regime.cmd_regime_status(_args(tmp_path)) == 2
    assert "round" in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize("kind", ["health", "round"])
def test_two_declared_epochs_do_not_form_one_regime(tmp_path, capsys, kind):
    raw, rows = _clocked_recording(tmp_path)
    start = 1 if kind == "health" else 3
    for i, event in enumerate(rows[start::3]):
        event.update(
            clock_id="utc",
            clock_epoch=7,
            source_timestamp_ns=event["timestamp_ns"],
            source_sequence=i,
            stream_id=kind,
        )
    _write_rows(raw, rows)
    assert regime.cmd_regime_status(_args(tmp_path)) == 2
    assert "clock_epoch" in json.loads(capsys.readouterr().out)["error"]


def test_verify_stream_cannot_mix_scope_via_runtime_labels(tmp_path, capsys):
    raw, rows = _clocked_recording(tmp_path)
    rows[-2]["source"] = "sandbox"
    _write_rows(raw, rows)
    assert regime.cmd_regime_status(_args(tmp_path)) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["verification"]["status"] == "missing"
    assert result["regime"]["position_error_p95"] is None


def test_nominal_quarter_second_does_not_lose_128_nanoseconds(tmp_path, capsys):
    raw, rows = _clocked_recording(tmp_path)
    frame = rows[-2]
    # Derive the nanosecond stamp independently of the floating point payload.
    source = int(T0 + 132) * 1_000_000_000 + 250_000_000
    frame["source_timestamp_ns"] = source
    frame["payload"]["timestamp"] = T0 + 132.25
    frame["persisted_timestamp_ns"] = source + 500_000_000
    _write_rows(raw, rows)
    assert regime.cmd_regime_status(_args(tmp_path)) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["verification"]["status"] == "observed"
    assert result["verification"]["source_timestamp_ns"] == source
    assert result["verification"]["age_ns"] == 500_000_000
    # One nanosecond past the boundary must still be detected.
    frame["persisted_timestamp_ns"] += 1
    _write_rows(raw, rows)
    assert regime.cmd_regime_status(_args(tmp_path)) == 0
    assert json.loads(capsys.readouterr().out)["verification"]["status"] == "stale"


def test_quarter_second_resolution_at_new_round_boundary(tmp_path, capsys):
    raw, rows = _clocked_recording(tmp_path)
    frame, last = rows[-2:]
    end = int(T0 + 133) * 1_000_000_000 + 250_000_000
    last["payload"]["round"]["ended_at"] = T0 + 133.25
    last["timestamp_ns"] = end
    frame["source_timestamp_ns"] = end - 300_000_000
    frame["payload"]["timestamp"] = T0 + 132.95
    frame.update(timestamp_ns=end, received_timestamp_ns=end, persisted_timestamp_ns=end)
    del frame["timestamp_utc"]
    _write_rows(raw, rows)
    assert regime.cmd_regime_status(_args(tmp_path)) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["regime"]["timestamp"] == T0 + 133.25
    assert result["verification"]["status"] == "observed"
