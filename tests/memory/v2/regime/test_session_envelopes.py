"""Session envelope backfill tests (distill → RegimeMatcher link).

The gap this covers: distillation stored memories with regime metadata
but never wrote ``memory_applicability`` rows, so the matcher answered
"not applicable" for every real memory.  These tests pin the honest
semantics of the backfill: measured-only features, monotone widening,
practice_id idempotency, and regime-differentiated matching.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rosclaw.memory.gate import MemoryWriteGate
from rosclaw.memory.models import MemoryItem
from rosclaw.memory.regime import (
    ApplicabilityStore,
    OperatingRegime,
    RegimeMatcher,
    empty_regime,
)
from rosclaw.memory.regime.session_envelopes import (
    BUILDER_TAG,
    build_session_envelopes,
    features_from_samples,
)
from rosclaw.memory.regime.session_samples import extract_samples
from rosclaw.memory.repository import MemoryRepository
from rosclaw.memory.seekdb_client import InMemoryKnowledgeStore

T0 = 1_785_300_000.0


def _telemetry_event(temp: float, ts: float) -> dict:
    return {
        "event_type": "health_check",
        "timestamp_ns": int(ts * 1e9),
        "payload": {"right": {"temperature_c": {"index": temp, "thumb": temp - 1}}},
    }


def _round_event(index: int, ts: float, result: str = "win") -> dict:
    return {
        "event_type": "rps.stress.round.resolved",
        "event_id": f"evt_{index:04d}",
        "timestamp_ns": int(ts * 1e9),
        "payload": {
            "round": {
                "round_id": f"stress_{index:06d}",
                "started_at": ts,
                "ended_at": ts + 1.5,
                "result": result,
                "robot_gesture_verified": result != "invalid",
                "robot_gesture_failure_reason": "joint_not_reached"
                if result == "invalid"
                else None,
            }
        },
    }


def _write_session(
    root: Path,
    practice_id: str,
    *,
    temp_start: float,
    temp_end: float,
    rounds: int = 10,
    invalid_every: int = 5,
) -> Path:
    session = root / "sessions" / practice_id
    (session / "raw").mkdir(parents=True)
    events = [
        {
            "event_type": "practice.session_started",
            "practice_id": practice_id,
            "session_id": f"sess_{practice_id}",
            "robot_id": "rh56_rps_robot",
            "task_id": "rh56_rps",
            "body_id": "rh56_right_01",
            "timestamp_ns": int(T0 * 1e9),
            "payload": {},
        }
    ]
    for i in range(rounds):
        ts = T0 + 60 + i * 8.0
        temp = temp_start + (temp_end - temp_start) * (i / max(1, rounds - 1))
        events.append(_telemetry_event(temp, ts))
        result = "invalid" if (i + 1) % invalid_every == 0 else "win"
        events.append(_round_event(i + 1, ts, result))
    with (session / "raw" / "events.jsonl").open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")
    return session


def _seed_memory(
    store: InMemoryKnowledgeStore, practice_id: str, *, memory_id: str = "mem_x"
) -> None:
    store.insert(
        "memory_items",
        {
            "id": memory_id,
            "memory_type": "failure",
            "robot_id": "rh56_rps_robot",
            "session_id": f"sess_{practice_id}",
            "practice_id": practice_id,
            "body_id": "rh56_right_01",
            "task_id": "rh56_rps",
            "gesture_name": "rock",
            "failure_type": "joint_not_reached",
            "outcome": "failure",
            "status": "active",
        },
    )


def test_features_from_samples_measured_only() -> None:
    events = [
        _telemetry_event(40.0, T0),
        _round_event(1, T0, "win"),
        _telemetry_event(46.0, T0 + 120),
        _round_event(2, T0 + 120, "invalid"),
    ]
    samples = extract_samples(events)
    features = features_from_samples(samples)
    assert features.temperature_min == 40.0
    assert features.temperature_max == 46.0
    assert features.temperature_slope is not None and features.temperature_slope > 0
    assert features.invalid_rate == 0.5
    assert features.rounds == 2
    # position_error_p95 is never invented.
    assert "position_error_p95" not in features.measured


def test_features_missing_temperature_stays_unbounded() -> None:
    events = [_round_event(1, T0, "win"), _round_event(2, T0 + 8, "win")]
    features = features_from_samples(extract_samples(events))
    assert features.temperature_min is None
    assert "temperature_c" not in features.measured


def test_backfill_creates_observed_envelope(tmp_path: Path) -> None:
    store = InMemoryKnowledgeStore()
    session = _write_session(tmp_path, "prac_hot", temp_start=46.0, temp_end=52.0)
    _seed_memory(store, "prac_hot")

    result = build_session_envelopes(session, store)
    assert result["ok"] and result["envelopes_created"] == 1

    envelopes = ApplicabilityStore(store).for_memory("mem_x")
    assert len(envelopes) == 1
    env = envelopes[0]
    assert env.envelope_type == "observed"
    assert env.reason == BUILDER_TAG
    assert env.temperature_min == 46.0
    assert env.temperature_max == 52.0
    assert env.evidence_count == 1
    assert env.failure_count == 1
    assert env.evidence_refs == ["prac_hot"]
    assert env.gestures == ["rock"]
    assert env.failure_types == ["joint_not_reached"]
    assert "temperature_c" in env.required_features


def test_backfill_independent_envelopes_per_memory(tmp_path: Path) -> None:
    store = InMemoryKnowledgeStore()
    hot = _write_session(tmp_path, "prac_hot", temp_start=46.0, temp_end=52.0)
    cold = _write_session(tmp_path, "prac_cold", temp_start=34.0, temp_end=38.0, invalid_every=3)
    _seed_memory(store, "prac_hot", memory_id="mem_hot")
    _seed_memory(store, "prac_cold", memory_id="mem_cold")

    build_session_envelopes(hot, store)
    build_session_envelopes(cold, store)

    hot_env = ApplicabilityStore(store).for_memory("mem_hot")[0]
    cold_env = ApplicabilityStore(store).for_memory("mem_cold")[0]
    assert (hot_env.temperature_min, hot_env.temperature_max) == (46.0, 52.0)
    assert (cold_env.temperature_min, cold_env.temperature_max) == (34.0, 38.0)
    assert cold_env.evidence_refs == ["prac_cold"]


def test_backfill_idempotent_per_session(tmp_path: Path) -> None:
    store = InMemoryKnowledgeStore()
    session = _write_session(tmp_path, "prac_hot", temp_start=46.0, temp_end=52.0)
    _seed_memory(store, "prac_hot")
    build_session_envelopes(session, store)
    again = build_session_envelopes(session, store)
    assert again["envelopes_created"] == 0
    assert again["envelopes_already_counted"] == 1
    env = ApplicabilityStore(store).for_memory("mem_x")[0]
    assert env.evidence_count == 1


def _regime(temp: float, failure_rate: float) -> OperatingRegime:
    regime = empty_regime(
        robot_id="rh56_rps_robot", body_id="rh56_right_01", task_id="rh56_rps", now=T0
    )
    regime.temperature_c = temp
    regime.temperature_slope_c_per_min = 0.1
    regime.session_elapsed_sec = 300.0
    regime.cumulative_action_count = 40
    regime.recent_failure_rate = failure_rate
    regime.gesture_name = "rock"
    return regime


def _failure(practice: str, event: str = "evt_0010", **overrides) -> MemoryItem:
    values = {
        "robot_id": "rh56_rps_robot",
        "body_id": "rh56_right_01",
        "task_id": "rh56_rps",
        "memory_type": "failure",
        "practice_id": practice,
        "session_id": f"sess_{practice}",
        "outcome": "failure",
        "title": "Finger failed",
        "document": "Right hand failed to reach target.",
        "failure_type": "joint_not_reached",
        "evidence_refs": [event],
    }
    return MemoryItem(**{**values, **overrides})


def _check_local_event_identity(tmp_path, store):
    cold = _write_session(tmp_path, "prac_cold", temp_start=34, temp_end=38)
    hot = _write_session(tmp_path, "prac_hot", temp_start=46, temp_end=52)
    repo = MemoryRepository(store)
    gate = MemoryWriteGate(repo)
    key = repo.store(_failure("prac_cold"))
    assert build_session_envelopes(cold, store)["envelopes_created"] == 1
    assert build_session_envelopes(hot, store)["memories"] == 0
    candidate = _failure("prac_hot")
    decision = gate.evaluate(candidate)
    assert decision.decision == "MERGE"
    assert repo.apply_decision(candidate, decision) == key
    assert gate.evaluate(_failure("prac_hot")).decision == "IGNORE"
    assert gate.evaluate(_failure("prac_cold")).decision == "IGNORE"
    evidence = repo.evidence_for(key)
    assert len(evidence) == 2
    assert len({ev.artifact_uri for ev in evidence if ev.artifact_uri}) == 2
    assert {ev.source_event_id for ev in evidence} == {"evt_0010"}
    assert build_session_envelopes(hot, store)["envelopes_merged"] == 1
    assert build_session_envelopes(hot, store)["envelopes_already_counted"] == 1
    (env,) = ApplicabilityStore(store).for_memory(key)
    assert (env.evidence_count, env.temperature_min, env.temperature_max) == (2, 34, 52)


def test_local_event_identity(tmp_path):
    _check_local_event_identity(tmp_path, InMemoryKnowledgeStore())


def test_replay_and_reconfirmation_are_distinct():
    store = InMemoryKnowledgeStore()
    repo = MemoryRepository(store)
    repo.store(_failure("prac_cold"))
    assert MemoryWriteGate(repo).evaluate(_failure("prac_hot")).decision == "MERGE"


def test_supersession_retains_original_evidence_sources():
    store = InMemoryKnowledgeStore()
    repo = MemoryRepository(store)
    first = repo.store(_failure("old"))
    repo.merge_into(first, _failure("another"))
    second = repo.supersede(first, _failure("new", "evt_0009"))
    before = {(e.source_event_id, e.artifact_uri) for e in repo.evidence_for(first)}
    after = {(e.source_event_id, e.artifact_uri) for e in repo.evidence_for(second)}
    assert len(before) == 2 and len(after) == 3 and before < after
    assert len({uri for _, uri in after if uri}) == 3
    assert MemoryWriteGate(repo).evaluate(_failure("new")).decision == "MERGE"


def test_unqualified_legacy_event_cannot_reconfirm_another_practice(tmp_path):
    store = InMemoryKnowledgeStore()
    hot = _write_session(tmp_path, "prac_hot", temp_start=46, temp_end=52)
    _seed_memory(store, "prac_cold", memory_id="mem_shared")
    store.insert(
        "memory_evidence",
        {
            "id": "evd_hot_1",
            "memory_id": "mem_shared",
            "evidence_type": "practice_event",
            "source_event_id": "evt_0010",
            "confidence": 1.0,
        },
    )
    assert build_session_envelopes(hot, store)["memories"] == 0


def test_backfill_discovers_reconfirmed_memory_via_evidence(tmp_path: Path) -> None:
    """MERGE retains the cold origin, and also records a qualified hot event."""
    store = InMemoryKnowledgeStore()
    cold = _write_session(tmp_path, "prac_cold", temp_start=34.0, temp_end=38.0)
    hot = _write_session(tmp_path, "prac_hot", temp_start=46.0, temp_end=52.0)
    repo = MemoryRepository(store)
    repo.store(_failure("prac_cold", memory_id="mem_shared"))
    assert repo.merge_into("mem_shared", _failure("prac_hot"))

    build_session_envelopes(cold, store)
    result = build_session_envelopes(hot, store)
    assert result["envelopes_merged"] == 1

    env = ApplicabilityStore(store).for_memory("mem_shared")[0]
    assert env.evidence_count == 2
    assert env.temperature_min == 34.0 and env.temperature_max == 52.0
    assert set(env.evidence_refs) == {"prac_cold", "prac_hot"}


def test_matcher_prefers_regime_matching_envelope(tmp_path: Path) -> None:
    """The self-loop payoff: one memory observed in BOTH a cold and a hot
    session must score higher in the regime it was observed in."""
    store = InMemoryKnowledgeStore()
    cold = _write_session(tmp_path, "prac_cold", temp_start=34.0, temp_end=38.0)
    hot = _write_session(tmp_path, "prac_hot", temp_start=46.0, temp_end=52.0)
    _seed_memory(store, "prac_cold", memory_id="mem_shared")
    build_session_envelopes(cold, store)
    _seed_memory(store, "prac_hot", memory_id="mem_shared")
    result = build_session_envelopes(hot, store)
    assert result["envelopes_merged"] == 1

    env = ApplicabilityStore(store).for_memory("mem_shared")[0]
    assert env.evidence_count == 2
    assert env.temperature_min == 34.0 and env.temperature_max == 52.0
    assert set(env.evidence_refs) == {"prac_cold", "prac_hot"}

    matcher = RegimeMatcher()
    envelopes = ApplicabilityStore(store).for_memory("mem_shared")
    cold_match = matcher.match("mem_shared", envelopes, _regime(36.0, 0.2))
    hot_match = matcher.match("mem_shared", envelopes, _regime(51.0, 0.2))
    far_match = matcher.match("mem_shared", envelopes, _regime(70.0, 0.2))
    assert cold_match.score > 0 and hot_match.score > 0
    assert far_match.score < cold_match.score  # out-of-envelope penalized
    # A memory with no envelopes at all stays inert (the pre-fix behavior).
    no_env = matcher.match("mem_nothing", [], _regime(36.0, 0.2))
    assert not no_env.applicable


@pytest.mark.parametrize(
    "change",
    [
        {"robot_id": "other"},
        {"body_id": "rh56_left_01"},
        {"body_id": "rh56_right_02"},
        {"task_id": "other"},
        {"task_id": None},
        {"session_id": "sess_other"},
        {"session_id": None},
        {"tenant_id": "other"},
        {"project_id": "other"},
        {"site_id": "other"},
        {"skill_id": "other"},
        {"policy_id": "other"},
        {"status": "quarantined"},
        {"status": "superseded"},
        {"expires_at": 1.0},
    ],
)
def test_direct_and_merged_rows_require_matching_active_scope(tmp_path, change):
    session = _write_session(tmp_path, "p", temp_start=46, temp_end=52)
    store = InMemoryKnowledgeStore()
    repo = MemoryRepository(store)
    repo.store(_failure("p", **change))
    assert build_session_envelopes(session, store)["memories"] == 0
    assert store.count("memory_applicability") == 0


@pytest.mark.parametrize("field", ["practice_id", "session_id", "robot_id", "task_id"])
def test_mixed_capture_rejected_before_envelope_write(tmp_path, field):
    session = _write_session(tmp_path, "p", temp_start=46, temp_end=52)
    store = InMemoryKnowledgeStore()
    _seed_memory(store, "p")
    path = session / "raw" / "events.jsonl"
    with path.open("a") as stream:
        stream.write(json.dumps({**_telemetry_event(90, T0 + 81), field: "other"}) + "\n")
    assert not build_session_envelopes(session, store)["ok"]
    assert store.count("memory_applicability") == 0


def test_no_rounds_cannot_create_unbounded_observation(tmp_path):
    session = _write_session(tmp_path, "p", temp_start=46, temp_end=52, rounds=0)
    store = InMemoryKnowledgeStore()
    _seed_memory(store, "p")
    assert not build_session_envelopes(session, store)["ok"]
    assert store.count("memory_applicability") == 0


def test_incomplete_evidence_query_cannot_report_success(tmp_path):
    class Broken(InMemoryKnowledgeStore):
        def query(self, table, *args, **kwargs):
            if table == "memory_evidence":
                raise RuntimeError("missing evidence")
            return super().query(table, *args, **kwargs)

    session = _write_session(tmp_path, "p", temp_start=46, temp_end=52)
    store = Broken()
    _seed_memory(store, "p")
    with pytest.raises(RuntimeError, match="missing evidence"):
        build_session_envelopes(session, store)
    assert store.count("memory_applicability") == 0


def test_session_query_is_qualified_and_not_truncated(tmp_path):
    class Scoped(InMemoryKnowledgeStore):
        def query(self, table, filters=None, **kwargs):
            if table == "memory_evidence":
                assert filters and filters.get("evidence_type") == "practice_event"
                assert filters.get("artifact_uri")
            return super().query(table, filters=filters, **kwargs)

    session = _write_session(tmp_path, "p", temp_start=46, temp_end=52)
    store = Scoped()
    for n in range(1001):
        _seed_memory(store, "p", memory_id=f"mem_{n}")
    assert build_session_envelopes(session, store)["envelopes_created"] == 1001


def test_unscoped_legacy_backfill_cannot_influence_match_or_new_envelope(tmp_path):
    from rosclaw.memory.regime import ApplicabilityEnvelope

    session = _write_session(tmp_path, "p", temp_start=46, temp_end=52)
    store = InMemoryKnowledgeStore()
    _seed_memory(store, "p")
    prior = ApplicabilityEnvelope(
        memory_id="mem_x",
        reason="session_envelope_backfill",
        evidence_count=12,
        confidence=0.8,
        temperature_min=10,
        temperature_max=99,
    )
    ApplicabilityStore(store).upsert(prior)
    assert not RegimeMatcher().match("mem_x", [prior], _regime(40, 0.1)).applicable
    assert build_session_envelopes(session, store)["envelopes_created"] == 1
    rows = ApplicabilityStore(store).for_memory("mem_x")
    assert len(rows) == 2
    (fresh,) = [row for row in rows if row.reason == BUILDER_TAG]
    assert (fresh.temperature_min, fresh.temperature_max, fresh.evidence_count) == (46, 52, 1)


def test_non_practice_and_unobserved_events_cannot_reconfirm(tmp_path):
    store = InMemoryKnowledgeStore()
    repo = MemoryRepository(store)
    session = _write_session(tmp_path, "p", temp_start=46, temp_end=52)
    key = repo.store(_failure("other"))
    repo.merge_into(key, _failure("p", event="evt_absent"))
    repo.merge_into(key, _failure("p", episode_id="evt_0010"))
    assert build_session_envelopes(session, store)["memories"] == 0


def test_merged_evidence_must_match_session_and_task(tmp_path):
    store = InMemoryKnowledgeStore()
    repo = MemoryRepository(store)
    session = _write_session(tmp_path, "p", temp_start=46, temp_end=52)
    key = repo.store(_failure("other"))
    repo.merge_into(key, _failure("p", session_id="sess_OTHER"))
    other = repo.store(_failure("other", task_id="other_task"))
    repo.merge_into(other, _failure("p", task_id="other_task"))
    assert build_session_envelopes(session, store)["memories"] == 0


def test_session_statistics_do_not_invent_success_or_equate_invalid_with_failed(tmp_path):
    store = InMemoryKnowledgeStore()
    repo = MemoryRepository(store)
    key = repo.store(_failure("cold", outcome=None))
    repo.merge_into(key, _failure("hot", outcome=None))
    for practice in ("hot", "cold"):
        session = _write_session(tmp_path, practice, temp_start=46, temp_end=52)
        path = session / "raw" / "events.jsonl"
        events = list(map(json.loads, path.read_text().splitlines()))
        # A round can be invalid even when the robot's gesture was verified.
        events[-1]["payload"]["round"].update(
            robot_gesture_failure_reason=None,
            robot_gesture_verified=True,
        )
        path.write_text("".join(json.dumps(ev) + "\n" for ev in events))
        result = build_session_envelopes(session, store)
        assert result["invalid_rate"] == 0.2
    (env,) = ApplicabilityStore(store).for_memory(key)
    assert (env.recent_failure_rate_min, env.recent_failure_rate_max) == (0.1, 0.1)
    assert (env.evidence_count, env.failure_count, env.success_count) == (2, 0, 0)


def test_store_retains_new_source_even_when_evaluation_raced():
    repo = MemoryRepository(InMemoryKnowledgeStore())
    first, second = _failure("cold"), _failure("hot")
    gate = MemoryWriteGate(repo)
    decisions = [gate.evaluate(candidate) for candidate in (first, second)]
    assert [d.decision for d in decisions] == ["STORE", "STORE"]
    key = repo.apply_decision(first, decisions[0])
    assert repo.apply_decision(second, decisions[1]) == key
    assert repo.get(key).practice_id == "cold"
    assert len(repo.evidence_for(key)) == 2
    assert gate.evaluate(second).decision == "IGNORE"


def test_backfill_rechecks_evidence_if_parent_is_replaced_after_discovery(tmp_path):
    from contextlib import contextmanager

    class Replaced(InMemoryKnowledgeStore):
        @contextmanager
        def row_transaction(self):
            if self.count("memory_items"):
                self.delete_where("memory_evidence", {"memory_id": "mem_x"})
                _seed_memory(self, "different")
            with super().row_transaction():
                yield

    store = Replaced()
    repo = MemoryRepository(store)
    repo.store(_failure("hot", memory_id="mem_x"))
    hot = _write_session(tmp_path, "hot", temp_start=46, temp_end=52)
    assert build_session_envelopes(hot, store)["memories"] == 0


def test_round_from_other_hand_is_not_used_as_same_body_telemetry(tmp_path):
    session = _write_session(tmp_path, "p", temp_start=46, temp_end=52)
    store = InMemoryKnowledgeStore()
    _seed_memory(store, "p")
    path = session / "raw" / "events.jsonl"
    events = list(map(json.loads, path.read_text().splitlines()))
    for ev in events:
        if "round" in ev["payload"]:
            ev["body_id"] = "rh56_left_01"
    path.write_text("".join(json.dumps(ev) + "\n" for ev in events))
    assert not build_session_envelopes(session, store)["ok"]
    assert store.count("memory_applicability") == 0


def test_backfill_and_distill_share_same_manifest_identity(tmp_path):
    import yaml

    from rosclaw.memory.distill import load_session_events

    session = _write_session(tmp_path, "p", temp_start=40, temp_end=42)
    store = InMemoryKnowledgeStore()
    _seed_memory(store, "p")
    path = session / "manifest.yaml"
    path.write_text(yaml.safe_dump({"practice_id": "p", "task": {"task_id": "other"}}))
    with pytest.raises(ValueError, match="task_id"):
        load_session_events(session)
    assert not build_session_envelopes(session, store)["ok"]
    assert not store.count("memory_applicability")
    raw = session / "raw" / "events.jsonl"
    events = list(map(json.loads, raw.read_text().splitlines()))
    events[0].pop("task_id")
    raw.write_text("".join(json.dumps(e) + "\n" for e in events))
    path.write_text(yaml.safe_dump({"practice_id": "p", "task": {"task_id": "rh56_rps"}}))
    assert load_session_events(session)[0].task_id == "rh56_rps"
    assert build_session_envelopes(session, store)["envelopes_created"] == 1


def test_snapshot_replay_preserves_the_first_policy_and_features():
    from rosclaw.memory.regime import RegimeHistoryStore

    store = InMemoryKnowledgeStore()
    store.connect()
    regime = empty_regime(robot_id="rig", body_id="arm", now=123)
    regime.policy_id = "A"
    regime.evidence_refs = ["a"]
    history = RegimeHistoryStore(store)
    history.append_snapshot(regime)
    history.append_snapshot(regime)
    regime.policy_id = "a"
    with pytest.raises(ValueError, match="conflict"):
        history.append_snapshot(regime)
    assert len(history.snapshots()) == 1
    assert history.snapshots()[0]["policy_id"] == "A"
