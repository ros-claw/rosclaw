"""Use genuine sealed recordings to distinguish evidence from mistaken associations."""

from __future__ import annotations

from copy import deepcopy

import pytest

from rosclaw.memory.seekdb_client import InMemoryKnowledgeStore
from rosclaw.practice.distiller import EpisodeFactExtractor
from rosclaw.practice.query import PracticeQuery
from rosclaw.practice.seekdb_ingestor import PracticeFactIngestor, verify_practice_facts
from tests.practice.test_fact_ownership import EPISODE_ID, PID, record

LEFT = "body_rh56_left"
RIGHT = "body_rh56_right"


def both_hands(doc):
    events = doc["events"]
    for ev in events[1:5]:
        ev["body_id"] = RIGHT
        if "body_id" in ev["payload"]:
            ev["payload"]["body_id"] = RIGHT
    left = deepcopy(events[1])
    left["event_id"] = "event_second_hand"
    left["body_id"] = left["payload"]["body_id"] = LEFT
    left["payload"].update(
        frame_id="frame_left", force_net={"thumb": 20.0}, temperature={"thumb": 21.0},
        primary_event="desired_contact",
    )
    events.insert(1, left)


def assert_separate_hands(store, root):
    with PracticeFactIngestor(root, seekdb_client=store) as writer:
        first = writer.ingest_practice(PID)
        assert first.success and not first.replayed
        assert writer.ingest_practice(PID).replayed
    assert verify_practice_facts(store, root, PID)["body_cognition"] == 2
    with PracticeQuery(root, seekdb_client=store) as query:
        assert query.list_episodes(body_id=LEFT)[0]["episode_id"] == EPISODE_ID
        assert not query.list_failures(body_id=LEFT)
        assert query.list_failures(body_id=RIGHT)[0]["failure_type"] == "over_contact"
        response, = query.list_how_interventions()
        assert response["metadata"]["body_id"] == RIGHT
    cognitions = {c["body_id"]: c for c in store.query("body_cognition")}
    for body, force, heat, traits in (
        (LEFT, 20, 21, ["desired_contact_region"]), (RIGHT, 310, 38, ["over_contact_risk"]),
    ):
        data = cognitions[body]["data"]
        assert data["known_traits"] == traits
        assert data["force_model"]["thumb"]["mean"] == force
        assert data["thermal_limits"]["thumb"] == heat
    assert len({c["metadata"]["source_cognition_id"] for c in cognitions.values()}) == 2


def test_independent_bodies_in_one_recording(tmp_path, capsys):
    layout = record(tmp_path, capsys, mutate=both_hands)
    assert_separate_hands(InMemoryKnowledgeStore(), layout.data_root)
    extractor = EpisodeFactExtractor(layout.data_root)
    result = extractor.extract(PID)
    assert len([k for k in result.artifact_refs if k.startswith("body_cognition")]) == 2
    with pytest.raises(ValueError):
        extractor.extract(PID, body_id="unrecorded")


@pytest.mark.parametrize("change", [
    "unknown_failure", "other_body", "other_trace", "unknown_event", "future_citation",
    "repeated_ref", "wrong_origin", "foreign_citation", "mismatched_sensor",
    "duplicate_failure", "duplicate_response", "response_first", "backwards_time",
])
def test_unrelated_recovery_not_distilled_or_committed(tmp_path, capsys, change):
    def change_link(doc):
        rows = doc["events"]
        observation, response = rows[3:5]
        action = response["payload"]
        if change == "unknown_failure":
            action["failure_id"] = "unrelated"
        elif change == "other_body":
            response["body_id"] = RIGHT
        elif change == "other_trace":
            response["trace_id"] = "unrelated"
        elif change == "unknown_event":
            observation["payload"]["evidence_refs"].append("unrelated")
        elif change == "future_citation":
            action["evidence_refs"].append(rows[-1]["event_id"])
        elif change == "repeated_ref":
            action["evidence_refs"] *= 2
        elif change == "wrong_origin":
            action["evidence_refs"] = [rows[0]["event_id"]]
        elif change == "foreign_citation":
            rows[1]["trace_id"] = "second"
        elif change == "mismatched_sensor":
            rows[1]["payload"]["body_id"] = RIGHT
        elif change in {"duplicate_failure", "duplicate_response"}:
            index = 3 if change == "duplicate_failure" else 4
            copy = deepcopy(rows[index])
            copy["event_id"] = "distinct_frame"
            rows.insert(index, copy)
        elif change == "response_first":
            rows[3:5] = (response, observation)
        elif change == "backwards_time":
            for key in ("timestamp_ns", "timestamp_utc"):
                response[key] = rows[0][key]

    layout = record(tmp_path, capsys, mutate=change_link)
    store = InMemoryKnowledgeStore()
    with PracticeFactIngestor(layout.data_root, seekdb_client=store) as writer:
        result = writer.ingest_practice(PID)
        assert not result.committed and not store.count("episodes")
    with pytest.raises(ValueError):
        EpisodeFactExtractor(layout.data_root).extract(PID)


def verify_intervention_windows(store, root):
    """Every wrong reference sorts before the only valid response."""
    response, = store.query("how_interventions")
    failure, = store.query("failures")
    correct = response["id"]
    incident = failure["id"]
    assert incident == response["failure_id"]
    later = {**response, "timestamp": response["timestamp"] + 10}
    corrupt = [
        {"failure_id": "unknown"},
        {"failure_id": incident.upper()},
        {"robot_id": response["robot_id"].upper()},
        {"episode_id": response["episode_id"].upper()},
        {"task_id": response["task_id"].upper()},
        {"task_id": None},
        {"timestamp": failure["timestamp"] - 1},
        {"metadata": []},
        {"metadata": "not-json"},
        # Exceed a full SQL page with a timestamp tie and otherwise exact keys.
        *({"metadata": {**response["metadata"], "tenant_id": f"other-{i}"}} for i in range(39)),
        *({"metadata": {**response["metadata"], key: value}} for key, value in (
            ("tenant_id", "LAB"), ("site_id", "east"), ("project_id", "other"),
            ("body_id", LEFT), ("evidence_domain", "REAL"), ("failure_id", "wrong"),
            ("session_id", "other"), ("episode_id", "other"),
        )),
    ]
    with store.row_transaction():
        for i, change in enumerate(corrupt):
            metadata = change.get("metadata", response["metadata"])
            if isinstance(metadata, dict):
                metadata = {**metadata, "intervention_id": f"invalid-{i}"}
            store.insert("how_interventions", {**later, **change, "metadata": metadata, "id": f"invalid-{i}"})
        # A valid but unrelated result must not use up the requested failure type's slot.
        other = {
            **failure, "id": "dropped", "failure_type": "dropped",
            "metadata": {**failure["metadata"], "failure_id": "dropped"},
        }
        store.insert("failures", other)
        store.insert("how_interventions", {
            **later, "id": "recover", "failure_id": "dropped",
            "metadata": {**response["metadata"], "intervention_id": "recover", "failure_id": "dropped"},
        })
    with PracticeQuery(root, seekdb_client=store) as query:
        assert query.list_how_interventions(limit=0) == []
        assert query.list_how_interventions(failure_type="OVER_CONTACT") == []
        assert query.list_how_interventions(failure_id=incident.upper()) == []
        assert query.list_how_interventions(outcome="RESOLVED") == []
        assert query.explain_failure(incident.upper()) is None
        assert not query.explain_episode(EPISODE_ID.upper())["failures"]
        assert not query.list_failures(failure_type="OVER_CONTACT")
        assert [r["id"] for r in query.list_how_interventions(failure_type="over_contact", limit=1)] == [correct]
        assert [r["id"] for r in query.list_how_interventions(failure_id=incident)] == [correct]
        assert [r["id"] for r in query.explain_failure(incident)["interventions"]] == [correct]
        assert [r["id"] for r in query.explain_episode(EPISODE_ID)["how_interventions"]] == ["recover", correct]
        store.update("episodes", EPISODE_ID, {"task_id": "new_task"})
        assert not query.list_how_interventions()
        assert not query.explain_episode(EPISODE_ID)["how_interventions"]


def test_oversubscribed_intervention_window(tmp_path, capsys):
    layout = record(tmp_path, capsys, mutate=both_hands)
    store = InMemoryKnowledgeStore()
    assert_separate_hands(store, layout.data_root)
    verify_intervention_windows(store, layout.data_root)


@pytest.mark.parametrize("bad_sensor", [False, True])
def test_advice_resolves_only_a_fully_supported_body(tmp_path, capsys, bad_sensor):
    import asyncio

    from rosclaw.how.engine import HeuristicEngine

    def example(doc):
        if bad_sensor:
            doc["events"][1]["trace_id"] = "another"
        else:
            both_hands(doc)

    layout = record(tmp_path, capsys, mutate=example)
    engine = HeuristicEngine(seekdb_client=InMemoryKnowledgeStore())

    def advice(body):
        return asyncio.run(engine.advise(body, "over_contact", EPISODE_ID, str(layout.data_root)))

    assert advice(LEFT)["intervention"]["source"] != "practice_how_intervention"
    if not bad_sensor:
        right = advice(RIGHT)
        assert right["intervention"]["rule_id"] == "how_rh56_001"
        assert right["intervention"]["execution_authority"] is False
        assert right["evidence"]["event_count"] == 4
        assert advice("missing")["evidence"]["event_count"] == 0
