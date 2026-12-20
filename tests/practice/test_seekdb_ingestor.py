"""Tests for SeekDBIngestor."""

from __future__ import annotations

import tempfile
from typing import Any

from rosclaw.memory.seekdb_client import InMemoryKnowledgeStore
from rosclaw.practice.config import PracticeConfig, SourceConfig
from rosclaw.practice.coordinator import PracticeCoordinator
from rosclaw.practice.recorder import PracticeRecorder
from rosclaw.practice.schemas import (
    CandidatePolicyPayload,
    FailureEventPayload,
    HowInterventionPayload,
    PhysicalFeedbackPayload,
    PracticeEventEnvelope,
    PromotionResultPayload,
    Sim2RealDeltaPayload,
)
from rosclaw.practice.seekdb_ingestor import SeekDBIngestor
from rosclaw.runtime.bus import RuntimeBus


def _run_session_with_events(tmp: str, events: list[dict[str, Any]]) -> str:
    bus = RuntimeBus()
    recorder = PracticeRecorder(bus, data_root=tmp, publish_to_event_bus=False)
    recorder.initialize()
    recorder.start()
    cfg = PracticeConfig(
        robot_id="test_bot",
        task_name="ok_contact",
        data_root=tmp,
        sources=SourceConfig(agent=True, runtime=True),
        mock=True,
        publish_to_event_bus=False,
    )
    coord = PracticeCoordinator(cfg, runtime_bus=bus, recorder=recorder)
    coord.initialize()
    coord.start()

    for ev in events:
        coord.emit_event(PracticeEventEnvelope(**ev))

    coord.stop()
    recorder.stop()
    return coord.summary.practice_id


def test_ingest_practice_writes_episode_and_failures():
    with tempfile.TemporaryDirectory() as tmp:
        events = [
            PracticeEventEnvelope(
                practice_id="prac_1",
                robot_id="test_bot",
                source="runtime",
                event_type="failure_event",
                payload=FailureEventPayload(
                    failure_id="fail_1",
                    failure_type="over_contact",
                    severity="high",
                    source="sandbox",
                    description="too much force",
                ).model_dump(),
            ).model_dump(mode="json"),
            PracticeEventEnvelope(
                practice_id="prac_1",
                robot_id="test_bot",
                source="runtime",
                event_type="how_intervention_event",
                payload=HowInterventionPayload(
                    intervention_id="how_1",
                    failure_id="fail_1",
                    description="back off",
                    action_taken={"delta": -10.0},
                    outcome="resolved",
                ).model_dump(),
            ).model_dump(mode="json"),
        ]
        practice_id = _run_session_with_events(tmp, events)

        client = InMemoryKnowledgeStore()
        ingestor = SeekDBIngestor(tmp, seekdb_client=client)
        report = ingestor.ingest_practice(practice_id)
        ingestor.close()

        assert report.success
        assert report.table_counts.get("episodes") == 1
        assert report.table_counts.get("failures") == 1
        assert report.table_counts.get("how_interventions") == 1

        failures = client.query("failures", filters={"failure_type": "over_contact"})
        assert len(failures) == 1
        assert failures[0]["root_cause"] == "too much force"

        how = client.query("how_interventions", filters={"outcome": "resolved"})
        assert len(how) == 1
        assert how[0]["failure_id"] == "fail_1"


def test_ingest_practice_is_idempotent():
    with tempfile.TemporaryDirectory() as tmp:
        events = [
            PracticeEventEnvelope(
                practice_id="prac_1",
                robot_id="test_bot",
                source="runtime",
                event_type="failure_event",
                payload=FailureEventPayload(
                    failure_id="fail_1",
                    failure_type="over_contact",
                    severity="high",
                    source="sandbox",
                    description="too much force",
                ).model_dump(),
            ).model_dump(mode="json"),
            PracticeEventEnvelope(
                practice_id="prac_1",
                robot_id="test_bot",
                body_id="body_rh56_left",
                source="runtime",
                event_type="physical_feedback_event",
                payload=PhysicalFeedbackPayload(
                    frame_id="f1",
                    body_id="body_rh56_left",
                    timestamp=1.0,
                    force_net={"thumb": 100.0},
                    primary_event="desired_contact",
                ).model_dump(),
            ).model_dump(mode="json"),
        ]
        practice_id = _run_session_with_events(tmp, events)

        client = InMemoryKnowledgeStore()
        ingestor = SeekDBIngestor(tmp, seekdb_client=client)
        report1 = ingestor.ingest_practice(practice_id)
        report2 = ingestor.ingest_practice(practice_id)
        ingestor.close()

        assert report1.table_counts["failures"] == report2.table_counts["failures"]
        assert client.count("failures") == 1
        assert client.count("body_cognition") == 1


def test_ingest_body_cognition_and_sim2real_deltas():
    with tempfile.TemporaryDirectory() as tmp:
        events = [
            PracticeEventEnvelope(
                practice_id="prac_1",
                robot_id="test_bot",
                body_id="body_rh56_left",
                source="runtime",
                event_type="physical_feedback_event",
                payload=PhysicalFeedbackPayload(
                    frame_id="f1",
                    body_id="body_rh56_left",
                    timestamp=1.0,
                    force_net={"thumb": 100.0, "index": 120.0},
                    primary_event="desired_contact",
                ).model_dump(),
            ).model_dump(mode="json"),
            PracticeEventEnvelope(
                practice_id="prac_1",
                robot_id="test_bot",
                body_id="body_rh56_left",
                source="runtime",
                event_type="sim2real_delta_event",
                payload=Sim2RealDeltaPayload(
                    delta_id="delta_1",
                    body_id="body_rh56_left",
                    dofs=["thumb"],
                    sim_value={"thumb": 650.0},
                    real_value={"thumb": 992.0},
                    delta={"thumb": 342.0},
                    unit="force_net",
                ).model_dump(),
            ).model_dump(mode="json"),
        ]
        practice_id = _run_session_with_events(tmp, events)

        client = InMemoryKnowledgeStore()
        ingestor = SeekDBIngestor(tmp, seekdb_client=client)
        report = ingestor.ingest_practice(practice_id)
        ingestor.close()

        assert report.table_counts.get("body_cognition") == 1
        assert report.table_counts.get("sim2real_deltas") == 1

        cog = client.query("body_cognition", filters={"body_id": "body_rh56_left"})
        assert len(cog) == 1
        assert "desired_contact_region" in cog[0]["data"]["known_traits"]

        deltas = client.query("sim2real_deltas", filters={"body_id": "body_rh56_left"})
        assert len(deltas) == 1
        assert deltas[0]["delta"]["thumb"] == 342.0


def test_ingest_candidates_and_promotions():
    with tempfile.TemporaryDirectory() as tmp:
        events = [
            PracticeEventEnvelope(
                practice_id="prac_1",
                robot_id="test_bot",
                source="runtime",
                event_type="candidate_policy_event",
                payload=CandidatePolicyPayload(
                    candidate_id="cand_1",
                    policy_id="pol_1",
                    skill_id="skill_ok_contact",
                    policy_type="ok_pose",
                    policy_params={"thumb": 100.0, "index": 120.0},
                    metrics={"contact_rate": 0.9},
                ).model_dump(),
            ).model_dump(mode="json"),
            PracticeEventEnvelope(
                practice_id="prac_1",
                robot_id="test_bot",
                source="runtime",
                event_type="promotion_result_event",
                payload=PromotionResultPayload(
                    promotion_id="promo_1",
                    candidate_id="cand_1",
                    policy_id="pol_1",
                    passed=True,
                    gate_name="ok_promotion_gate",
                    metrics={"thumb_mean": 100.0},
                ).model_dump(),
            ).model_dump(mode="json"),
        ]
        practice_id = _run_session_with_events(tmp, events)

        client = InMemoryKnowledgeStore()
        ingestor = SeekDBIngestor(tmp, seekdb_client=client)
        report = ingestor.ingest_practice(practice_id)
        ingestor.close()

        assert report.table_counts.get("skill_candidates") == 1
        assert report.table_counts.get("promotion_results") == 1

        candidates = client.query("skill_candidates", filters={"id": "cand_1"})
        assert len(candidates) == 1
        assert candidates[0]["status"] == "promoted"

        promotions = client.query("promotion_results", filters={"id": "promo_1"})
        assert len(promotions) == 1
        assert promotions[0]["passed"] == 1


def test_ingest_practice_missing_raises():
    with tempfile.TemporaryDirectory() as tmp:
        ingestor = SeekDBIngestor(tmp, seekdb_client=InMemoryKnowledgeStore())
        try:
            ingestor.ingest_practice("does_not_exist")
            raise AssertionError("expected ValueError")
        except ValueError as e:
            assert "not found" in str(e)
        finally:
            ingestor.close()


def _failure(failure_id=None):
    return PracticeEventEnvelope(
        practice_id="prac_1",
        robot_id="test_bot",
        source="runtime",
        event_type="failure_event",
        payload={
            "failure_id": failure_id,
            "failure_type": "timeout",
            "timestamp": "2026-01-01T08:00:00+08:00",
        },
    ).model_dump(mode="json")


def test_fact_bundle_rolls_back_before_checkpoint_and_replays(tmp_path, monkeypatch):
    from rosclaw.practice.storage.layout import PracticeLayout

    pid = _run_session_with_events(str(tmp_path), [_failure(), _failure()])
    layout = PracticeLayout(tmp_path)
    db = InMemoryKnowledgeStore()
    with SeekDBIngestor(tmp_path, seekdb_client=db) as ing:
        original = db.insert

        def fail(table, record):
            if table == "body_cognition":
                raise OSError("private driver detail")
            return original(table, record)

        with monkeypatch.context() as patch:
            patch.setattr(db, "insert", fail)
            result = ing.ingest_practice(pid)
        assert not result.success and not result.table_counts
        assert "private driver detail" not in str(result.errors)
        assert not db.query("episodes") and not db.query("failures")
        checkpoint = layout.recorded_practice(pid)
        assert checkpoint["reconcile_required"] and not checkpoint["fact_ingested"]
        assert not checkpoint["seekdb_committed"]
        first = ing.ingest_practice(pid)
        assert first.success and first.committed and not first.replayed
        failures = db.query("failures")
        assert len(failures) == 2 and failures[0]["timestamp"] == 1767225600
        before = db.query("body_cognition")
        again = ing.ingest_practice(pid)
        assert again.success and again.replayed and again.table_counts == first.table_counts
        assert failures == db.query("failures") and before == db.query("body_cognition")
        assert layout.recorded_practice(pid)["fact_ingested"] == 1


def test_conflicting_recording_cannot_overwrite_facts(tmp_path):
    from pathlib import Path

    from rosclaw.practice.storage.layout import PracticeLayout

    pid = _run_session_with_events(str(tmp_path), [_failure("shared")])
    other = _run_session_with_events(str(tmp_path), [_failure("shared")])
    db = InMemoryKnowledgeStore()
    with SeekDBIngestor(tmp_path, seekdb_client=db) as ing:
        assert ing.ingest_practice(pid).success
        original = db.query("failures")
        assert not ing.ingest_practice(other).success
        path = Path(PracticeLayout(tmp_path).recorded_practice(pid)["events_jsonl_path"])
        path.write_text(path.read_text().replace("timeout", "different"))
        assert not ing.ingest_practice(pid).success
        assert len(db.query("episodes")) == 1 and db.query("failures") == original


def test_invalid_json_defers_memory_until_recording_repaired(tmp_path):
    from pathlib import Path

    from rosclaw.practice.storage.layout import PracticeLayout
    from rosclaw.storage.reconciler import DataReconciler

    pid = _run_session_with_events(str(tmp_path), [_failure()])
    path = Path(PracticeLayout(tmp_path).recorded_practice(pid)["events_jsonl_path"])
    with path.open("a") as out:
        out.write("{truncated")
    db = InMemoryKnowledgeStore()
    db.connect()
    reconciler = DataReconciler(structured_store=db, data_root=tmp_path)
    result = reconciler.reconcile_practice(pid)
    assert not result["steps"]["fact_ingest"]["success"]
    assert result["steps"]["memory_distill"] == "deferred_fact_ingest"
    assert not db.query("episodes")
    assert [row["practice_id"] for row in reconciler.pending_practices()] == [pid]


def test_lost_checkpoint_replays_committed_facts(tmp_path, monkeypatch):
    from rosclaw.practice.storage.layout import PracticeLayout

    pid = _run_session_with_events(str(tmp_path), [_failure("lost-ack")])
    db = InMemoryKnowledgeStore()
    layout = PracticeLayout(tmp_path)
    with SeekDBIngestor(tmp_path, seekdb_client=db) as ing:
        with monkeypatch.context() as patch:
            patch.setattr(
                "rosclaw.practice.seekdb_ingestor.update_reconcile_fields", lambda *_: False
            )
            report = ing.ingest_practice(pid)
        assert not report.success and report.committed and not report.replayed
        assert not layout.recorded_practice(pid)["fact_ingested"]
        retry = ing.ingest_practice(pid)
        assert retry.success and retry.committed and retry.replayed
        assert db.count("failures") == 1 and layout.recorded_practice(pid)["fact_ingested"]


def test_clean_line_truncation_and_wrong_robot_do_not_commit(tmp_path):
    from pathlib import Path

    from rosclaw.practice.storage.layout import PracticeLayout

    pid = _run_session_with_events(str(tmp_path), [_failure("original")])
    path = Path(PracticeLayout(tmp_path).recorded_practice(pid)["events_jsonl_path"])
    raw = path.read_text()
    with SeekDBIngestor(tmp_path, seekdb_client=InMemoryKnowledgeStore()) as ing:
        assert not ing.ingest_practice(pid, robot_id="different").success
        path.write_text(raw.replace("test_bot", "different"))
        assert not ing.ingest_practice(pid).success
        path.write_text("".join(raw.splitlines(keepends=True)[:-1]))
        assert not ing.ingest_practice(pid).success
        path.write_text(raw)
        assert ing.ingest_practice(pid).success


def test_commit_ack_loss_is_unknown_until_same_recording_reconciles(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from rosclaw.practice.storage.layout import PracticeLayout

    pid = _run_session_with_events(str(tmp_path), [_failure("commit-ack")])
    store = InMemoryKnowledgeStore()
    transaction = store.row_transaction

    @contextmanager
    def drop_ack():
        with transaction():
            yield
        raise ConnectionError("private server response")

    with SeekDBIngestor(tmp_path, seekdb_client=store) as ingestor:
        with monkeypatch.context() as patch:
            patch.setattr(store, "row_transaction", drop_ack)
            failed = ingestor.ingest_practice(pid)
        assert not failed.success and failed.committed is None
        assert failed.errors == ["ConnectionError"]
        layout = PracticeLayout(tmp_path)
        checkpoint = layout.recorded_practice(pid)
        assert checkpoint["reconcile_required"] and not checkpoint["fact_ingested"]
        before = store.query("episodes")
        assert len(before) == 1
        result = ingestor.ingest_practice(pid)
        assert result.success and result.replayed and result.committed
        assert store.query("episodes") == before
        assert layout.recorded_practice(pid)["fact_ingested"]
