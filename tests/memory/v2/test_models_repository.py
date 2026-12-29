"""Tests for Memory 2.0 models, repository, and migration (PR-MEM-1)."""

from __future__ import annotations

import time

import pytest

from rosclaw.memory.models import (
    SCHEMA_VERSION,
    MemoryEvidence,
    MemoryItem,
    MemoryStatus,
    MemoryType,
)
from rosclaw.memory.repository import MemoryRepository
from rosclaw.memory.seekdb_client import InMemoryKnowledgeStore


@pytest.fixture
def repo() -> MemoryRepository:
    client = InMemoryKnowledgeStore()
    client.connect()
    return MemoryRepository(client)


def _item(memory_type: str, **overrides) -> MemoryItem:
    base = {
        "robot_id": "rh56_rps_robot",
        "title": f"{memory_type} title",
        "document": f"{memory_type} document with evidence.",
        "evidence_refs": ["evt_001"],
    }
    base.update(overrides)
    return MemoryItem(memory_type=memory_type, **base)


def test_all_ten_memory_types_roundtrip(repo: MemoryRepository) -> None:
    """§5.9: every memory type has schema support and stores correctly."""
    for memory_type in MemoryType:
        item = _item(memory_type.value)
        memory_id = repo.store(item)
        loaded = repo.get(memory_id)
        assert loaded is not None
        assert loaded.memory_type == memory_type.value
        assert loaded.schema_version == SCHEMA_VERSION
        assert loaded.content_hash


def test_memory_is_traceable_to_evidence(repo: MemoryRepository) -> None:
    item = _item(
        "failure", evidence_refs=["evt_a", "evt_b"], artifact_refs=["artifact://mcap/x.mcap"]
    )
    memory_id = repo.store(item)
    trace = repo.trace(memory_id)
    assert trace["found"] and trace["traceable"]
    assert trace["evidence_count"] == 3  # 2 events + 1 mcap artifact
    source_ids = {ev["source_event_id"] for ev in trace["evidence"] if ev["source_event_id"]}
    assert source_ids == {"evt_a", "evt_b"}


def test_active_memory_without_evidence_is_rejected(repo: MemoryRepository) -> None:
    with pytest.raises(ValueError, match="has no evidence"):
        repo.store(_item("semantic", evidence_refs=[], artifact_refs=[]))
    assert repo.count() == 0


def test_store_is_idempotent_on_content_hash(repo: MemoryRepository) -> None:
    first = repo.store(_item("episodic"))
    second = repo.store(_item("episodic"))  # same content → same hash
    assert first == second
    assert repo.count({"robot_id": "rh56_rps_robot"}) == 1


def test_merge_appends_evidence_without_rewriting(repo: MemoryRepository) -> None:
    target = _item("skill", title="scissors success", evidence_refs=["evt_1"])
    target_id = repo.store(target)
    incoming = _item("skill", title="scissors success v2", evidence_refs=["evt_2"])
    assert repo.merge_into(target_id, incoming)
    merged = repo.get(target_id)
    assert merged is not None
    assert set(merged.evidence_refs) == {"evt_1", "evt_2"}
    assert merged.title == "scissors success"  # curated record preserved
    evidence = repo.evidence_for(target_id)
    assert len(evidence) == 2


def test_supersede_marks_old_and_stores_new(repo: MemoryRepository) -> None:
    old_id = repo.store(_item("body", title="thermal v1"))
    new_item = _item("body", title="thermal v2")
    new_id = repo.supersede(old_id, new_item)
    assert repo.get(old_id).status == MemoryStatus.SUPERSEDED.value  # type: ignore[union-attr]
    assert repo.get(new_id) is not None
    assert repo.get(new_id).metadata.get("supersedes") == old_id  # type: ignore[union-attr]


def test_supersede_carries_evidence_forward(repo: MemoryRepository) -> None:
    """The active record must hold the union of all evidence ever seen;
    otherwise redistilling an older session looks like 'new' evidence."""
    old_id = repo.store(_item("failure", title="left_rock failed", evidence_refs=["evt_old"]))
    new_item = _item("failure", title="left_rock failed again", evidence_refs=["evt_new"])
    new_id = repo.supersede(old_id, new_item)
    active = repo.get(new_id)
    assert active is not None
    assert set(active.evidence_refs) == {"evt_old", "evt_new"}


def test_pin_survives(repo: MemoryRepository) -> None:
    memory_id = repo.store(_item("body"))
    assert repo.pin(memory_id)
    assert repo.get(memory_id).pinned  # type: ignore[union-attr]


def test_evidence_model_roundtrip() -> None:
    ev = MemoryEvidence(
        memory_id="mem_1",
        evidence_type="telemetry_window",
        source_event_id="evt_9",
        sha256="abc",
    )
    restored = MemoryEvidence.from_record(ev.to_record())
    assert restored.memory_id == "mem_1"
    assert restored.evidence_type == "telemetry_window"
    assert restored.sha256 == "abc"


def test_numeric_zero_values_survive_roundtrip() -> None:
    item = _item(
        "episodic",
        confidence=0.0,
        importance=0.0,
        novelty=0.0,
        quality_score=0.0,
        event_time=0.0,
        created_at=0.0,
        updated_at=0.0,
    )
    restored = MemoryItem.from_record(item.to_record())
    assert restored.confidence == 0.0
    assert restored.importance == 0.0
    assert restored.novelty == 0.0
    assert restored.quality_score == 0.0
    assert restored.event_time == 0.0
    assert restored.created_at == 0.0
    assert restored.updated_at == 0.0

    evidence = MemoryEvidence(
        memory_id=item.memory_id,
        evidence_type="practice_event",
        confidence=0.0,
        created_at=0.0,
    )
    evidence_restored = MemoryEvidence.from_record(evidence.to_record())
    assert evidence_restored.confidence == 0.0
    assert evidence_restored.created_at == 0.0


def test_content_dedup_is_tenant_scoped(repo: MemoryRepository) -> None:
    alpha = _item("episodic", tenant_id="alpha")
    beta = _item("episodic", tenant_id="beta")
    assert alpha.content_hash != beta.content_hash
    alpha_id = repo.store(alpha)
    beta_id = repo.store(beta)
    assert alpha_id != beta_id
    assert repo.count() == 2


def test_store_deduplicates_pre_tenant_hash_within_scope(repo: MemoryRepository) -> None:
    old = _item("episodic", tenant_id="alpha")
    old.content_hash = old.compute_legacy_content_hash()
    repo._client.insert("memory_items", old.to_record())

    duplicate = _item("episodic", tenant_id="alpha")
    assert repo.store(duplicate) == old.memory_id

    other_tenant = _item("episodic", tenant_id="beta")
    assert repo.store(other_tenant) != old.memory_id


def test_migrate_experience_graph_idempotent(repo: MemoryRepository) -> None:
    client = repo._client
    for i in range(5):
        client.insert(
            "experience_graph",
            {
                "id": f"exp_{i}",
                "event_type": "skill.invoke",
                "robot_id": "rh56_rps_robot",
                "timestamp": time.time() - i,
                "instruction": f"do thing {i % 2}",  # duplicate content on purpose
                "outcome": "failure" if i == 0 else "success",
            },
        )
    stats1 = repo.migrate_experience_graph()
    assert stats1["scanned"] == 5
    assert stats1["migrated"] + stats1["deduplicated"] == 5
    stats2 = repo.migrate_experience_graph()
    assert stats2["migrated"] == 0  # rerun is a pure no-op
    failures = repo.query({"memory_type": "failure"})
    assert len(failures) == 1
    assert failures[0].evidence_refs == ["exp_0"]


def test_retry_does_not_multiply_evidence(repo):
    item = _item("skill", artifact_refs=["a.mcap"])
    repo.store(item)
    repo.store(item)
    for _ in range(2):
        assert repo.merge_into(item.memory_id, _item("skill", evidence_refs=["extra"]))
    assert len(repo.evidence_for(item.memory_id)) == 3


@pytest.mark.parametrize("field", ["body_id", "robot_id", "tenant_id", "project_id", "site_id"])
def test_memory_writes_cannot_cross_scope(repo, field):
    old = _item("body", body_id="left")
    repo.store(old)
    other = _item("body", **{**{"body_id": "left"}, field: "other"})
    with pytest.raises(ValueError, match="scope"):
        repo.merge_into(old.memory_id, other)
    with pytest.raises(ValueError, match="scope"):
        repo.supersede(old.memory_id, other)
    other.memory_id = old.memory_id
    with pytest.raises(ValueError, match="scope"):
        repo.store(other)
    assert repo.get(old.memory_id).status == MemoryStatus.ACTIVE.value


def test_evidence_id_cannot_be_reassigned_and_old_row_survives(repo):
    first = _item("failure")
    evidence = MemoryEvidence(first.memory_id, "human_feedback", source_event_id="evt_1")
    repo.store(first, [evidence])
    other = _item("failure", robot_id="another")
    with pytest.raises(ValueError, match="evidence identity conflict"):
        repo.store(other, [evidence])
    assert repo.get(other.memory_id) is None
    assert repo.trace(first.memory_id)["evidence_count"] == 1
    assert repo.evidence_for(first.memory_id)[0].evidence_id == evidence.evidence_id


def test_forget_cleans_all_dependencies_and_preserves_unrelated_memory(repo):
    key = repo.store(_item("failure"))
    other = repo.store(_item("episodic"))
    for n in range(1001):
        repo._client.insert("memory_evidence", {"id": str(n), "memory_id": key})
    repo._client.insert("memory_applicability", {"id": "a", "memory_id": key})
    assert repo.forget(key) == (True, False)
    assert repo.get(key) is None
    assert repo._client.count("memory_evidence", {"memory_id": key}) == 0
    assert repo._client.count("memory_applicability") == 0
    assert repo.trace(other)["traceable"]


def test_forget_reports_index_failure_after_committed_delete(repo):
    from unittest.mock import Mock

    key = repo.store(_item("failure"))
    repo._projection = Mock()
    repo._projection.project_delete.side_effect = RuntimeError("engine offline")
    assert repo.forget(key) == (True, False)
    assert repo.get(key) is None
    assert not repo.evidence_for(key)


def test_verify_counts_evidence_rows_not_embedded_references(repo):
    for i in range(10025):
        repo._client.insert("memory_items", {
            "id": f"m{i:05}", "status": "active", "evidence_refs": ["claim"],
        })
        if i < 10000:
            repo._client.insert("memory_evidence", {"id": str(i), "memory_id": f"m{i:05}"})
    repo._client.insert("memory_evidence", {"id": "more", "memory_id": "m00000"})
    repo._client.insert("memory_items", {"id": "inactive", "status": "expired"})
    assert repo.verify_evidence() == {
        "checked": 10025, "untraceable": 25, "passed": False,
        "untraceable_ids": [f"m{i}" for i in range(10000, 10020)],
    }


def test_repeated_experience_migration_repairs_missing_history_once(repo, monkeypatch):
    client = repo._client
    row = {"robot_id": "fixture", "instruction": "observe", "timestamp": 0, "event_type": "scan"}
    client.insert("experience_graph", dict(row, id="first"))
    assert repo.migrate_experience_graph()["migrated"] == 1
    original = repo.query()[0]
    for i in range(1000):
        client.insert("experience_graph", dict(row, id=f"repeat-{i}", timestamp=i + 1))
    expected = {"first"} | {f"repeat-{i}" for i in range(1000)}

    def fail_evidence(*args):
        raise RuntimeError("interrupted evidence write")

    with monkeypatch.context() as patch:
        patch.setattr(repo, "_write_evidence", fail_evidence)
        assert repo.migrate_experience_graph()["skipped"] > 0
        assert repo.query()[0].evidence_refs == ["first"]

    result = repo.migrate_experience_graph()
    assert result["deduplicated"] == 1001 and result["skipped"] == 0
    (restored,) = repo.query()
    assert restored.memory_id == original.memory_id
    assert restored.event_time == 0
    assert set(restored.evidence_refs) == expected
    trace = repo.trace(restored.memory_id)
    assert trace["evidence_count"] == len(expected)
    assert {e["source_event_id"] for e in trace["evidence"]} == expected
    assert repo.migrate_experience_graph() == result
    assert repo.trace(restored.memory_id) == trace


def test_migration_cannot_append_to_recorded_episode(repo):
    item = _item(
        "episodic",
        title="scan",
        document="scan",
        tags=["migrated", "experience_graph"],
        metadata={"legacy_id": "first", "recording_sha256": "abc"},
    )
    repo.store(item)
    repo._client.insert(
        "experience_graph",
        {"id": "old", "robot_id": item.robot_id, "instruction": "scan", "timestamp": 1},
    )
    before = repo.trace(item.memory_id)
    assert repo.migrate_experience_graph()["skipped"] == 1
    assert repo.trace(item.memory_id) == before


def test_mixed_history_filters_exact_sources_before_choosing_metadata(repo):
    store = repo._client
    row = {"robot_id": "r1", "instruction": "scan", "timestamp": 1, "event_type": "retired"}
    store.insert("experience_graph", dict(row, id="prior"))
    assert repo.migrate_experience_graph()["migrated"] == 1
    [original] = repo.query()
    assert repo.forget(original.memory_id) == (True, False)
    store.insert("experience_graph", dict(row, id="PRIOR", timestamp=2, event_type="new"))
    assert [r["id"] for r in store.unlinked_experiences("r1", None, 1)] == ["PRIOR"]
    assert repo.migrate_experience_graph()["suppressed"] == 1
    [current] = repo.query()
    assert current.memory_id != original.memory_id
    assert repo.forget(original.memory_id) == (False, False)
    assert current.evidence_refs == ["PRIOR"]
    assert current.metadata == {"event_type": "new", "legacy_id": "PRIOR"}
    assert current.event_time == 2
    assert not store.unlinked_experiences("r1", None, 1)
    source = InMemoryKnowledgeStore()
    source.connect()
    source.insert("experience_graph", dict(row, robot_id="R1", id="prior"))
    assert repo.migrate_experience_graph(source=source)["migrated"] == 1
    assert repo.query({"robot_id": "R1"})[0].evidence_refs == ["prior"]


def test_migration_cannot_reactivate_retired_content_with_another_source(repo):
    row = {"robot_id": "r", "instruction": "scan", "timestamp": 1}
    repo._client.insert("experience_graph", dict(row, id="first"))
    assert repo.migrate_experience_graph()["migrated"] == 1
    [old] = repo.query()
    assert repo.mark_status(old.memory_id, "superseded")
    other = InMemoryKnowledgeStore()
    other.connect()
    other.insert("experience_graph", dict(row, id="next"))
    other.insert("experience_graph", dict(row, id="another", outcome="partial"))
    assert repo.migrate_experience_graph(source=other)["skipped"] == 2
    assert not repo.query()


@pytest.mark.parametrize("field", [
    "task_id", "skill_id", "policy_id", "outcome", "gesture_name", "joint_name", "failure_type",
])
def test_equal_text_cannot_join_distinct_operating_contexts(repo, field):
    from rosclaw.memory.consolidate import MemoryConsolidator
    from rosclaw.memory.gate import MemoryWriteGate

    gate = MemoryWriteGate(repo)
    left = _item("failure", **{field: "A"})
    right = _item("failure", **{field: "B"}, evidence_refs=["evt_002"])
    repo.store(left)
    assert gate.evaluate(right).decision == "STORE"
    assert repo.store(right) == right.memory_id
    assert repo.find_duplicate(right).memory_id == right.memory_id
    assert gate.evaluate(_item("failure", **{field: "B"}, evidence_refs=["evt_002"])).decision == "IGNORE"
    assert gate.evaluate(_item("failure", **{field: "C"}, document="other")).decision == "STORE"
    with pytest.raises(ValueError, match="scope"):
        repo.merge_into(left.memory_id, right)
    with pytest.raises(ValueError, match="scope"):
        repo.update_fields(left.memory_id, {field: "B"})
    with pytest.raises(ValueError, match="scope"):
        repo.supersede(left.memory_id, right)
    assert MemoryConsolidator(repo).consolidate().superseded == 0
    assert repo.get(left.memory_id).evidence_refs == ["evt_001"]
    assert repo.get(right.memory_id).evidence_refs == ["evt_002"]


def test_migration_separates_success_and_partial_outcomes_with_matching_text(repo):
    for key in ("success", "partial"):
        repo._client.insert("experience_graph", {
            "id": key, "outcome": key, "robot_id": "r", "instruction": "check", "timestamp": 1,
        })
    result = repo.migrate_experience_graph()
    assert result["migrated"] == 2 and not result["skipped"]
    assert repo.migrate_experience_graph()["deduplicated"] == 2
    assert {i.outcome: i.evidence_refs for i in repo.query()} == {
        "success": ["success"], "partial": ["partial"],
    }


def test_migration_keeps_unknown_legacy_sort_key_separate_from_epoch_zero():
    from rosclaw.memory.retrieval import MemoryQuery
    from rosclaw.memory.seekdb_client import InMemoryStructuredStore

    store = InMemoryStructuredStore()
    store.connect()
    for key, observed in [("no-clock", False), ("zero", True)]:
        store.insert("experience_graph", {
            "id": key, "robot_id": "r", "timestamp": 0, "instruction": key,
            "event_type": "practice_episode", "metadata": {"event_time_observed": observed},
        })
    repo = MemoryRepository(store)
    assert repo.migrate_experience_graph()["migrated"] == 2
    assert [i.title for i in repo.candidates(MemoryQuery(time_range=(0, 0)))] == ["zero"]
