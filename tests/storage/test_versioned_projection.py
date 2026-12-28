"""Incremental ACTIVE projection + rollback catch-up tests (PR-MEM-5, v4 §13)."""

from __future__ import annotations

import time
from unittest.mock import patch

import pytest

from rosclaw.memory.models import MemoryItem
from rosclaw.memory.repository import MemoryRepository
from rosclaw.memory.runtime_retrieval import EmbeddingProviderResolver
from rosclaw.storage.outbox import OutboxStore, OutboxWorker
from rosclaw.storage.versioned_collections import VersionedCollectionManager
from rosclaw.storage.versioned_projection import (
    ACTIVE_PROJECTION_TARGET,
    ActiveProjection,
    ActiveProjectionCommitter,
    catch_up_collection,
    read_watermark,
)
from tests.embedding.test_embedding_providers import FAKE_PROFILE, FakeProvider

pyseekdb = pytest.importorskip("pyseekdb", reason="native SeekDB engine not installed")


def _resolver(provider: FakeProvider | None = None) -> EmbeddingProviderResolver:
    return EmbeddingProviderResolver(
        provider_factory=lambda profile_id, **kwargs: provider or FakeProvider(FAKE_PROFILE),
        profiles={FAKE_PROFILE.profile_id: FAKE_PROFILE},
    )


def _record(memory_id: str, title: str) -> dict:
    return {
        "id": memory_id,
        "memory_type": "failure",
        "robot_id": "r1",
        "body_id": "rh56_left_01",
        "joint_name": "middle",
        "failure_type": "joint_not_reached",
        "title": title,
        "document": f"{title} — document",
        "status": "active",
        "outcome": "failure",
        "event_time": time.time(),
        "updated_at": time.time(),
        "evidence_refs": ["evt_1"],
    }


def _item(memory_id: str, title: str) -> MemoryItem:
    return MemoryItem(
        memory_id=memory_id,
        memory_type="failure",
        robot_id="r1",
        body_id="rh56_left_01",
        joint_name="middle",
        failure_type="joint_not_reached",
        title=title,
        document=f"{title} — document",
        outcome="failure",
        evidence_refs=["evt_1"],
    )


@pytest.fixture()
def store(shared_embedded_seekdb_target):
    from rosclaw.storage.seekdb_native import SeekDBEmbeddedStore

    client = SeekDBEmbeddedStore(shared_embedded_seekdb_target["path"])
    client.connect()
    try:
        for table in ("memory_items", "projection_registry"):
            client.delete_where(table, {})
        yield client
    finally:
        for table in ("memory_items", "projection_registry"):
            client.delete_where(table, {})
        for name in client.list_collections():
            if name.startswith("memory_items__"):
                client._client.delete_collection(name)
        client.disconnect()


def _build_and_activate(store, records, logical="memory_items") -> str:
    # Seed the source of truth first: catch-up semantics only make sense
    # when the ACTIVE collection and memory_items start from the same set.
    for record in records:
        store.insert("memory_items", record)
    mgr = VersionedCollectionManager(store, FakeProvider(FAKE_PROFILE))
    mgr.build(logical, records, analyzer="ik")
    return str(mgr.activate(logical, analyzer="ik")["physical_collection"])


def test_active_projection_incremental_sync(store) -> None:
    """v4 §3.8: new memories, supersedes, and deletes all sync to ACTIVE."""
    physical = _build_and_activate(store, [_record("mem_a", "alpha failure")])
    repo = MemoryRepository(store, projection=ActiveProjection(store, _resolver()))

    # New memory → projected into ACTIVE.
    repo.store(_item("mem_b", "bravo failure"))
    assert store.count(physical) == 2

    # Supersede: old leaves ACTIVE, replacement enters (net count unchanged).
    repo.supersede("mem_b", _item("mem_b2", "bravo failure revised"))
    rows = store.query(physical, limit=10)
    ids = {row["id"] for row in rows}
    assert "mem_b" not in ids
    assert "mem_b2" in ids
    assert store.count(physical) == 2

    # Delete sync follows the committed source mutation.
    assert repo.forget("mem_b2") == (True, True)
    assert store.count(physical) == 1

    watermark = read_watermark(store, "memory_items")
    assert watermark is not None
    assert int(watermark["projected_count"]) >= 3
    assert int(watermark["failed_count"]) == 0


def test_projection_without_active_records_watermark(store) -> None:
    committer = ActiveProjectionCommitter(store, _resolver())
    from rosclaw.memory.runtime_retrieval.active_resolver import ActiveIndexUnavailableError

    with pytest.raises(ActiveIndexUnavailableError):
        committer.save_to_seekdb(_record("mem_orphan", "orphan"))
    watermark = read_watermark(store, "memory_items")
    assert watermark is not None
    assert int(watermark["failed_count"]) == 1
    assert "no_active" in (watermark.get("note") or "")
    assert VersionedCollectionManager(store).registry("memory_items") == []


def test_runtime_uses_the_active_projection_for_native_memory(store, tmp_path) -> None:
    from rosclaw.core.runtime import Runtime, RuntimeConfig

    physical = _build_and_activate(store, [_record("mem_a", "alpha")])
    runtime = Runtime(RuntimeConfig())
    with (
        patch.object(runtime, "_create_seekdb_client", return_value=store),
        patch("rosclaw.storage.versioned_projection.shared_projection_resolver", _resolver),
    ):
        context = runtime._create_data_plane(tmp_path)
        assert isinstance(context.memory_projection, ActiveProjection)
        MemoryRepository(store, projection=context.memory_projection).store(_item("mem_b", "bravo"))
    assert {row["id"] for row in store.query(physical)} == {"mem_a", "mem_b"}


def test_projection_outbox_enqueue_path(store) -> None:
    class FakeOutbox:
        def __init__(self) -> None:
            self.calls = []

        def enqueue(self, target, payload, *, idempotency_key, entity_type, entity_id):
            self.calls.append((target, payload, idempotency_key, entity_type, entity_id))

    outbox = FakeOutbox()
    projection = ActiveProjection(store, _resolver(), outbox=outbox)
    projection.project(_record("mem_q", "queued"))
    projection.project_delete("mem_q")
    assert len(outbox.calls) == 2
    target, payload, key, entity_type, entity_id = outbox.calls[0]
    assert target == ACTIVE_PROJECTION_TARGET
    # The key carries the mutation marker so a later supersede is never
    # deduped away while the original projection is still pending.
    assert key.startswith("memory:mem_q:active_projection:")
    assert entity_type == "memory" and entity_id == "mem_q"
    assert outbox.calls[1][1]["status"] == "deleted"
    # Two different mutations of the same memory get distinct keys.
    projection.project(_record("mem_q", "queued v2"))
    keys = [call[2] for call in outbox.calls]
    assert len(set(keys)) == len(keys)


def test_catch_up_repairs_projection_lag(store) -> None:
    physical = _build_and_activate(store, [_record("mem_a", "alpha")])
    # Simulate a write whose projection failed: present in source of truth,
    # absent from ACTIVE.
    repo = MemoryRepository(store)  # no projection → ACTIVE stays behind
    repo.store(_item("mem_lag", "lagging memory"))
    assert store.count(physical) == 1

    report = catch_up_collection(store, repo, "memory_items", physical, FakeProvider(FAKE_PROFILE))
    assert report["verified"] is True
    assert report["upserted_missing"] == 1
    assert store.count(physical) == 2


def test_sync_repairs_same_timestamp_content_and_scope_change(store) -> None:
    initial = _item("mem_a", "alpha").to_record()
    physical = _build_and_activate(store, [initial])
    store.update("memory_items", "mem_a", {
        "body_id": "another_body", "document": "revised", "updated_at": initial["updated_at"]
    })
    repo = MemoryRepository(store)
    provider = FakeProvider(FAKE_PROFILE)
    report = catch_up_collection(store, repo, "memory_items", physical, provider)
    assert report["upserted_stale"] == 1
    [row] = store.query(physical)
    assert row["body_id"] == "another_body"
    assert row["document"] == "revised"
    assert catch_up_collection(store, repo, "memory_items", physical, provider)["upserted_stale"] == 0


def test_catch_up_removes_no_longer_active_rows(store) -> None:
    physical = _build_and_activate(store, [_record("mem_a", "alpha")])
    repo = MemoryRepository(store, projection=ActiveProjection(store, _resolver()))
    repo.store(_item("mem_b", "bravo"))
    assert store.count(physical) == 2
    # Direct engine-side delete bypasses the projection: ACTIVE still has it.
    store.delete("memory_items", "mem_b")
    report = catch_up_collection(store, repo, "memory_items", physical, FakeProvider(FAKE_PROFILE))
    assert report["deleted_extra"] == 1
    assert store.count(physical) == 1


def test_rollback_catches_up_before_switch(store) -> None:
    """v4 §3.8: OLD is never assumed current — catch-up precedes the switch."""
    records = [_record("mem_a", "alpha"), _record("mem_b", "bravo")]
    gen1 = _build_and_activate(store, records)
    gen2 = _build_and_activate(store, records)
    assert gen1 != gen2

    # A new memory projects only into the CURRENT ACTIVE (gen2).
    repo = MemoryRepository(store, projection=ActiveProjection(store, _resolver()))
    repo.store(_item("mem_new", "new after gen1"))
    assert store.count(gen2) == 3
    assert store.count(gen1) == 2  # OLD is behind

    mgr = VersionedCollectionManager(store, None)

    def _catch_up(target_row):
        catch_up_collection(
            store,
            repo,
            "memory_items",
            str(target_row["physical_collection"]),
            FakeProvider(FAKE_PROFILE),
        )

    restored = mgr.rollback("memory_items", catch_up=_catch_up)
    assert restored["physical_collection"] == gen1
    assert store.count(gen1) == 3  # caught up BEFORE the switch
    ids = {row["id"] for row in store.query(gen1, limit=10)}
    assert "mem_new" in ids


def test_rollback_aborts_when_catch_up_fails(store) -> None:
    records = [_record("mem_a", "alpha")]
    gen1 = _build_and_activate(store, records)
    gen2 = _build_and_activate(store, records)
    mgr = VersionedCollectionManager(store, None)

    def _failing_catch_up(target_row):
        raise RuntimeError("provider unavailable for catch-up")

    with pytest.raises(RuntimeError, match="catch-up"):
        mgr.rollback("memory_items", catch_up=_failing_catch_up)
    # Pointer unchanged: gen2 is still ACTIVE.
    active = mgr.active("memory_items")
    assert active["physical_collection"] == gen2
    assert gen1 != gen2


def test_in_batch_supersede_never_resurrects(store) -> None:
    """Review finding: a batch [upsert(m1), supersede(m1)] must end with m1
    ABSENT from ACTIVE (the old inline-delete-then-re-upsert order
    resurrected superseded memories)."""
    physical = _build_and_activate(store, [_record("mem_a", "alpha")])
    committer = ActiveProjectionCommitter(store, _resolver())
    active = _record("mem_m1", "first version")
    superseded = {**active, "status": "superseded"}
    store.insert("memory_items", superseded)
    committer.save_to_seekdb_batch([active, superseded])
    ids = {row["id"] for row in store.query(physical, limit=10)}
    assert "mem_m1" not in ids
    assert store.count(physical) == 1


def test_outbox_late_active_replay_preserves_source_history_and_watermark(store) -> None:
    old = {**_record("mem_a", "old action"), "event_time": 1, "updated_at": 10}
    physical = _build_and_activate(store, [old])
    superseded = {**old, "status": "superseded", "updated_at": 20}
    newest = {**_record("mem_b", "latest action"), "event_time": 2, "updated_at": 30}
    store.insert("memory_items", superseded)
    store.insert("memory_items", newest)

    with_outbox = OutboxStore(":memory:")
    projection = ActiveProjection(store, outbox=with_outbox)
    provider = FakeProvider(FAKE_PROFILE)
    committer = ActiveProjectionCommitter(store, _resolver(provider))
    worker = OutboxWorker(with_outbox, committer, target=ACTIVE_PROJECTION_TARGET)
    try:
        projection.project(superseded)
        projection.project(newest)
        assert worker.flush() == 2
        watermark = read_watermark(store, "memory_items")
        assert watermark["last_memory_id"] == "mem_b"
        assert watermark["last_memory_event_time"] == 30
        assert watermark["projected_count"] == 2

        projection.project(old)
        # Simulate a crash after the destination commit and before the ACK.
        [record] = with_outbox.claim(1, owner="lost-ack", lease_sec=-1)
        committer.save_to_seekdb({**record.payload, "idempotency_key": record.idempotency_key})
        assert worker.flush() == 1

        assert [row["id"] for row in store.query(physical)] == ["mem_b"]
        [source] = store.query("memory_items", filters={"id": "mem_a"})
        assert source["status"] == "superseded"
        assert source["updated_at"] == 20
        assert read_watermark(store, "memory_items") == watermark
        assert provider.calls == [("document", [newest["document"]])]
        assert with_outbox.stats()["delivered"] == 3
    finally:
        with_outbox.close()


def test_reversed_update_and_delete_notifications_read_canonical_memory(store) -> None:
    old = {**_record("mem_a", "original"), "updated_at": 10}
    physical = _build_and_activate(store, [old])
    newer = {**_record("mem_a", "revised"), "updated_at": 20}
    store.insert("memory_items", newer)
    provider = FakeProvider(FAKE_PROFILE)
    committer = ActiveProjectionCommitter(store, _resolver(provider))

    committer.save_to_seekdb_batch([newer, old, {"id": "mem_a", "status": "deleted"}])
    [current] = store.query(physical)
    assert current["title"] == "revised"
    assert current["updated_at"] == 20
    assert provider.calls == [("document", [newer["document"]])]

    store.delete("memory_items", "mem_a")
    committer.save_to_seekdb(old)
    assert store.count(physical) == 0
    assert len(provider.calls) == 1


def test_concurrent_supersession_during_embedding_is_reconciled(store) -> None:
    old = {**_record("mem_a", "original"), "updated_at": 10}
    physical = _build_and_activate(store, [old])
    newer = {**_record("mem_a", "revised"), "updated_at": 20}
    store.insert("memory_items", newer)

    class SupersedingProvider(FakeProvider):
        def encode_documents(self, texts):
            store.insert("memory_items", {**newer, "status": "superseded", "updated_at": 30})
            return super().encode_documents(texts)

    provider = SupersedingProvider(FAKE_PROFILE)
    committer = ActiveProjectionCommitter(store, _resolver(provider))
    committer.save_to_seekdb(newer)
    assert store.count(physical) == 0
    assert read_watermark(store, "memory_items")["last_memory_event_time"] == 30


def test_projection_retries_refresh_after_a_partial_commit(store) -> None:
    physical = _build_and_activate(store, [_record("mem_a", "original")])
    newer = _record("mem_b", "revised")
    store.insert("memory_items", newer)
    provider = FakeProvider(FAKE_PROFILE)
    committer = ActiveProjectionCommitter(store, _resolver(provider))
    with (
        patch.object(store, "refresh_index", side_effect=RuntimeError("refresh failed")),
        pytest.raises(RuntimeError, match="refresh failed"),
    ):
        committer.save_to_seekdb(newer)
    assert store.count(physical) == 2

    with patch.object(store, "refresh_index", wraps=store.refresh_index) as refresh:
        committer.save_to_seekdb(newer)
        refresh.assert_called_once_with(physical)
    assert len(provider.calls) == 1


def test_active_projection_outbox_deduplicates_untimestamped_replay() -> None:
    outbox = OutboxStore(":memory:")
    projection = ActiveProjection(None, outbox=outbox)
    try:
        active = {"id": "mem_a", "status": "active", "title": "old"}
        projection.project(active)
        projection.project(active)
        projection.project({**active, "status": "superseded"})
        assert outbox.stats()["pending"] == 2
    finally:
        outbox.close()


def test_shared_resolver_reused_across_projections(store) -> None:
    """Review finding: default projections must not rebuild the provider
    per write — one process-level resolver is shared."""
    from rosclaw.storage.versioned_projection import shared_projection_resolver

    first = shared_projection_resolver()
    second = shared_projection_resolver()
    assert first is second
    committer_a = ActiveProjectionCommitter(store)
    committer_b = ActiveProjectionCommitter(store)
    assert committer_a._resolver is committer_b._resolver


def test_sql_projection_notifies_by_id_and_distinguishes_concurrent_revisions() -> None:
    outbox = OutboxStore(":memory:")
    try:
        projection = ActiveProjection(None, source_store=object(), outbox=outbox)
        record = {"id": "mem_a", "document": "first", "updated_at": 42}
        projection.project(record)
        projection.project(record)
        projection.project({**record, "document": "second"})
        notifications = outbox.claim(10, owner="test", lease_sec=1)
        assert [event.payload for event in notifications] == [{"id": "mem_a"}] * 2
    finally:
        outbox.close()


@pytest.mark.parametrize("damage", ["document", "evidence", "scope"])
def test_sync_verifies_actual_text_and_all_metadata(store, damage):
    record = _item("mem_a", "alpha").to_record()
    physical = _build_and_activate(store, [record])
    collection = store._client.get_collection(physical)
    provider = FakeProvider(FAKE_PROFILE)
    text = "stale text" if damage == "document" else record["document"]
    metadata = dict(record)
    if damage == "evidence":
        metadata["evidence_refs"] = '["unrelated"]'
    if damage == "scope":
        metadata["joint_name"] = "other"
    collection.upsert(
        ids=["mem_a"], documents=[text], metadatas=[metadata],
        embeddings=provider.encode_documents([text]),
    )
    repo = MemoryRepository(store)
    report = catch_up_collection(store, repo, "memory_items", physical, provider)
    assert report["upserted_stale"] == 1
    result = collection.get(ids=["mem_a"], include=["documents", "metadatas"])
    assert result["documents"] == [record["document"]]
    assert result["metadatas"] == store.query("memory_items")
    assert not catch_up_collection(store, repo, "memory_items", physical, provider)["upserted_stale"]


def test_rollback_aborts_on_same_count_source_change_during_encoding(store):
    record = _item("mem_a", "alpha").to_record()
    old = _build_and_activate(store, [record])
    current = _build_and_activate(store, [record])
    store.insert("memory_items", {**record, "document": "edit"})
    repo = MemoryRepository(store)

    class RacingProvider(FakeProvider):
        def encode_documents(self, texts):
            store.insert("memory_items", {**record, "document": "newest"})
            return super().encode_documents(texts)

    provider = RacingProvider(FAKE_PROFILE)
    manager = VersionedCollectionManager(store)
    with pytest.raises(RuntimeError, match="source changed"):
        manager.rollback("memory_items", catch_up=lambda target: catch_up_collection(
            store, repo, "memory_items", target["physical_collection"], provider
        ))
    assert manager.active("memory_items")["physical_collection"] == current
    assert read_watermark(store, "memory_items") is None
    assert store.query(old)[0]["document"] == record["document"]


def test_sync_rechecks_source_after_refresh_even_without_writes(store, monkeypatch):
    record = _item("mem_a", "alpha").to_record()
    physical = _build_and_activate(store, [record])
    refresh = store.refresh_index

    def revoke(name):
        refresh(name)
        store.update("memory_items", "mem_a", {"status": "superseded"})

    monkeypatch.setattr(store, "refresh_index", revoke)
    with pytest.raises(RuntimeError, match="source changed"):
        catch_up_collection(store, MemoryRepository(store), "memory_items", physical,
                            FakeProvider(FAKE_PROFILE))
    assert read_watermark(store, "memory_items") is None


def test_sync_rejects_incompatible_revision_before_deleting(store):
    from dataclasses import replace

    physical = _build_and_activate(store, [_item("mem_a", "alpha").to_record()])
    store.delete("memory_items", "mem_a")
    wrong = FakeProvider(replace(FAKE_PROFILE, model_revision="another"))
    with pytest.raises(RuntimeError, match="profile"):
        catch_up_collection(store, MemoryRepository(store), "memory_items", physical, wrong)
    assert store.count(physical) == 1
    assert read_watermark(store, "memory_items") is None


def test_direct_delete_cannot_erase_recreated_source_or_confirm_missing_index(store):
    projection = ActiveProjection(store, _resolver())
    assert projection.project_delete("absent") is False
    record = _item("mem_a", "recreated").to_record()
    physical = _build_and_activate(store, [record])
    assert projection.project_delete("mem_a") is False
    assert store.count(physical) == 1
    assert store.delete("memory_items", "mem_a")
    assert projection.project_delete("mem_a") is True
    assert not store.count(physical)


def test_incremental_delivery_retries_on_generation_change(store, monkeypatch):
    record = _item("mem_a", "alpha").to_record()
    _build_and_activate(store, [record])
    mgr = VersionedCollectionManager(store, FakeProvider(FAKE_PROFILE))
    next_build = mgr.build("memory_items", [record])
    updated = {**record, "document": "revised"}
    store.insert("memory_items", updated)
    refresh = store.refresh_index

    def activate_once(name):
        refresh(name)
        monkeypatch.setattr(store, "refresh_index", refresh)
        mgr.activate("memory_items", analyzer="ngram")

    monkeypatch.setattr(store, "refresh_index", activate_once)
    committer = ActiveProjectionCommitter(store, _resolver())
    committer.save_to_seekdb(updated)
    assert store.query(next_build["physical_collection"])[0]["document"] == "revised"


def test_seekdb_json_roundtrip_allows_one_float_step_but_not_changed_metadata():
    import math

    from rosclaw.storage.versioned_projection import _same_index_row

    stamp = 1797342722.0419757
    adjacent = math.nextafter(stamp, 0.0)
    meta = {"updated_at": stamp, "evidence_refs": '["evt"]'}
    assert _same_index_row(("text", meta), ("text", {**meta, "updated_at": adjacent}))
    for bad in (
        {**meta, "updated_at": math.nextafter(adjacent, 0.0)},
        {**meta, "updated_at": str(stamp)},
        {**meta, "evidence_refs": "[]"},
        {**meta, "extra": None},
        {"updated_at": stamp},
    ):
        assert not _same_index_row(("text", meta), ("text", bad))
    assert not _same_index_row(("text", meta), ("other", meta))


@pytest.mark.parametrize("offline", ["resolve", "encode"])
def test_projection_waits_for_provider_then_reloads_current_row(store, tmp_path, offline):
    from contextlib import closing

    from rosclaw.memory.runtime_retrieval.provider_resolver import ProviderUnavailableError
    from rosclaw.storage.versioned_projection import projection_retry_limit

    physical = _build_and_activate(store, [_record("mem_a", "old")])
    pending = _record("mem_b", "revision one")
    store.insert("memory_items", pending)
    provider = FakeProvider(FAKE_PROFILE)
    resolver = _resolver(provider)
    with closing(OutboxStore(str(tmp_path / "queue"))) as queue:
        projection = ActiveProjection(store, resolver, outbox=queue)
        projection.project(pending)
        worker = OutboxWorker(
            queue, ActiveProjectionCommitter(store, resolver), target=ACTIVE_PROJECTION_TARGET,
            retry_limit=projection_retry_limit,
        )
        from rosclaw.embedding.errors import EmbeddingUnavailableError

        unavailable = (
            patch.object(resolver, "resolve", side_effect=ProviderUnavailableError("offline"))
            if offline == "resolve"
            else patch.object(
                provider, "encode_documents", side_effect=EmbeddingUnavailableError("offline")
            )
        )
        with unavailable:
            assert worker.flush() == 1
            [job] = queue.records()
            assert job.status == "retry" and job.retry_count == 1
            assert read_watermark(store, "memory_items")["projected_count"] == 0
            assert store.count(physical) == 1
            with queue._connection as db:
                db.execute("UPDATE outbox SET next_retry_at = 0, retry_count = 10")
            assert worker.flush() == 1
            assert queue.stats()["retry"] == 1 and not queue.dead_letters()
        store.insert("memory_items", _record("mem_b", "current revision"))
        queue.wake_retries(ACTIVE_PROJECTION_TARGET, {job.id})
        assert worker.flush() == 1
        assert queue.stats()["delivered"] == 1
        [record] = store.query(physical, filters={"id": "mem_b"})
        assert record["title"] == "current revision"
        assert provider.calls == [("document", ["current revision — document"])]


@pytest.mark.parametrize("operation", ["upsert", "delete"])
def test_projection_never_acknowledges_silent_index_write_loss(store, monkeypatch, operation):
    physical = _build_and_activate(store, [_record("mem_a", "old")])
    previous = _record("mem_a", "latest")
    if operation == "delete":
        store.delete("memory_items", "mem_a")
    else:
        store.insert("memory_items", previous)
    committer = ActiveProjectionCommitter(store, _resolver())
    original = store._client.get_collection
    from unittest.mock import Mock

    lossy = Mock(wraps=original(physical))
    setattr(lossy, operation, Mock(return_value=None))

    def lookup(name, *args, **kwargs):
        return lossy if name == physical else original(name, *args, **kwargs)

    with monkeypatch.context() as tmp:
        tmp.setattr(store._client, "get_collection", lookup)
        with pytest.raises((RuntimeError, OSError)):
            committer.save_to_seekdb(previous)
        assert (read_watermark(store, "memory_items") or {}).get("projected_count", 0) == 0
    committer.save_to_seekdb(previous)
    if operation == "delete":
        assert store.count(physical) == 0
    else:
        assert store.query(physical)[0]["title"] == "latest"


@pytest.mark.parametrize("bad", [False, 1, " ", None, ["mem_a"]])
def test_projection_rejects_ambiguous_notification_before_query(bad):
    with pytest.raises(ValueError):
        ActiveProjectionCommitter(None, _resolver()).save_to_seekdb({"id": bad})
    with pytest.raises(ValueError):
        ActiveProjection(None, _resolver(), outbox=object()).project({"id": bad})
    with pytest.raises(ValueError):
        ActiveProjectionCommitter(None, _resolver()).save_to_seekdb(
            {"id": "mem_a", "memory_id": bad}
        )


def test_projection_rejects_conflicting_identifiers():
    with pytest.raises(ValueError):
        ActiveProjectionCommitter(None, _resolver()).save_to_seekdb(
            {"id": "mem_a", "memory_id": "mem_b"}
        )


@pytest.mark.parametrize("value", [True, 1.0])
def test_index_match_rejects_metadata_type_drift(value):
    from rosclaw.storage.versioned_projection import _same_index_row

    assert not _same_index_row(("text", {"revision": 1}), ("text", {"revision": value}))


def test_sql_projection_survives_cold_index_and_recovers_in_place(store, tmp_path, caplog):
    from unittest.mock import MagicMock

    from rosclaw.core.runtime import Runtime, RuntimeConfig
    from rosclaw.memory.retrieval import MemoryQuery
    from rosclaw.memory.seekdb_client import InMemoryStructuredStore, SeekDBSQLStore

    physical = _build_and_activate(store, [_record("mem_a", "old")])
    facts = InMemoryStructuredStore()
    source = MagicMock(spec=SeekDBSQLStore, wraps=facts)
    source.memory_candidates = MagicMock(side_effect=lambda q, **kw: facts.query("memory_items"))
    source.projection_destination = lambda: "fixture-index"
    source.open_retrieval = MagicMock(
        side_effect=[ConnectionError("PRIVATE"), ConnectionError("PRIVATE"), store]
    )
    cfg = RuntimeConfig(
        seekdb_backend="mysql",
        seekdb_url="seekdb://fixture@localhost/robot",
        seekdb_http_url=None,
        storage={"retrieval": {"enabled": True}, "outbox": {"enabled": True}},
    )
    runtime = Runtime(cfg)
    with (
        patch.object(runtime, "_create_seekdb_client", return_value=source),
        patch("rosclaw.storage.versioned_projection.shared_projection_resolver", _resolver),
        patch.object(OutboxWorker, "start"),
    ):
        context = runtime._create_data_plane(tmp_path)
    try:
        facade = context.memory_retrieval
        assert context.retrieval_store is None and context.memory_projection is not None
        repo = MemoryRepository(source, projection=context.memory_projection)
        repo.store(_item("mem_a", "target updated"))
        assert repo.get("mem_a").title == "target updated"
        [pending] = context.outbox.pending()
        assert pending.payload == {"id": "mem_a"}
        query = MemoryQuery(text="target updated", limit=1)
        offline = facade.retrieve(query)
        assert offline.fallback and offline.candidates[0].memory_id == "mem_a"
        source.open_retrieval.assert_called_once_with()
        assert runtime._projection_worker.flush() == 1
        assert context.outbox.stats()["retry"] == 1
        assert store.query(physical)[0]["title"] == "old"
        context.outbox.wake_retries(ACTIVE_PROJECTION_TARGET, {pending.id})
        assert runtime._projection_worker.flush() == 1
        assert context.outbox.stats()["delivered"] == 1
        assert context.retrieval_store is store
        assert store.query(physical)[0]["title"] == "target updated"
        online = facade.retrieve(query)
        assert online.physical_collection == physical
        assert online.candidates[0].memory_id == "mem_a"
        assert source.open_retrieval.call_count == 3
        assert "PRIVATE" not in caplog.text
    finally:
        if runtime._projection_worker is not None:
            runtime._projection_worker.stop()
        context.outbox.close()
