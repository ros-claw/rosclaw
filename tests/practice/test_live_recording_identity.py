"""Bind samples before assigning a sequence or opening a foreign recording."""

import json

import pytest

from rosclaw.core.event_bus import EventBus
from rosclaw.practice.config import PracticeConfig, RecorderConfig, SourceConfig
from rosclaw.practice.coordinator import PracticeCoordinator
from rosclaw.practice.recorder import PracticeRecorder
from rosclaw.practice.schemas import PracticeEventEnvelope
from rosclaw.practice.storage.events import RecordingIdentityError, read_session
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.runtime import RuntimeBus, RuntimeEvent


@pytest.fixture
def capture(tmp_path):
    bus = RuntimeBus(EventBus())
    rec = PracticeRecorder(bus, data_root=tmp_path, config=RecorderConfig(mcap_enabled=True))
    rec.initialize()
    rec.start()
    try:
        yield bus, rec, PracticeLayout(tmp_path)
    finally:
        rec.stop()


SCOPE = {
    "practice_id": "p",
    "robot_id": "r",
    "session_id": "s",
    "episode_id": "e",
    "task_id": "t",
    "skill_id": "sk",
}


def start(bus):
    bus.publish(RuntimeEvent(type="practice.start", source="test", payload=SCOPE))


def sample(**fields):
    return PracticeEventEnvelope(
        **{"source": "camera", "event_type": "camera.frame", **SCOPE, **fields}
    )


def event(envelope, **fields):
    return RuntimeEvent(
        type="camera.frame",
        source="runtime",
        payload=envelope.model_dump(mode="json"),
        **fields,
    )


@pytest.mark.parametrize("field", list(SCOPE))
def test_direct_capture_does_not_replace_the_assigned_identity(capture, field):
    bus, rec, layout = capture
    start(bus)
    other = sample(**{field: "other"})
    with pytest.raises(RecordingIdentityError, match=field):
        rec.record_sample(event(other))
    assert rec.session.practice_id == "p"
    assert rec.flush_barrier()["target"] == 0
    assert not layout.events_jsonl_path("p").read_bytes()


@pytest.mark.parametrize("field", list(SCOPE))
def test_foreign_stop_cannot_finalize_recording(capture, field):
    bus, rec, layout = capture
    start(bus)
    bus.publish(RuntimeEvent(type="practice.stop", source="test", payload={field: "other"}))
    assert rec.session and rec.session.practice_id == "p"
    assert rec.summary is None
    assert not layout.episode_json_path("p").exists()


@pytest.mark.parametrize(
    "where", ["metadata", "robot", "outer", "body", "embedded", "type", "schema", "scope"]
)
def test_inconsistent_frame_taints_only_its_own_capture(capture, where):
    bus, rec, layout = capture
    start(bus)
    rec.record_sample(event(sample(body_id="hand-a")))
    obs = {
        "metadata": RuntimeEvent(type="imu", source="test", metadata={"task_id": "other"}),
        "robot": RuntimeEvent(type="imu", source="test", robot="other"),
        "outer": event(sample(), metadata={"practice_id": "other"}),
        "body": event(sample(body_id="hand-a"), body_id="hand-b"),
        "embedded": event(sample(task_id="other")),
        "type": event(sample(event_type="other.kind")),
        "schema": event(sample(schema_version="practice.event.v999")),
        "scope": RuntimeEvent(type="imu", source="test", payload={"practice_id": "other"}),
    }[where]
    bus.publish(obs)
    rec.record_sample(event(sample(body_id="hand-b")))
    bus.publish(RuntimeEvent(type="practice.stop", source="test", payload=SCOPE))
    assert rec.summary.event_count == 2
    assert rec.summary.mcap_path is None and rec.summary.recovery_sha256 is None
    assert rec.last_flush_barrier["capture_errors"] == 1
    frames = [json.loads(row) for row in layout.events_jsonl_path("p").read_text().splitlines()]
    assert [(f["body_id"], f["sequence_id"]) for f in frames] == [("hand-a", 1), ("hand-b", 2)]


def test_distinct_practices_share_a_bus_without_cross_capture(capture, tmp_path):
    bus, rec, layout = capture
    other = PracticeRecorder(
        bus, data_root=tmp_path / "other", config=RecorderConfig(mcap_enabled=True)
    )
    other.initialize()
    start(bus)
    other.start()
    try:
        second = {k: "two-" + v for k, v in SCOPE.items()}
        bus.publish(RuntimeEvent(type="practice.start", source="test", payload=second))
        for fields in (SCOPE, second):
            bus.publish(event(sample(**fields)))
        for fields in (second, SCOPE):
            bus.publish(RuntimeEvent(type="practice.stop", source="test", payload=fields))
        assert rec.summary.event_count == other.summary.event_count == 1
        assert rec.last_flush_barrier["ok"] and other.last_flush_barrier["ok"]
        assert read_session(layout.session_dir("p"))[1][0]["task_id"] == "t"
    finally:
        other.stop()


def test_sparse_envelopes_gain_recording_scope_without_losing_body_or_time(capture):
    bus, rec, layout = capture
    start(bus)
    for i, body in enumerate(["left", "right"]):
        item = PracticeEventEnvelope(
            practice_id="p",
            robot_id="r",
            source="camera",
            event_type="camera.frame",
            body_id=body,
            timestamp_ns=1000 + i,
        )
        rec.record_sample(event(item))
    bus.publish(RuntimeEvent(type="practice.stop", source="test", payload=SCOPE))
    scope, rows = read_session(layout.session_dir("p"))
    assert {k: scope[k] for k in SCOPE} == SCOPE
    assert [{k: row[k] for k in SCOPE} for row in rows] == [SCOPE, SCOPE]
    assert [(row["body_id"], row["timestamp_ns"]) for row in rows] == [
        ("left", 1000),
        ("right", 1001),
    ]
    pytest.importorskip("mcap")
    assert rec.summary.mcap_path and rec.summary.recovery_sha256


@pytest.mark.parametrize(
    "identity", ["practice_id", "session_id", "task_id", "robot_id", "episode_id"]
)
@pytest.mark.parametrize("delegated", [True, False])
def test_coordinator_validates_before_ownership_and_counts(tmp_path, identity, delegated):
    bus = RuntimeBus(EventBus())
    rec = PracticeRecorder(bus, data_root=tmp_path) if delegated else None
    if rec:
        rec.initialize()
        rec.start()
    cfg = PracticeConfig(
        robot_id="r",
        task_id="task",
        data_root=str(tmp_path),
        sources=SourceConfig(agent=False, runtime=False),
        mock=True,
        publish_to_event_bus=False,
    )
    coordinator = PracticeCoordinator(cfg, runtime_bus=bus, recorder=rec)
    coordinator.initialize()
    coordinator.start()
    try:
        session = coordinator.session
        row = PracticeEventEnvelope(
            practice_id=session.practice_id,
            robot_id="r",
            source="camera",
            event_type="camera.frame",
        )
        wrong = row.model_copy(update={identity: "foreign"})
        before = coordinator._event_count
        with pytest.raises(RecordingIdentityError, match=identity):
            coordinator.emit_event(wrong)
        assert wrong.sequence_id is None
        assert coordinator._event_count == before
        coordinator.emit_event(row)
        assert coordinator._event_count == before + 1
    finally:
        coordinator.stop()
        if rec:
            rec.stop()


def test_second_start_cannot_reopen_or_amend_the_first_capture(capture):
    bus, rec, layout = capture
    start(bus)
    rec.record_sample(event(sample()))
    bus.publish(RuntimeEvent(type="practice.stop", source="test", payload=SCOPE))
    root = layout.session_dir("p")

    def inventory():
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    baseline = inventory()
    with pytest.raises((FileExistsError, RecordingIdentityError)):
        rec.on_event(
            RuntimeEvent(type="practice.start", source="test", payload={**SCOPE, "task_id": "new"})
        )
    assert rec.session is None and inventory() == baseline


@pytest.mark.parametrize(
    "key, value",
    [
        ("practice_id", "../another"),
        ("session_id", "../another"),
        ("episode_id", "../another"),
        ("session_dir", "foreign"),
        ("practice_id", ""),
    ],
)
def test_invalid_coordinates_cannot_create_a_recording(capture, tmp_path, key, value):
    _, rec, layout = capture
    with pytest.raises(ValueError):
        rec.on_event(
            RuntimeEvent(type="practice.start", source="test", payload={**SCOPE, key: value})
        )
    assert rec.session is None and not list(layout.sessions_dir.iterdir())
    assert not (tmp_path / "another").exists()


@pytest.mark.parametrize("previous", ["raw/events.jsonl.001", "frames/rgb/shard", "unindexed"])
def test_reserved_directory_with_unindexed_assets_cannot_be_reclaimed(capture, previous):
    _, rec, layout = capture
    root = layout.session_dir("p")
    existing = root / previous
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"only copy")
    inventory = list(root.rglob("*"))
    with pytest.raises(FileExistsError):
        rec.on_event(RuntimeEvent(type="practice.start", source="test", payload=SCOPE))
    assert rec.session is None and existing.read_bytes() == b"only copy"
    assert list(root.rglob("*")) == inventory


@pytest.mark.parametrize("key", ["practice_id", "session_id", "episode_id"])
@pytest.mark.parametrize("closed", [False, True])
def test_different_writer_cannot_claim_an_existing_identity(capture, tmp_path, key, closed):
    bus, rec, layout = capture
    start(bus)
    rec.record_sample(event(sample()))
    if closed:
        bus.publish(RuntimeEvent(type="practice.stop", source="test", payload=SCOPE))
        if key == "practice_id":
            layout.session_dir("p").rename(tmp_path / "archive")
    second = PracticeRecorder(RuntimeBus(EventBus()), data_root=tmp_path)
    second.initialize()
    second.start()
    other = {**SCOPE, "practice_id": "p2", "session_id": "s2", "episode_id": "e2", key: SCOPE[key]}
    try:
        with pytest.raises((FileExistsError, RecordingIdentityError)):
            second.on_event(RuntimeEvent(type="practice.start", payload=other))
        assert second.session is second._catalog is second._writer is second._mcap_writer is None
        if not closed:
            assert rec.flush_barrier()["ok"]
    finally:
        second.stop()
    from rosclaw.practice.storage.catalog import PracticeCatalog

    catalog = PracticeCatalog(layout.catalog_db_path)
    try:
        assert catalog.get_practice("p")["session_id"] == "s"
        assert catalog.get_practice("p2") is None
    finally:
        catalog.close()


def test_failed_start_releases_every_owned_writer_and_never_seals(capture, monkeypatch):
    _, rec, layout = capture
    with monkeypatch.context() as patch:

        def fail(*args, **kw):
            raise OSError("disk full")

        patch.setattr(rec.layout, "write_manifest", fail)
        with pytest.raises(OSError, match="disk full"):
            rec.on_event(RuntimeEvent(type="practice.start", payload=SCOPE))
    assert rec.session is rec._catalog is rec._writer is rec._mcap_writer is None
    assert not layout.manifest_path("p").exists()
    other = {**SCOPE, "practice_id": "p2", "session_id": "s2", "episode_id": "e2"}
    rec.on_event(RuntimeEvent(type="practice.start", payload=other))
    assert rec.session.practice_id == "p2"


def test_disconnected_recorder_does_not_ack_coordinator_start(tmp_path):
    rec = PracticeRecorder(RuntimeBus(EventBus()), data_root=tmp_path)
    rec.initialize()
    rec.start()
    coord = PracticeCoordinator(
        PracticeConfig(data_root=str(tmp_path), robot_id="r", task_name="task", mock=True),
        runtime_bus=RuntimeBus(EventBus()),
        recorder=rec,
    )
    try:
        coord.initialize()
        with pytest.raises(RecordingIdentityError, match="recorder"):
            coord.start()
        assert coord.session is None and rec.session is None
    finally:
        coord.stop()
        rec.stop()


@pytest.mark.parametrize("field", ["action_id", "frame_id", "parent_event_id"])
def test_envelope_cannot_disagree_with_its_observation_reference(capture, field):
    bus, rec, _ = capture
    start(bus)
    with pytest.raises(RecordingIdentityError, match=field):
        rec.record_sample(event(sample(**{field: "observed"}), metadata={field: "other"}))
    assert rec.flush_barrier()["target"] == 0


def test_repeating_event_id_is_not_a_new_sample(capture):
    bus, rec, layout = capture
    start(bus)
    prior = sample()
    rec.record_sample(event(prior))
    with pytest.raises(RecordingIdentityError, match="event_id"):
        rec.record_sample(event(sample(event_id=prior.event_id, timestamp_ns=789)))
    assert rec.flush_barrier()["target"] == 1
    bus.publish(RuntimeEvent(type="practice.stop", payload=SCOPE))
    assert len(read_session(layout.session_dir("p"))[1]) == 1
    assert not rec.summary.recovery_sha256


def test_new_capture_cannot_overwrite_an_event_in_a_sealed_recording(capture):
    from rosclaw.practice.storage.catalog import PracticeCatalog
    from rosclaw.practice.storage.recovery import read_recording

    bus, rec, layout = capture
    start(bus)
    first = sample()
    rec.record_sample(event(first))
    bus.publish(RuntimeEvent(type="practice.stop", payload=SCOPE))
    pytest.importorskip("mcap")
    baseline = read_recording(layout, "p", None, None, index_chunks=True)
    assert rec.summary.recovery_sha256
    second = {key: "second-" + value for key, value in SCOPE.items()}
    bus.publish(RuntimeEvent(type="practice.start", payload=second))
    for identity in ("before", first.event_id, "after"):
        rec.record_sample(event(sample(**second, event_id=identity)))
    assert not rec.flush_barrier(timeout_sec=3)["ok"]
    bus.publish(RuntimeEvent(type="practice.stop", payload=second))
    assert not rec.summary.mcap_path and not rec.summary.recovery_sha256
    assert not rec.last_flush_barrier["ok"]
    assert read_recording(layout, "p", None, None, index_chunks=True) == baseline
    with PracticeCatalog(layout.catalog_db_path, read_only=True) as cat:
        assert cat.recording_event_ids("p") == ({first.event_id}, {first.event_id})
        good = {"before", "after"}
        assert cat.recording_event_ids(second["practice_id"]) == (good, good)


def test_legacy_coordinator_rejects_event_alias_before_ingest(tmp_path):
    cfg = PracticeConfig(
        robot_id="r",
        data_root=str(tmp_path),
        sources=SourceConfig(agent=False, runtime=False),
        mock=True,
        publish_to_event_bus=False,
    )
    coord = PracticeCoordinator(cfg)
    try:
        for i in range(2):
            coord.initialize()
            coord.start()
            row = PracticeEventEnvelope(
                practice_id=coord.session.practice_id,
                robot_id="r",
                source="runtime",
                event_type="sensor",
                event_id="reused",
            )
            coord.emit_event(row)
            coord.stop()
            assert coord.summary.outcome == ("SUCCESS" if i == 0 else "FAILED")
        assert "event_identity_conflict" in coord.summary.failure_labels
        assert not coord.summary.seekdb_committed
    finally:
        coord.stop()
        coord.catalog.close()


@pytest.mark.parametrize("bad", [
    '"task_id":"foreign","task_id":"t"',
    '"payload":{"distance":2,"distance":3}',
    '"payload":{"distance":1e999}',
    r'"payload":{"label":"\udfff"}',
])
def test_ambiguous_jsonl_identity_is_rejected_before_distillation(tmp_path, bad):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "events.jsonl.001").write_text('{"event_id":"a",' + bad + '}\n')
    (raw / "events.jsonl").write_text('{"event_id":"b","task_id":"t"}\n')
    with pytest.raises(ValueError, match=r"events.jsonl.001 line 1"):
        read_session(tmp_path)


@pytest.mark.parametrize("yaml", [
    "task_id: foreign\ntask_id: t\n",
    "task:\n  task_id: foreign\n  task_id: t\n",
    "<<: {task_id: foreign}\ntask_id: t\n",
])
def test_ambiguous_manifest_cannot_set_recording_scope(tmp_path, yaml):
    layout = PracticeLayout(tmp_path)
    raw = layout.events_jsonl_path("p")
    raw.parent.mkdir(parents=True)
    raw.write_text('{"event_id":"a","task_id":"t"}\n')
    layout.manifest_path("p").write_text(yaml)
    with pytest.raises(RecordingIdentityError, match="manifest"):
        read_session(layout.session_dir("p"))
    assert layout.read_manifest("p") is None


@pytest.mark.parametrize("bad", [
    {"sensor": {1: "wrong", "1": "reading"}},
    {"sensor": float("nan")},
    {"sensor": float("inf")},
])
def test_nonportable_payload_rejected_before_assigning_id_or_sequence(capture, bad):
    bus, rec, layout = capture
    start(bus)
    invalid = RuntimeEvent(type="imu", source="test", payload=bad)
    with pytest.raises(RecordingIdentityError):
        rec.record_sample(invalid)
    assert rec.flush_barrier()["target"] == 0
    assert layout.events_jsonl_path("p").read_bytes() == b""


@pytest.mark.parametrize("change", [
    {"timestamp_ns": True}, {"timestamp_ns": "1000"}, {"timestamp_ns": -1},
    {"timestamp_utc": "1970-01-01T00:00:00.000001001Z"},
])
def test_conflicting_capture_log_times_are_rejected_before_binding(capture, change):
    bus, rec, layout = capture
    start(bus)
    frame = event(sample(timestamp_ns=1000))
    frame.payload.update(change)
    with pytest.raises(ValueError):
        rec.record_sample(frame)
    assert rec.flush_barrier()["target"] == 0
    assert layout.events_jsonl_path("p").read_bytes() == b""


OWNER = {"tenant_id": "lab", "project_id": "survey", "site_id": "east", "policy_id": "v3"}


@pytest.mark.parametrize("location", ["payload", "metadata", "session_metadata", "first_frame"])
def test_live_owner_survives_sparse_frames_and_archive(capture, location):
    bus, rec, layout = capture
    start_payload = dict(SCOPE)
    meta = {}
    if location == "payload":
        start_payload.update(OWNER)
    elif location == "metadata":
        meta.update(OWNER)
    elif location == "session_metadata":
        meta["session_metadata"] = dict(OWNER)
    bus.publish(RuntimeEvent(type="practice.start", payload=start_payload, metadata=meta))
    first = event(sample(body_id="left"))
    if location == "first_frame":
        first.payload.update(OWNER)
    rec.record_sample(first)
    rec.record_sample(event(sample(body_id="right")))
    bus.publish(RuntimeEvent(type="practice.stop", payload=SCOPE))
    scope, frames = read_session(layout.session_dir("p"))
    for item in [scope, *frames, layout.read_manifest("p"), json.loads(layout.episode_json_path("p").read_bytes()), layout.recorded_practice("p")]:
        assert {key: item.get(key) for key in OWNER} == OWNER
    assert [row["body_id"] for row in frames] == ["left", "right"]
    pytest.importorskip("mcap")
    assert rec.summary.recovery_sha256
    from rosclaw.practice.storage.recovery import read_recording

    recovery, _ = read_recording(layout, "p", None, None, index_chunks=True)
    assert OWNER.items() <= recovery["metadata"].items()


@pytest.mark.parametrize("field", OWNER)
@pytest.mark.parametrize("where", ["start", "frame", "stop"])
def test_capture_owner_cannot_be_overridden(capture, field, where):
    bus, rec, layout = capture
    owner = {**SCOPE, **OWNER}
    conflict = {field: "different"}
    if where == "start":
        with pytest.raises(RecordingIdentityError):
            rec.on_event(RuntimeEvent(type="practice.start", payload=owner, metadata={"session_metadata": conflict}))
        assert rec.session is None and not layout.session_dir("p").exists()
    else:
        bus.publish(RuntimeEvent(type="practice.start", payload=owner))
        if where == "frame":
            frame = event(sample())
            frame.payload.update(conflict)
            with pytest.raises(RecordingIdentityError):
                rec.record_sample(frame)
            assert rec.flush_barrier()["target"] == 0
        else:
            bus.publish(RuntimeEvent(type="practice.stop", payload={**SCOPE, **conflict}))
            assert rec.session is not None and rec.summary is None
        assert not layout.episode_json_path("p").exists()


def test_older_unscoped_practice_frames_keep_their_wire_fields():
    frame = sample()
    for payload in (frame.model_dump(), frame.model_dump(mode="json"), json.loads(frame.model_dump_json())):
        assert "policy_id" in payload
        assert {"tenant_id", "project_id", "site_id"}.isdisjoint(payload)


@pytest.mark.parametrize("delegated", [False, True])
def test_coordinator_preserves_frozen_owner_when_reconfigured(tmp_path, delegated):
    from contextlib import ExitStack

    bus = RuntimeBus(EventBus())
    config = PracticeConfig(
        robot_id="arm", data_root=str(tmp_path), sources=SourceConfig(agent=False, runtime=True),
        publish_to_event_bus=False, mock=True, **OWNER,
    )
    rec = PracticeRecorder(bus, data_root=tmp_path) if delegated else None
    coord = PracticeCoordinator(config, runtime_bus=bus, recorder=rec)
    with ExitStack() as stack:
        for component in (rec, coord):
            if component:
                component.initialize()
                stack.callback(component.stop)
                component.start()
        pid = coord.session.practice_id
        config.site_id = "changed"
    layout = PracticeLayout(tmp_path)
    scope, rows = read_session(layout.session_dir(pid))
    assert rows
    for record in [scope, *rows, layout.recorded_practice(pid)]:
        assert {k: record.get(k) for k in OWNER} == OWNER
