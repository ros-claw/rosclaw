"""Exact physical memory routes over independently authorized historical and live reads."""

import json
import threading
from time import monotonic

import pytest

from rosclaw.daemon.receipt_feed import receipt_fact
from rosclaw.memory.runtime_retrieval.facade import build_retrieval_facade
from rosclaw.memory.runtime_retrieval.physical import PhysicalMemoryQuery
from rosclaw.storage.outbox import _canonical_sha256


class Facts:
    def __init__(self):
        self.reads = []
        receipt = {
            "action_id": "navigation-1",
            "body_id": "limo-a",
            "body_snapshot_hash": "revision-old",
            "evidence_domain": "FIXTURE",
        }
        self.receipt = receipt_fact("site-a", "a" * 64, 2, "2026-12-01T12:00:00+00:00", receipt)
        identity = {"scope_id": "site-a", "practice_id": "recorded", "episode_id": "episode-a"}
        self.recording = {
            **identity,
            "id": _canonical_sha256(identity),
            "session_id": "s",
            "robot_id": "robot-a",
            "manifest_sha256": "c" * 64,
            "outcome": "SUCCESS",
            "event_count": 2,
            "body_id": "limo-a",
            "evidence_domain": "UNKNOWN",
            "recorded_at": "2026-12-01T12:00:00+00:00",
            "asset": {"sha256": "b" * 64, "media_type": "application/mcap", "size_bytes": 4096},
        }
        self.recording["content_hash"] = _canonical_sha256(self.recording)

    def read_receipt_facts(self, filters):
        self.reads.append("receipt")
        return [self.receipt]  # deliberately does not enforce the caller's filters

    def read_practice_recording_fact(self, *, scope_id, fact_id):
        self.reads.append("recording")
        return self.recording


def _query(**overrides):
    return PhysicalMemoryQuery.model_validate(
        {
            "body_id": "limo-a",
            "action_id": "navigation-1",
            "allowed_domains": ["FIXTURE"],
            **overrides,
        }
    )


def _retrieve(query, facts, *, scope="site-a", **sources):
    return build_retrieval_facade().retrieve_physical(
        query,
        trusted_scope_id=scope,
        store=facts,
        **sources,
    )


def _live(**changes):
    return {
        "body_id": "limo-a",
        "body_snapshot_hash": "revision-new",
        "evidence_domain": "FIXTURE",
        "observation_state": "live",
        **changes,
    }


def test_exact_receipt_pin_is_not_an_authority_or_a_search_selector():
    facts = Facts()
    digest = facts.receipt["content_hash"]
    pin = _query(expected_fact_sha256=digest)
    report = _retrieve(pin, facts)
    (hit,) = report["hits"]
    assert hit["evidence"]["digest_sha256"] == digest
    assert hit["get_execution_receipt"]["expected_fact_sha256"] == digest
    assert not hit["usable_for_real_execution"] and not report["authorization_granted"]

    for change in ({"body_id": "other"}, {"allowed_domains": ["SHADOW"]}, {"action_id": "other"}):
        wrong = _retrieve(_query(expected_fact_sha256=digest, **change), facts)
        assert wrong["omissions"] == {"task-episodic": "FACT_SCOPE_MISMATCH"}
    wrong = _retrieve(pin, facts, scope="other")
    assert wrong["omissions"] == {"task-episodic": "FACT_SCOPE_MISMATCH"}
    # A reader ignoring the SQL predicate cannot substitute a different valid record.
    mismatch = _retrieve(_query(expected_fact_sha256="0" * 64), facts)
    assert mismatch["omissions"] == {"task-episodic": "FACT_DIGEST_MISMATCH"}
    assert not mismatch["hits"] and digest not in json.dumps(mismatch)
    assert len(facts.reads) == 6
    facts.receipt["receipt"]["body_snapshot_hash"] = "edited"
    assert _retrieve(pin, facts)["omissions"] == {"task-episodic": "FACT_INTEGRITY_ERROR"}

    for invalid in (digest.upper(), digest[:63], " " + digest, digest + "\n", 1, "", False):
        with pytest.raises(ValueError):
            _query(expected_fact_sha256=invalid)
    with pytest.raises(ValueError):
        _query(action_id=None, compare_current_body=True, expected_fact_sha256=digest)


def test_body_comparison_reuses_one_fact_and_reports_current_version():
    facts = Facts()
    report = _retrieve(_query(compare_current_body=True), facts, current_body=_live)

    assert report["status"] == "FOUND"
    assert facts.reads == ["receipt"]
    (hit,) = report["hits"]
    assert hit["evidence"]["digest_sha256"] == facts.receipt["content_hash"]
    assert hit["experts"] == ["task-episodic", "body"]
    assert hit["compatibility"] == "BODY_REVISION_MISMATCH"
    assert hit["value"]["body_snapshot_hash"] == "revision-old"
    assert hit["historical"] is True
    assert hit["usable_for_real_execution"] is False
    assert report["current_body"]["body_snapshot_hash"] == "revision-new"


@pytest.mark.parametrize(
    "scope,body,domain",
    [
        ("site-b", "limo-a", "FIXTURE"),
        ("site-a", "limo-b", "FIXTURE"),
        ("site-a", "limo-a", "HARDWARE"),
    ],
)
def test_backend_cannot_leak_foreign_scope_body_or_domain(scope, body, domain):
    report = _retrieve(_query(body_id=body, allowed_domains=[domain]), Facts(), scope=scope)
    assert report["status"] == "ABSTAIN"
    assert report["hits"] == []
    assert report["expert_status"]["task-episodic"] == "FACT_SCOPE_MISMATCH"


@pytest.mark.parametrize("change", ["missing_id", "bad_count", "missing_field"])
def test_recording_envelope_checks_both_identity_and_schema(change):
    facts = Facts()
    record = facts.recording
    record.pop("content_hash")
    if change == "missing_id":
        del record["id"]
    elif change == "bad_count":
        record["event_count"] = True
    else:
        del record["session_id"]
    record["content_hash"] = _canonical_sha256(record)
    facts.recent_recordings = lambda **kw: [record]
    query = _query(action_id=None, allowed_domains=["UNKNOWN"], recent_recordings=True)
    report = _retrieve(query, facts)
    assert report["hits"] == []
    assert report["expert_status"]["recording"] == "FACT_INTEGRITY_ERROR"


def test_recording_unknown_provenance_must_be_explicit_and_never_exposes_paths():
    facts = Facts()
    facts.recording["asset"]["path"] = "internal/catalog/private/events.mcap"
    facts.recording["content_hash"] = _canonical_sha256(
        {k: v for k, v in facts.recording.items() if k != "content_hash"}
    )
    params = {"action_id": None, "recording_id": facts.recording["id"]}
    refused = _retrieve(_query(**params, allowed_domains=["REPLAY"]), facts)
    assert refused["hits"] == []
    assert facts.reads == []

    report = _retrieve(_query(**params, allowed_domains=["UNKNOWN"]), facts)
    (hit,) = report["hits"]
    assert hit["evidence"]["domain"] == "UNKNOWN"
    assert hit["value"]["asset"]["sha256"] == "b" * 64
    assert "private" not in json.dumps(report)

    other_scope = _retrieve(_query(**params, allowed_domains=["UNKNOWN"]), facts, scope="site-b")
    assert other_scope["hits"] == []
    facts.recording["asset"]["size_bytes"] = 1
    tampered = _retrieve(_query(**params, allowed_domains=["UNKNOWN"]), facts)
    assert tampered["hits"] == []
    assert tampered["expert_status"]["recording"] == "FACT_INTEGRITY_ERROR"


def test_router_bounds_selection_and_does_not_read_excluded_experts():
    facts = Facts()
    report = _retrieve(
        _query(
            compare_current_body=True,
            recording_id=facts.recording["id"],
            allowed_domains=["FIXTURE", "UNKNOWN"],
            max_experts=1,
        ),
        facts,
        current_body=lambda: pytest.fail("body read after budget exhausted"),
    )
    assert report["selected_experts"] == ["task-episodic"]
    assert report["status"] == "PARTIAL"
    assert report["omissions"] == {"body": "EXPERT_BUDGET", "recording": "EXPERT_BUDGET"}
    assert facts.reads == ["receipt"]


def test_top_k_and_serialized_context_budget_are_visible():
    facts = Facts()
    query = _query(recording_id=facts.recording["id"], allowed_domains=["FIXTURE", "UNKNOWN"])
    top_k = _retrieve(query.model_copy(update={"top_k": 1}), facts)
    assert len(top_k["hits"]) == 1
    assert top_k["omissions"]["recording"] == "TOP_K_BUDGET"

    facts.receipt["receipt"]["description"] = "大" * 1000
    facts.receipt["content_hash"] = _canonical_sha256(
        {k: v for k, v in facts.receipt.items() if k != "content_hash"}
    )
    bounded = _retrieve(query.model_copy(update={"max_bytes": 1600}), facts)
    assert bounded["omissions"]["task-episodic"] == "CONTEXT_BUDGET_INSUFFICIENT"
    assert len(json.dumps(bounded, ensure_ascii=False).encode()) <= 1600
    assert bounded["status"] == "PARTIAL"
    assert len(bounded["hits"]) == 1


def test_unresponsive_history_returns_completed_current_body_before_deadline():
    release = threading.Event()
    stopped = threading.Event()
    facts = Facts()

    def wait_for_response(filters):
        try:
            release.wait(3)
            return [facts.receipt]
        finally:
            stopped.set()

    facts.read_receipt_facts = wait_for_response
    start = monotonic()
    try:
        report = _retrieve(
            _query(compare_current_body=True, timeout_ms=75), facts, current_body=_live
        )
        assert report["expert_status"]["task-episodic"] == "TIMEOUT"
        assert report["current_body"]["body_snapshot_hash"] == "revision-new"
        assert report["status"] == "PARTIAL"
        assert monotonic() - start < 1
    finally:
        release.set()
        assert stopped.wait(2)


def test_foreign_current_body_is_neither_used_for_comparison_nor_returned():
    report = _retrieve(
        _query(compare_current_body=True), Facts(), current_body=lambda: _live(body_id="limo-b")
    )
    assert report["current_body"] is None
    assert report["expert_status"]["body"] == "CURRENT_BODY_SCOPE_MISMATCH"
    assert "limo-b" not in json.dumps(report)


def test_stale_observation_cannot_match_current_body_even_with_equal_revision():
    report = _retrieve(
        _query(compare_current_body=True),
        Facts(),
        current_body=lambda: _live(body_snapshot_hash="revision-old", observation_state="stale"),
    )
    assert report["current_body"]["observation_comparable"] is False
    assert report["hits"][0]["compatibility"] == "CURRENT_OBSERVATION_UNAVAILABLE"


def test_cli_binds_scope_from_operator_and_does_not_query_embeddings(monkeypatch, capsys):
    from rosclaw.entrypoint import _dispatch
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    facts = Facts()
    argv = [
        "memory",
        "physical",
        "--action-id",
        "navigation-1",
        "--body",
        "limo-a",
        "--domain",
        "FIXTURE",
    ]
    monkeypatch.setattr("sys.argv", ["rosclaw", *argv])
    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "site-a")
    monkeypatch.setenv("ROSCLAW_MEMORY_SEEKDB_URL", "seekdb://reader@localhost/fixture")
    monkeypatch.setattr(
        SeekDBSQLStore, "read_receipt_facts", lambda _, filters: facts.read_receipt_facts(filters)
    )
    monkeypatch.setattr(
        "rosclaw.memory.runtime_retrieval.facade.MemoryRetrievalFacade.retrieve",
        lambda *_: pytest.fail("exact path invoked semantic search"),
    )
    assert _dispatch(argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["scope_id"] == "site-a"
    assert result["hits"][0]["evidence"]["evidence_id"] == facts.receipt["id"]
    digest = result["hits"][0]["evidence"]["digest_sha256"]
    for command in (argv, ["memory", "action-receipt", *argv[3:]]):
        assert _dispatch([*command, "--expected-fact-sha256", digest]) == 0
        assert digest in capsys.readouterr().out
        assert _dispatch([*command, "--expected-fact-sha256", "0" * 64]) == 1
        assert "FACT_DIGEST_MISMATCH" in capsys.readouterr().out


@pytest.mark.parametrize(
    "change", [{}, {"clock_epoch": 2}, {"frame_id": "map"}, {"calibration_revision": "old"}]
)
def test_verified_recording_window_filters_context_and_keeps_unknown_provenance(tmp_path, change):
    import hashlib

    from rosclaw.practice.storage.layout import PracticeLayout
    from rosclaw.practice.writers.mcap_writer import McapWriter

    pytest.importorskip("mcap")
    facts = Facts()
    path = PracticeLayout(tmp_path).mcap_path("recorded")
    path.parent.mkdir(parents=True)
    capture = {
        "source": "camera",
        "stream_id": "rgbd",
        "clock_id": "capture-clock",
        "clock_epoch": 1,
        "frame_id": "optical",
        "tf_revision": "tf-1",
        "calibration_revision": "cal-1",
    }
    with McapWriter(path) as writer:
        for timestamp, body in [(20, "other-body"), (30, "limo-a")]:
            writer.write(
                {
                    **capture,
                    "timestamp_ns": timestamp,
                    "source_timestamp_ns": timestamp,
                    "source_sequence": timestamp,
                    "event_id": f"frame-{timestamp}",
                    "event_type": "camera.rgbd_frame",
                    "body_id": body,
                    "robot_id": "robot-a",
                    "practice_id": "recorded",
                }
            )
    facts.recording["robot_id"] = "robot-a"
    facts.recording["asset"] |= {
        "path": path.relative_to(tmp_path).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
    }
    facts.recording["content_hash"] = _canonical_sha256(
        {k: v for k, v in facts.recording.items() if k != "content_hash"}
    )
    query = _query(
        action_id=None,
        recording_id=facts.recording["id"],
        allowed_domains=["UNKNOWN"],
        recording_window={
            **{k: v for k, v in capture.items() if k != "source"},
            "start_ns": 10,
            "end_ns": 40,
            **change,
        },
    )
    result = _retrieve(query, facts, recordings_root=tmp_path)
    assert "other-body" not in json.dumps(result)
    if change:
        assert result["hits"] == []
        assert result["expert_status"]["recording"] == "RECORDED_OBSERVATION_MATCH_MISSING"
    else:
        (hit,) = result["hits"]
        assert hit["evidence"]["domain"] == "UNKNOWN"
        assert hit["value"]["window"]["event_count"] == 1
        assert hit["value"]["window"]["first_timestamp_ns"] == 30
        assert hit["value"]["window"]["alignment"]["capture_contexts"][0]["frame_id"] == "optical"
        with path.open("ab") as stream:
            stream.write(b"tampered")
        invalid = _retrieve(query, facts, recordings_root=tmp_path)
        assert invalid["hits"] == []
        assert invalid["expert_status"]["recording"] == "RECORDING_INTEGRITY_ERROR"


@pytest.fixture
def mixed_recording(tmp_path):
    import hashlib

    from rosclaw.practice.storage.layout import PracticeLayout
    from rosclaw.practice.writers.mcap_writer import McapWriter

    pytest.importorskip("mcap")
    facts = Facts()
    path = PracticeLayout(tmp_path).mcap_path("recorded")
    path.parent.mkdir(parents=True)
    context = {
        "robot_id": "robot-a",
        "practice_id": "recorded",
        "body_id": "limo-a",
        "clock_id": "robot-clock",
        "clock_epoch": 3,
        "tf_revision": "tf-2",
        "calibration_revision": "cal-2",
        "map_revision": "map-2",
        "frame_id": "map",
    }
    with McapWriter(path) as writer:

        def add(time, event_type, stream_id, payload, **override):
            writer.write(
                {
                    **context,
                    **override,
                    "timestamp_ns": time,
                    "source_timestamp_ns": time,
                    "event_id": f"event-{time}",
                    "source": "runtime",
                    "stream_id": stream_id,
                    "event_type": event_type,
                    "payload": payload,
                }
            )

        def odometry(x):
            return {
                "frame_id": "map",
                "child_frame_id": "base",
                "position_xyz": [x, 0, 0],
                "orientation_xyzw": [0, 0, 0, 1],
            }

        add(10, "dds.odometry", "navigation", odometry(1.0))
        add(15, "dds.odometry", "navigation", odometry(0.0), calibration_revision="cal-1")
        add(20, "dds.odometry", "navigation", odometry(0.1), map_revision="map-1")
        add(25, "dds.odometry", "navigation", odometry(0.2), body_id="foreign-body")
        add(30, "dds.odometry", "navigation", odometry(0.3))
        add(35, "dds.odometry", "navigation", odometry(0.0) | {"frame_id": "odom"})
        add(40, "dds.odometry", "navigation", odometry(0.4), clock_epoch=2)
        add(
            50,
            "camera.rgbd_frame",
            "camera",
            {
                "camera_id": "front",
                "width": 640,
                "height": 480,
                "rgb_ref": "/private/should-not-leak.png",
                "rgb_encoding": "rgb8",
            },
            frame_id="camera_optical",
        )
        add(
            55,
            "camera.rgbd_frame",
            "camera",
            {"camera_id": "front", "width": 640, "height": 480},
            frame_id="camera_optical",
            clock_epoch=2,
        )
        add(
            60,
            "dds.foot_contact",
            "contacts",
            {"left_contact": True, "right_contact": False, "left_force_n": 7.5},
            frame_id="base",
        )
        add(
            65,
            "dds.foot_contact",
            "contacts",
            {"left_contact": "false", "right_contact": True},
            frame_id="base",
        )
    facts.recording["robot_id"] = "robot-a"
    facts.recording["asset"] |= {
        "path": path.relative_to(tmp_path).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
    }
    facts.recording["content_hash"] = _canonical_sha256(
        {k: v for k, v in facts.recording.items() if k != "content_hash"}
    )
    base = {
        "action_id": None,
        "recording_id": facts.recording["id"],
        "allowed_domains": ["UNKNOWN"],
    }
    window = {
        **{
            k: context[k]
            for k in (
                "clock_id",
                "clock_epoch",
                "tf_revision",
                "calibration_revision",
                "map_revision",
                "frame_id",
            )
        },
        "start_ns": 0,
        "end_ns": 70,
        "stream_id": "navigation",
    }
    return facts, base, window


def test_spatial_query_orders_same_revision_observations_by_exact_distance(
    tmp_path, mixed_recording
):
    facts, base, window = mixed_recording
    query = _query(
        **base,
        recording_window=window,
        recording_search={
            "modality": "spatial",
            "near_xyz_m": [0.0, 0.0, 0.0],
            "radius_m": 2.0,
        },
    )
    report = _retrieve(query, facts, recordings_root=tmp_path)
    (hit,) = report["hits"]
    assert hit["experts"] == ["spatial"]
    assert hit["historical"] and not hit["usable_for_real_execution"]
    matches = hit["value"]["window"]["matches"]
    assert [item["event_id"] for item in matches] == ["event-30", "event-10"]
    assert [item["distance_m"] for item in matches] == [0.3, 1.0]
    assert all(item["recording_sha256"] == hit["value"]["asset"]["sha256"] for item in matches)
    assert "foreign-body" not in json.dumps(report)

    narrower = query.model_copy(update={"top_k": 1})
    report = _retrieve(narrower, facts, recordings_root=tmp_path)
    window_result = report["hits"][0]["value"]["window"]
    assert [item["event_id"] for item in window_result["matches"]] == ["event-30"]
    assert window_result["matches_truncated"] is True

    for revision, expected in (
        ({"map_revision": "map-1"}, "event-20"),
        ({"calibration_revision": "cal-1"}, "event-15"),
    ):
        previous = PhysicalMemoryQuery.model_validate(
            query.model_dump() | {"recording_window": window | revision}
        )
        recovered = _retrieve(previous, facts, recordings_root=tmp_path)
        (history,) = recovered["hits"]
        assert history["historical"] and not history["usable_for_real_execution"]
        selection = history["value"]["window"]["selector"]
        assert selection == {
            key: value
            for key, value in (window | revision | {"body_id": "limo-a"}).items()
            if key not in {"start_ns", "end_ns"}
        }
        (geometry,) = history["value"]["window"]["matches"]
        assert geometry["event_id"] == expected


@pytest.mark.parametrize(
    ("modality", "stream", "frame", "identified"),
    [
        ("visual", "camera", "camera_optical", "event-50"),
        ("motion-contact", "contacts", "base", "event-60"),
    ],
)
def test_modalities_supply_only_bound_event_references(
    tmp_path, mixed_recording, modality, stream, frame, identified
):
    facts, base, window = mixed_recording
    query = _query(
        **base,
        recording_window=window | {"stream_id": stream, "frame_id": frame},
        recording_search={"modality": modality},
    )
    report = _retrieve(query, facts, recordings_root=tmp_path)
    (hit,) = report["hits"]
    assert hit["experts"] == [modality]
    (sample,) = hit["value"]["window"]["matches"]
    assert sample["event_id"] == identified
    assert sample["log_time_ns"] == int(identified.split("-")[1])
    assert sample["recording_sha256"] == hit["value"]["asset"]["sha256"]
    assert "/private/" not in json.dumps(report)
    exact = {"modality": modality, "event_id": sample["event_id"]}
    request = query.model_dump() | {"recording_search": exact}
    found = _retrieve(PhysicalMemoryQuery.model_validate(request), facts, recordings_root=tmp_path)
    assert found["hits"][0]["value"]["window"]["matches"] == [sample]
    missing = PhysicalMemoryQuery.model_validate(
        request | {"recording_search": exact | {"event_id": "event-55"}}
    )
    result = _retrieve(missing, facts, recordings_root=tmp_path)
    assert result["hits"] == []
    assert result["expert_status"][modality] == "RECORDING_MODALITY_MATCH_MISSING"


def test_spatial_query_refuses_unversioned_map_before_read(mixed_recording):
    facts, base, window = mixed_recording
    window.pop("map_revision")
    with pytest.raises(ValueError, match="map revision"):
        _query(
            **base,
            recording_window=window,
            recording_search={"modality": "spatial", "near_xyz_m": [0, 0, 0], "radius_m": 2},
        )
    assert facts.reads == []


def test_discover_verified_streams_then_expand_exact_context(tmp_path, mixed_recording):
    facts, base, _ = mixed_recording
    listing = _query(**base, recording_streams={})
    assert _retrieve(listing, facts)["expert_status"] == {
        "recording": "RECORDINGS_ROOT_NOT_CONFIGURED"
    }
    report = _retrieve(listing, facts, recordings_root=tmp_path)
    (hit,) = report["hits"]
    assert not hit["usable_for_real_execution"]
    assert hit["historical"] and hit["evidence"]["domain"] == "UNKNOWN"
    assert "/private/" not in json.dumps(report)
    assert "foreign-body" not in json.dumps(report)
    page = hit["value"]["recording_streams"]
    assert page["earlier_end_ns"] is None
    assert sum(row["event_count"] for row in page["streams"]) == 10
    rgbd = [row for row in page["streams"] if row["event_type"] == "camera.rgbd_frame"]
    assert [row["recording_window"]["clock_epoch"] for row in rgbd] == [2, 3]
    for row in rgbd:
        query = _query(**base, recording_window=row["recording_window"],
                       recording_search={"modality": "visual"})
        (expanded,) = _retrieve(query, facts, recordings_root=tmp_path)["hits"]
        (frame,) = expanded["value"]["window"]["matches"]
        assert frame["event_id"] == row["last_event_id"]
    before = _query(**base, recording_streams={"end_ns": "10"})
    (early,) = _retrieve(before, facts, recordings_root=tmp_path)["hits"]
    (stream,) = early["value"]["recording_streams"]["streams"]
    assert stream["last_event_id"] == "event-10"
    assert stream["recording_window"]["end_ns"] == "10"
    for changes in (
        {"recording_id": None, "recent_recordings": True},
        {"recording_window": stream["recording_window"]},
        {"recording_streams": {"end_ns": True}},
        {"recording_streams": {"end_ns": "1.2"}},
        {"recording_streams": {"end_ns": str(2**64)}},
    ):
        with pytest.raises(ValueError):
            PhysicalMemoryQuery.model_validate(listing.model_dump() | changes)


def test_omitted_map_cannot_mix_visual_revisions(tmp_path, mixed_recording):
    facts, base, window = mixed_recording
    window.pop("map_revision")
    query = _query(**base, recording_window=window | {"stream_id": "camera", "frame_id": "camera_optical"},
                   recording_search={"modality": "visual"})
    report = _retrieve(query, facts, recordings_root=tmp_path)
    assert report["hits"] == []
    assert report["expert_status"]["visual"] == "RECORDED_OBSERVATION_MATCH_MISSING"


def test_cli_verified_stream_pages_are_json(monkeypatch, capsys, mixed_recording, tmp_path):
    from rosclaw.entrypoint import _dispatch
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    facts, base, _ = mixed_recording
    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "site-a")
    monkeypatch.setenv("ROSCLAW_MEMORY_SEEKDB_URL", "seekdb://reader@localhost/fixture")
    monkeypatch.setenv("ROSCLAW_PRACTICE_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(
        SeekDBSQLStore, "read_practice_recording_fact", lambda _, **kw: facts.read_practice_recording_fact(**kw)
    )
    args = ["memory", "physical", "--body", "limo-a", "--domain", "UNKNOWN",
            "--recording-id", base["recording_id"], "--recording-streams", '{"end_ns":"15"}']
    monkeypatch.setattr("sys.argv", ["rosclaw", *args])
    assert _dispatch(args) == 0
    (hit,) = json.loads(capsys.readouterr().out)["hits"]
    assert hit["value"]["recording_streams"]["streams"][0]["last_event_id"] == "event-15"


def test_procedure_requires_planning_and_simulation():
    procedure = {"skill_id": "contact_push_v3", "body_snapshot_hash": "sha256:" + "a" * 64}
    for purpose, domains in (("PLAN", ["HARDWARE"]), ("DIAGNOSIS", ["SIMULATION"])):
        with pytest.raises(ValueError, match="procedural release requires"):
            _query(action_id=None, procedure=procedure, purpose=purpose, allowed_domains=domains)


async def test_harness_physical_query_uses_operator_scope(monkeypatch, tmp_path):
    from rosclaw.mcp.adapters.runtime_client import RuntimeClient
    from rosclaw.mcp.tools import HARNESS_TOOLS, set_client, set_context
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    facts = Facts()
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "site-a")
    monkeypatch.setenv("ROSCLAW_MEMORY_SEEKDB_URL", "mysql://reader@127.0.0.1:1/history")
    set_client(RuntimeClient(project_root=tmp_path, robot_id="limo-a", runtime_profile={}, tool_profile="harness"))
    set_context(project_root=str(tmp_path))
    monkeypatch.setattr(SeekDBSQLStore, "read_receipt_facts", lambda _, filters: facts.read_receipt_facts(filters))
    query_memory = next(tool for tool in HARNESS_TOOLS if tool.__name__ == "query_memory")

    found = json.loads(await query_memory(query=_query().model_dump(mode="json")))
    assert found["ok"] is True
    assert found["data"]["status"] == "FOUND"
    assert found["data"]["hits"][0]["usable_for_real_execution"] is False

    digest = found["data"]["hits"][0]["evidence"]["digest_sha256"]
    request = _query().model_dump(mode="json")
    pinned = json.loads(await query_memory(query={**request, "expected_fact_sha256": digest}))
    assert pinned["ok"] and pinned["data"]["hits"] == found["data"]["hits"]
    wrong = json.loads(await query_memory(query={**request, "expected_fact_sha256": "0" * 64}))
    assert wrong["data"]["status"] == "ABSTAIN" and not wrong["data"]["hits"]
    invalid = json.loads(await query_memory(query={**request, "expected_fact_sha256": "invalid"}))
    assert invalid["error"]["code"] == "PHYSICAL_MEMORY_QUERY_INVALID"
    assert facts.reads == ["receipt"] * 3
    facts.reads.clear()

    for domains in (["UNKNOWN"], ["UNKNOWN", "FIXTURE", "REPLAY", "SHADOW"]):
        query = {
            "allowed_domains": domains,
            "body_id": "private-body",
            "episode_search": {"capability_id": "private.slide", "final_state": "COMPLETED"},
        }
        invalid = json.loads(await query_memory(query=query))
        assert invalid["error"]["code"] == "PHYSICAL_MEMORY_QUERY_INVALID"
        assert "exactly one execution domain" in invalid["error"]["message"]
        assert "private" not in invalid["error"]["message"]
        assert invalid["usable_for_real_execution"] is False

    forged = {**_query().model_dump(mode="json"), "scope_id": "site-b"}
    rejected = json.loads(await query_memory(query=forged))
    assert rejected["ok"] is False
    assert rejected["error"]["code"] == "PHYSICAL_MEMORY_QUERY_INVALID"
    assert rejected["usable_for_real_execution"] is False

    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "site-b")
    denied = json.loads(await query_memory(query=_query().model_dump(mode="json")))
    assert denied["data"]["status"] == "ABSTAIN"
    assert "Stop this search" in denied["data"]["guidance"]
    assert denied["data"]["usable_for_real_execution"] is False
    assert "guidance" not in found["data"]
    assert denied["data"]["hits"] == []

    monkeypatch.delenv("ROSCLAW_MEMORY_SCOPE")
    unconfigured = json.loads(await query_memory(query=_query().model_dump(mode="json")))
    assert unconfigured["ok"] is False
    assert unconfigured["error"]["code"] == "MEMORY_SCOPE_NOT_CONFIGURED"
    assert unconfigured["usable_for_real_execution"] is False
    assert facts.reads == ["receipt"]


def test_episode_discovery_requires_no_action_id_and_preserves_scope():
    facts = Facts()
    facts.receipt["receipt"].update(capability_id="limo.navigate_to_pose", final_state="TIMED_OUT")
    facts.receipt["content_hash"] = _canonical_sha256(
        {key: value for key, value in facts.receipt.items() if key != "content_hash"}
    )

    def search(filters, *, not_before, before, limit):
        assert filters == {
            "scope_id": "site-a",
            "body_id": "limo-a",
            "evidence_domain": "FIXTURE",
            "capability_id": "limo.navigate_to_pose",
            "final_state": "TIMED_OUT",
        }
        assert not_before is before is None and limit == 4
        return [facts.receipt]

    facts.search_receipt_facts = search
    query = _query(
        action_id=None,
        episode_search={"capability_id": "limo.navigate_to_pose", "final_state": "TIMED_OUT", "candidate_limit": 4},
    )

    found = _retrieve(query, facts)
    assert found["status"] == "FOUND"
    assert found["hits"][0]["value"]["action_id"] == "navigation-1"
    assert found["hits"][0]["historical"] is True
    assert found["hits"][0]["usable_for_real_execution"] is False

    facts.receipt["scope_id"] = "another-site"
    refused = _retrieve(query, facts)
    assert refused["status"] == "ABSTAIN"
    assert refused["hits"] == []
    assert refused["expert_status"]["task-episodic"] == "FACT_SCOPE_MISMATCH"


def test_fault_search_rechecks_typed_fields_after_read_and_never_exports_private_errors():
    facts = Facts()
    facts.receipt["receipt"].update(
        schema_version="rosclaw.receipt.v1", capability_id="limo.navigate_to_pose", mode="FIXTURE",
        final_state="FAILED", evidence_level="REQUESTED", fault_code="LIMO_NAVIGATION_STOP_UNVERIFIED",
        errors=[{"code": "PRIVATE_DETAIL", "message": "private-note"}],
    )

    def search(filters, *, not_before, before, limit):
        assert filters["scope_id"] == "site-a" and filters["evidence_domain"] == "FIXTURE"
        assert filters["fault_code"] == "LIMO_NAVIGATION_STOP_UNVERIFIED"
        return [facts.receipt]

    facts.search_receipt_facts = search
    query = _query(action_id=None, episode_search={"fault_code": "LIMO_NAVIGATION_STOP_UNVERIFIED"})
    for code in ("LIMO_NAVIGATION_STOP_UNVERIFIED", "DAEMON_ACTION_FAILED", "PRIVATE_DETAIL", None):
        if code is None:
            del facts.receipt["receipt"]["fault_code"]
        else:
            facts.receipt["receipt"]["fault_code"] = code
        facts.receipt["content_hash"] = _canonical_sha256(
            {k: v for k, v in facts.receipt.items() if k != "content_hash"}
        )
        report = _retrieve(query, facts)
        if code == "LIMO_NAVIGATION_STOP_UNVERIFIED":
            assert report["hits"][0]["value"]["fault_code"] == code
            assert report["hits"][0]["get_execution_receipt"]["expected_fact_sha256"] == facts.receipt["content_hash"]
        else:
            assert report["status"] == "ABSTAIN" and report["hits"] == []
        assert "PRIVATE_DETAIL" not in json.dumps(report) and "private-note" not in json.dumps(report)
    with pytest.raises(ValueError):
        _query(action_id=None, episode_search={"fault_code": "PRIVATE_DETAIL"})


@pytest.mark.parametrize("discover", [True, False])
def test_memory_marks_summaries_and_points_to_the_same_daemon_fact(discover):
    facts = Facts()
    facts.receipt["receipt"].update(
        acknowledgement_stage="REQUEST_ACCEPTED", dispatch_result={}, final_state="FAILED"
    )
    facts.receipt["content_hash"] = _canonical_sha256(
        {k: v for k, v in facts.receipt.items() if k != "content_hash"}
    )
    facts.search_receipt_facts = lambda *args, **kwargs: [facts.receipt]
    query = _query(action_id=None, episode_search={}) if discover else _query()
    (hit,) = _retrieve(query, facts)["hits"]
    assert hit["dispatch_acceptance"] == "UNKNOWN"
    assert hit["receipt_kind"] == ("EPISODE_SUMMARY" if discover else "HISTORICAL_FACT")
    assert hit["get_execution_receipt"] == {
        "run_reference": "navigation-1",
        "expected_fact_sha256": facts.receipt["content_hash"],
    }
    assert not hit["usable_for_real_execution"]


@pytest.mark.parametrize("discover", [True, False])
@pytest.mark.parametrize("corrupt", [
    "recorded_at", "mode", "source_sequence", "missing_source", "wrong_sequence", "wrong_id",
    "wrong_source", "bad_source_format", "bool_sequence", "extra_field",
])
def test_discovery_and_exact_reads_refuse_same_inconsistent_fact(discover, corrupt):
    facts = Facts()
    if corrupt == "mode":
        facts.receipt["receipt"]["mode"] = "REAL"
    elif corrupt == "wrong_id":
        facts.receipt["id"] = "0" * 64
    elif corrupt == "missing_source":
        del facts.receipt["source_id"]
    elif corrupt == "wrong_sequence":
        facts.receipt["source_sequence"] += 1
    elif corrupt == "wrong_source":
        facts.receipt["source_id"] = "e" * 64
    elif corrupt in ("bad_source_format", "bool_sequence"):
        facts.receipt["source_id"] = "bad" if corrupt == "bad_source_format" else "a" * 64
        facts.receipt["source_sequence"] = True if corrupt == "bool_sequence" else 2
        facts.receipt["id"] = _canonical_sha256({
            k: facts.receipt[k] for k in ("scope_id", "source_id", "source_sequence")
        })
    else:
        facts.receipt[corrupt] = "2026-01-01" if corrupt == "recorded_at" else -1
    facts.receipt["content_hash"] = _canonical_sha256(
        {k: v for k, v in facts.receipt.items() if k != "content_hash"}
    )
    facts.search_receipt_facts = lambda *args, **kwargs: [facts.receipt]
    query = _query(action_id=None, episode_search={}) if discover else _query()
    report = _retrieve(query, facts)
    assert report["expert_status"] == {"task-episodic": "FACT_INTEGRITY_ERROR"}
    assert report["hits"] == []


@pytest.mark.parametrize("bounds", [
    {"before": "2026-12-01T12:00:00"},
    {"not_before": "0001-01-01T00:00:00+08:00"},
    {"not_before": "2026-12-01T12:00:00+08:00", "before": "2026-12-01T04:00:00Z"},
    {"not_before": "2026-12-01T12:00:00Z", "before": "2026-12-01T00:00:00Z"},
])
def test_episode_interval_rejects_unordered_and_ambiguous_bounds(bounds):
    with pytest.raises(ValueError):
        _query(action_id=None, episode_search=bounds)


def test_newest_episode_orders_by_instant_and_never_substitutes_an_older_short_hit():
    facts = Facts()

    def row(seq, key, when):
        return receipt_fact("site-a", "a" * 64, seq, when, {
            **facts.receipt["receipt"], "action_id": key,
        })

    old = row(1, "old", "2026-12-01T12:00:00Z")
    new = row(2, "new" * 60, "2026-12-01T06:00:00.000001-06:00")
    tied = row(4, "other", "2026-12-01T12:00:00.000001Z")
    assert new["id"] < tied["id"]
    facts.search_receipt_facts = lambda *args, **kwargs: [old, tied, new]
    query = _query(action_id=None, episode_search={}, top_k=1)
    first = _retrieve(query, facts)
    assert [h["value"]["action_id"] for h in first["hits"]] == [new["action_id"]]
    assert first["omissions"]["task-episodic"] == "TOP_K_BUDGET"
    small = _retrieve(query.model_copy(update={"max_bytes": 1400}), facts)
    assert small["hits"] == [] and small["status"] == "ABSTAIN"
    assert small["omissions"]["task-episodic"] == "CONTEXT_BUDGET_INSUFFICIENT"
    facts.search_receipt_facts = lambda *args, **kwargs: [old]
    assert _retrieve(query.model_copy(update={"max_bytes": 1400}), facts)["hits"]


def test_episode_interval_keeps_nanoseconds_on_offset_rollover():
    facts = Facts()
    old, current = [
        receipt_fact("site-a", "a" * 64, seq, stamp, {
            **facts.receipt["receipt"], "action_id": label,
        })
        for label, seq, stamp in (
            ("old", 2, "2026-12-01T19:00:00.123456777-05:00"),
            ("current", 4, "2026-12-02T05:30:00.123456778+05:30"),
        )
    ]
    facts.search_receipt_facts = lambda *args, **kwargs: [old, current]
    for search in (
        {},
        {"not_before": "2026-12-02T00:00:00.123456778Z",
         "before": "2026-12-02T00:00:00.123456779Z"},
    ):
        query = _query(action_id=None, episode_search=search, top_k=1)
        hits = _retrieve(query, facts)["hits"]
        assert [h["value"]["action_id"] for h in hits] == ["current"]
        assert hits[0]["evidence"]["evidence_id"] == current["id"]


def test_episode_interval_rechecks_original_time_when_store_ignores_filters():
    facts = Facts()
    facts.search_receipt_facts = lambda *args, **kwargs: [facts.receipt]
    for field, value, match in [
        ("before", "2026-12-01T20:00:00+08:00", False),
        ("not_before", "2026-12-01T12:00:00Z", True),
        ("not_before", "2026-12-01T12:00:00.000001Z", False),
    ]:
        query = _query(action_id=None, episode_search={field: value})
        assert bool(_retrieve(query, facts)["hits"]) is match


def test_exact_lookup_filters_old_raw_snapshot_before_returning_it():
    facts = Facts()
    facts.receipt["receipt"].update(
        schema_version="rosclaw.receipt.v1", capability_id="fixture.test", mode="FIXTURE",
        final_state="FAILED", evidence_level="REQUESTED", usable_for_real_execution=True,
        errors=[{"message": "private-detail"}], authorization_decision={"key": "private-value"},
    )
    facts.receipt["content_hash"] = _canonical_sha256(
        {k: v for k, v in facts.receipt.items() if k != "content_hash"}
    )
    report = _retrieve(_query(), facts)
    assert "private-" not in json.dumps(report)
    (hit,) = report["hits"]
    assert hit["value"]["usable_for_real_execution"] is False
    assert hit["evidence"]["digest_sha256"] == facts.receipt["content_hash"]


def test_legacy_receipt_cannot_expose_unknown_fields_even_with_a_matching_hash():
    facts = Facts()
    facts.receipt["receipt"].update(
        description="private notes", errors=["private trace"], dispatch_result={"token": "private token"}
    )
    facts.receipt["content_hash"] = _canonical_sha256(
        {k: v for k, v in facts.receipt.items() if k != "content_hash"}
    )
    report = _retrieve(_query(), facts)
    assert report["status"] == "FOUND"
    assert "private" not in json.dumps(report)
    assert report["hits"][0]["dispatch_acceptance"] == "UNKNOWN"


def test_recent_recordings_verify_each_hit_without_exposing_paths():
    facts = Facts()
    query = _query(action_id=None, allowed_domains=["UNKNOWN"], recent_recordings=True, top_k=1)
    facts.recording["asset"]["path"] = "private/local/path"
    facts.recording["content_hash"] = _canonical_sha256(
        {k: v for k, v in facts.recording.items() if k != "content_hash"}
    )

    def search(*, scope_id, body_id, limit, domains):
        assert domains == ("UNKNOWN",)
        assert (scope_id, body_id, limit) == ("site-a", "limo-a", 2)
        return [facts.recording, facts.recording]

    facts.recent_recordings = search
    result = _retrieve(query, facts)
    assert result["omissions"]["recording"] == "CANDIDATE_WINDOW_LIMIT"
    (hit,) = result["hits"]
    assert hit["evidence"]["evidence_id"] == facts.recording["id"]
    assert not hit["usable_for_real_execution"] and not result["authorization_granted"]
    assert "private/local/path" not in json.dumps(result)
    facts.recording["asset"]["size_bytes"] += 1
    assert _retrieve(query, facts)["expert_status"]["recording"] == "FACT_INTEGRITY_ERROR"
    facts.recording["scope_id"] = "site-A"
    assert _retrieve(query, facts)["expert_status"]["recording"] == "FACT_SCOPE_MISMATCH"
    with pytest.raises(ValueError):
        _query(action_id=None, allowed_domains=["UNKNOWN"], recent_recordings=True, recording_id="a" * 64)
    with pytest.raises(ValueError):
        _query(action_id=None, allowed_domains=["SHADOW"], recent_recordings=True)


def test_cli_resolves_practice_before_listing_streams(
    monkeypatch, capsys, mixed_recording, tmp_path
):
    from rosclaw.entrypoint import _dispatch
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    facts, base, _ = mixed_recording
    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "site-a")
    monkeypatch.setenv("ROSCLAW_MEMORY_SEEKDB_URL", "seekdb://reader@localhost/fixture")
    monkeypatch.setenv("ROSCLAW_PRACTICE_DATA_ROOT", str(tmp_path))

    def lookup(self, **kw):
        assert kw == {"scope_id": "site-a", "body_id": "limo-a", "practice_id": "recorded", "domains": ("UNKNOWN",)}
        return [facts.recording]

    monkeypatch.setattr(SeekDBSQLStore, "find_practice_recordings", lookup, raising=False)
    args = [
        "memory",
        "physical",
        "--body",
        "limo-a",
        "--domain",
        "UNKNOWN",
        "--practice-id",
        "recorded",
        "--recording-streams",
        "{}",
    ]
    monkeypatch.setattr("sys.argv", ["rosclaw", *args])
    assert _dispatch(args) == 0
    (hit,) = json.loads(capsys.readouterr().out)["hits"]
    assert hit["value"]["recording_streams"]["streams"]
    assert hit["evidence"]["evidence_id"] == base["recording_id"]
    args += ["--expected-recording-fact-sha256", hit["evidence"]["digest_sha256"]]
    monkeypatch.setattr("sys.argv", ["rosclaw", *args])
    assert _dispatch(args) == 0
    assert json.loads(capsys.readouterr().out)["hits"] == [hit]
    args[-1] = "a" * 64
    monkeypatch.setattr("sys.argv", ["rosclaw", *args])
    assert _dispatch(args) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["hits"] and result["omissions"] == {"recording": "FACT_DIGEST_MISMATCH"}


def test_recording_pin_is_for_one_recording_only_and_never_selects_a_receipt():
    facts = Facts()
    pin = facts.recording["content_hash"]
    for other in ({}, {"recent_recordings": True}):
        with pytest.raises(ValueError):
            _query(expected_recording_fact_sha256=pin, **other)
    args = {
        "recording_id": facts.recording["id"],
        "expected_fact_sha256": facts.receipt["content_hash"],
        "allowed_domains": ["FIXTURE", "UNKNOWN"],
    }
    report = _retrieve(_query(expected_recording_fact_sha256=pin, **args), facts)
    assert report["status"] == "FOUND" and len(report["hits"]) == 2
    for bad in ("", "x" * 64, "0" * 63):
        with pytest.raises(ValueError):
            _query(expected_recording_fact_sha256=bad, **args)
    report = _retrieve(_query(expected_recording_fact_sha256="0" * 64, **args), facts)
    assert report["status"] == "PARTIAL"
    assert report["omissions"] == {"recording": "FACT_DIGEST_MISMATCH"}
    assert [h["experts"] for h in report["hits"]] == [["task-episodic"]]


@pytest.mark.parametrize("selector", ["recording_id", "practice_id", "recent_recordings"])
def test_recording_queries_preserve_fixture_domain_and_refuse_other_origins(selector):
    facts = Facts()
    record = facts.recording
    record["evidence_domain"] = "FIXTURE"
    record.pop("content_hash")
    record["content_hash"] = _canonical_sha256(record)
    facts.find_practice_recordings = facts.recent_recordings = lambda **kw: [record]
    params = {
        "action_id": None,
        selector: {
            "recording_id": record["id"],
            "practice_id": record["practice_id"],
            "recent_recordings": True,
        }[selector],
    }
    assert _retrieve(_query(**params, allowed_domains=["UNKNOWN"]), facts)["hits"] == []
    for domains in (["FIXTURE"], ["FIXTURE", "UNKNOWN"]):
        report = _retrieve(_query(**params, allowed_domains=domains), facts)
        (hit,) = report["hits"]
        assert hit["evidence"]["domain"] == "FIXTURE"
        assert hit["historical"] and not hit["usable_for_real_execution"]
        assert report["authorization_granted"] is False


@pytest.mark.parametrize("status", ["FOUND", "PARTIAL"])
async def test_episode_guidance_preserves_evidence_and_byte_budget(monkeypatch, status):
    from rosclaw.mcp.tools import _query_physical_memory

    hit = {"experts": ["task-episodic"], "evidence": {"evidence_id": "fact-1"},
           "value": {"action_id": "action-1"}}
    report = {"status": status, "hits": [hit], "omissions": []}
    monkeypatch.setattr(
        "rosclaw.memory.physical_cli.query_configured_physical_memory", lambda _: report
    )
    query = _query(action_id=None, episode_search={}).model_dump(mode="json")
    result = await _query_physical_memory(query)
    assert result["hits"] == [hit] and "guidance" not in report
    assert result["usable_for_real_execution"] is False
    if status == "FOUND":
        assert "evidence.evidence_id" in result["guidance"]
    else:
        assert "guidance" not in result
    hit["value"]["action_id"] = "x" * 700
    limited = await _query_physical_memory({**query, "max_bytes": 1024})
    assert len(json.dumps(limited).encode()) <= 1024
    assert limited["hits"] == [hit] and "guidance" not in limited


def test_live_body_remains_available_when_all_history_slots_are_busy(monkeypatch):
    from rosclaw.memory.runtime_retrieval import physical

    monkeypatch.setattr(physical, "_READ_SLOTS", threading.BoundedSemaphore(0))
    facts = Facts()
    report = _retrieve(_query(compare_current_body=True), facts, current_body=_live)
    assert report["current_body"]["body_snapshot_hash"] == "revision-new"
    assert report["status"] == "PARTIAL"
    assert report["omissions"] == {"task-episodic": "READ_CAPACITY_EXHAUSTED"}
    assert not facts.reads


def test_repeated_episode_fact_cannot_consume_top_k():
    facts = Facts()
    older = receipt_fact("site-a", "a" * 64, 1, "2026-12-01T11:00:00Z",
                         dict(facts.receipt["receipt"], action_id="navigation-0"))
    facts.search_receipt_facts = lambda *a, **kw: [facts.receipt, facts.receipt, older]
    report = _retrieve(_query(action_id=None, episode_search={}, top_k=2), facts)
    assert [hit["value"]["action_id"] for hit in report["hits"]] == ["navigation-1", "navigation-0"]


def test_conflicting_episode_identity_returns_no_history():
    facts = Facts()
    changed = receipt_fact(
        "site-a", "a" * 64, 2, "2026-12-01T12:00:00+00:00",
        dict(facts.receipt["receipt"], body_snapshot_hash="revision-altered"),
    )
    facts.search_receipt_facts = lambda *a, **kw: [facts.receipt, changed]
    report = _retrieve(_query(action_id=None, episode_search={}), facts)
    assert report["status"] == "ABSTAIN"
    assert report["omissions"] == {"task-episodic": "FACT_IDENTITY_CONFLICT"}
    assert not report["hits"]


@pytest.mark.parametrize(
    "change",
    [
        {"observation_state": "stale"},
        {"observation_state": "replay", "source": "file_replay:sample"},
        {"observation_state": None},
        {"is_stale": True},
        {"is_stale": 0},
        {"age_ms": -1},
        {"age_ms": True},
        {"age_ms": None},
        {"source": "file_replay:sample"},
        {"observation_comparable": False},
        {"binding_current": False},
        {"binding_current": None},
        {"is_stale": None},
        {"source": "unknown"},
        {"source": "UNKNOWN"},
        {"source": "FILE_REPLAY:odom"},
        {"source": "sensor:STUB"},
        {"source": "sense:Degraded"},
        {"source": "sensor:\x00odom"},
        {"source": "sensor::odom"},
        {"source": "ros1:limo_scan"},
        {"source": "ros1:limo_diagnostics"},
    ],
)
def test_comparison_requires_consistent_observation_on_both_routes(change):
    facts = Facts()
    live = _live(body_snapshot_hash="revision-old", age_ms=0, is_stale=False,
                 source="sensor:test", binding_current=True)
    live.update(change)
    direct = build_retrieval_facade().compare_body_history(
        facts, trusted_scope_id="site-a", body_id="limo-a", action_id="navigation-1",
        evidence_domain="FIXTURE", live_body_state=live,
    )
    routed = _retrieve(_query(compare_current_body=True), facts, current_body=lambda: live)
    assert routed["hits"][0]["usable_for_real_execution"] is False
    assert routed["current_body"]["observation_comparable"] is False
    assert routed["hits"][0]["compatibility"] == "CURRENT_OBSERVATION_UNAVAILABLE"
    assert direct["compatibility"] == "CURRENT_OBSERVATION_UNAVAILABLE"


def test_repeated_recording_does_not_hide_the_next_distinct_capture():
    facts = Facts()
    first = facts.recording
    second = dict(first, episode_id="other")
    second["id"] = _canonical_sha256(
        {k: second[k] for k in ("scope_id", "practice_id", "episode_id")}
    )
    second["content_hash"] = _canonical_sha256(
        {k: v for k, v in second.items() if k != "content_hash"}
    )
    facts.recent_recordings = lambda **kw: [first, first.copy(), second]
    query = _query(action_id=None, allowed_domains=["UNKNOWN"], recent_recordings=True, top_k=2)
    result = _retrieve(query, facts)
    assert [h["value"]["episode_id"] for h in result["hits"]] == ["episode-a", "other"]
    assert result["omissions"] == {"recording": "CANDIDATE_WINDOW_LIMIT"}


@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("damaged", [False, True])
def test_recent_recordings_reject_conflicts_even_at_page_boundary(top_k, damaged):
    facts = Facts()
    other = dict(facts.recording, manifest_sha256="d" * 64)
    if not damaged:
        other["content_hash"] = _canonical_sha256(
            {k: v for k, v in other.items() if k != "content_hash"}
        )
    facts.recent_recordings = lambda **kw: [facts.recording, other]
    result = _retrieve(
        _query(action_id=None, allowed_domains=["UNKNOWN"], recent_recordings=True, top_k=top_k),
        facts,
    )
    assert not result["hits"]
    expected = "FACT_INTEGRITY_ERROR" if damaged else "FACT_IDENTITY_CONFLICT"
    assert result["omissions"] == {"recording": expected}


def test_recording_streams_with_a_repeated_body_never_enter_memory(tmp_path):
    import hashlib

    from rosclaw.practice.storage.layout import PracticeLayout

    pytest.importorskip("mcap")
    from mcap.writer import Writer

    facts = Facts()
    path = PracticeLayout(tmp_path).mcap_path("recorded")
    path.parent.mkdir(parents=True)
    with path.open("wb") as f:
        writer = Writer(f)
        writer.start()
        channel = writer.register_channel("/rosclaw/events", "json", 0)
        for i, extra in enumerate((b"", b'"body_id":"other-body",'), start=1):
            content = {
                "robot_id": "robot-a", "body_id": "limo-a", "practice_id": "recorded",
                "event_id": f"sample-{i}", "timestamp_ns": i, "event_type": "observation",
                "stream_id": "rgbd", "clock_id": "capture", "clock_epoch": 1,
                "source_timestamp_ns": i, "frame_id": "optical",
            }
            writer.add_message(channel, i, b"{" + extra + json.dumps(content).encode()[1:], i)
        writer.finish()
    facts.recording["robot_id"] = "robot-a"
    facts.recording["asset"] |= {
        "path": path.relative_to(tmp_path).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
    }
    facts.recording["content_hash"] = _canonical_sha256(
        {k: v for k, v in facts.recording.items() if k != "content_hash"}
    )
    query = _query(
        action_id=None, recording_id=facts.recording["id"],
        allowed_domains=["UNKNOWN"], recording_streams={},
    )
    result = _retrieve(query, facts, recordings_root=tmp_path)
    assert not result["hits"]
    assert result["expert_status"]["recording"] == "RECORDING_INVALID"


@pytest.mark.parametrize("scope", ["site-b", "site-A", "", None])
@pytest.mark.parametrize("discovery", [False, True])
def test_current_body_with_conflicting_scope_is_not_compared_or_returned(scope, discovery):
    facts = Facts()
    live = _live(
        scope_id=scope,
        source="mock:other-site",
        age_ms=0,
        is_stale=False,
        body_snapshot_hash="revision-old",
        binding_current=True,
    )
    direct = build_retrieval_facade().compare_body_history(
        facts,
        trusted_scope_id="site-a",
        body_id="limo-a",
        action_id="navigation-1",
        evidence_domain="FIXTURE",
        live_body_state=live,
    )
    facts.search_receipt_facts = lambda *a, **kw: [facts.receipt]
    params = {"action_id": None, "episode_search": {}} if discovery else {}
    routed = _retrieve(_query(compare_current_body=True, **params), facts, current_body=lambda: live)
    assert routed["expert_status"]["body"] == "CURRENT_BODY_SCOPE_MISMATCH"
    assert routed["current_body"] is None
    assert "mock:other-site" not in json.dumps(routed)
    assert direct["current_body_state"] is None
    assert "mock:other-site" not in json.dumps(direct)
    assert direct["compatibility"] == "CURRENT_BODY_SCOPE_MISMATCH"
    assert direct["historical_body_state"]["action_id"] == "navigation-1"
    assert "compatibility" not in routed["hits"][0]


@pytest.mark.parametrize(
    "domain,state,source,expected",
    [
        ("FIXTURE", "live", "mock:camera", "MATCH"),
        ("HARDWARE", "live", "mock:camera", "CURRENT_OBSERVATION_UNAVAILABLE"),
        ("HARDWARE", "live", "FILE_REPLAY:odom", "CURRENT_OBSERVATION_UNAVAILABLE"),
        ("HARDWARE", "live", "ros1:limo_scan", "CURRENT_OBSERVATION_UNAVAILABLE"),
        ("HARDWARE", "live", "sensor:odom", "MATCH"),
        ("REPLAY", "replay", "file_replay:odom", "MATCH"),
        ("REPLAY", "replay", "file_replay:unknown", "CURRENT_OBSERVATION_UNAVAILABLE"),
        ("REPLAY", "live", "sensor:odom", "CURRENT_OBSERVATION_UNAVAILABLE"),
        ("SIMULATION", "live", "sensor:sim", "MATCH"),
        ("SHADOW", "live", "mock:camera", "CURRENT_OBSERVATION_UNAVAILABLE"),
    ],
)
def test_body_comparison_agrees_across_domains_without_granting_execution(
    domain, state, source, expected
):
    facts = Facts()
    facts.receipt = receipt_fact(
        "site-a", "a" * 64, 2, "2026-12-01T12:00:00+00:00",
        {
            "action_id": "navigation-1",
            "body_id": "limo-a",
            "body_snapshot_hash": "revision-old",
            "evidence_domain": domain,
        },
    )
    live = _live(
        scope_id="site-a",
        source=source,
        age_ms=0,
        is_stale=False,
        evidence_domain=domain,
        observation_state=state,
        body_snapshot_hash="revision-old",
        binding_current=True,
    )
    direct = build_retrieval_facade().compare_body_history(
        facts,
        trusted_scope_id="site-a",
        body_id="limo-a",
        action_id="navigation-1",
        evidence_domain=domain,
        live_body_state=live,
    )
    report = _retrieve(
        _query(compare_current_body=True, allowed_domains=[domain]),
        facts,
        current_body=lambda: live,
    )
    (hit,) = report["hits"]
    assert direct["compatibility"] == hit["compatibility"] == expected
    assert direct["historical_body_state"]["usable_for_real_execution"] is False
    assert hit["usable_for_real_execution"] is report["authorization_granted"] is False


@pytest.mark.parametrize(
    "change,expected",
    [
        ({"body_id": "limo-b"}, "BODY_MISMATCH"),
        ({"body_id": ""}, "CURRENT_BODY_UNAVAILABLE"),
        ({"evidence_domain": "HARDWARE"}, "DOMAIN_MISMATCH"),
        ({"scope_id": "site-b"}, "CURRENT_BODY_SCOPE_MISMATCH"),
    ],
)
@pytest.mark.parametrize("found", [True, False])
def test_direct_body_projection_respects_all_bindings_before_returning_state(change, expected, found):
    facts = Facts()
    if not found:
        facts.read_receipt_facts = lambda _: []
    live = _live(body_snapshot_hash="revision-old", source="sensor:private-b", **change)
    direct = build_retrieval_facade().compare_body_history(
        facts, trusted_scope_id="site-a", body_id="limo-a", action_id="navigation-1",
        evidence_domain="FIXTURE", live_body_state=live,
    )
    assert direct["compatibility"] == (expected if found else "HISTORY_UNAVAILABLE")
    assert direct["current_body_state"] is None
    assert "private-b" not in json.dumps(direct)
    assert (direct["historical_body_state"] is not None) == found


@pytest.mark.parametrize(
    "change",
    [
        {"age_ms": {"private-field": "age"}},
        {"source": ["private-field"]},
        {"daemon_instance_id": {"private-field": "other"}},
        {"is_stale": ["private-field"]},
        {"binding_current": {"private-field": True}},
        {"body_snapshot_hash": {"private-field": "revision"}},
        {"observation_state": {"private-field": "live"}},
    ],
)
def test_current_body_projection_never_exports_nested_private_values(change):
    facts = Facts()
    live = _live(
        source="sensor:camera", scope_id="site-a", age_ms=0, is_stale=False, binding_current=True,
        raw={"private-field": 17}, body_snapshot_hash="revision-old",
    )
    live.update(change)
    direct = build_retrieval_facade().compare_body_history(
        facts, trusted_scope_id="site-a", body_id="limo-a", action_id="navigation-1",
        evidence_domain="FIXTURE", live_body_state=live,
    )
    routed = _retrieve(_query(compare_current_body=True), facts, current_body=lambda: live)
    assert direct["current_body_state"] == routed["current_body"]
    assert "private-field" not in json.dumps([direct, routed])
    assert direct["compatibility"] != "MATCH" and routed["hits"][0]["compatibility"] != "MATCH"


def test_current_body_comparison_returns_a_public_snapshot_on_both_routes():
    live = _live(
        source="sensor:camera", age_ms=0, is_stale=False, binding_current=True, scope_id="site-a",
        body_snapshot_hash="revision-old", raw={"private": 17}, password="private", authorization_granted=True,
    )
    facts = Facts()
    direct = build_retrieval_facade().compare_body_history(
        facts, trusted_scope_id="site-a", body_id="limo-a", action_id="navigation-1",
        evidence_domain="FIXTURE", live_body_state=live,
    )
    routed = _retrieve(_query(compare_current_body=True), facts, current_body=lambda: live)
    live.update(scope_id="different", source="private")
    assert direct["current_body_state"] == routed["current_body"]
    assert "private" not in json.dumps([direct, routed])
    assert direct["current_body_state"]["observation_comparable"] is True
    assert "authorization_granted" not in direct["current_body_state"]
    assert direct["compatibility"] == routed["hits"][0]["compatibility"] == "MATCH"


def test_oversized_episode_page_cannot_hide_conflicting_last_row():
    facts = Facts()
    changed = receipt_fact(
        "site-a", "a" * 64, 2, "2026-12-01T12:00:00+00:00",
        dict(facts.receipt["receipt"], body_snapshot_hash="later-conflict"),
    )
    facts.search_receipt_facts = lambda *a, **kw: [facts.receipt, changed]
    report = _retrieve(_query(action_id=None, episode_search={"candidate_limit": 1}), facts)
    assert report["status"] == "ABSTAIN"
    assert not report["hits"]
    assert report["omissions"] == {"task-episodic": "CANDIDATE_WINDOW_LIMIT"}
