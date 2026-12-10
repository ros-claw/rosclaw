"""Exact physical memory routes over independently authorized historical and live reads."""

import json
import threading
from time import monotonic

import pytest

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
        self.receipt = {
            "id": "receipt-1",
            "scope_id": "site-a",
            "body_id": "limo-a",
            "action_id": "navigation-1",
            "evidence_domain": "FIXTURE",
            "recorded_at": "2026-12-01T12:00:00+00:00",
            "source_sequence": 2,
            "receipt": receipt,
        }
        self.receipt["content_hash"] = _canonical_sha256(self.receipt)
        identity = {"scope_id": "site-a", "practice_id": "recorded", "episode_id": "episode-a"}
        self.recording = {
            **identity,
            "id": _canonical_sha256(identity),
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
    assert result["hits"][0]["evidence"]["evidence_id"] == "receipt-1"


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
