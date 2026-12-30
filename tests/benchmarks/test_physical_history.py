"""The offline benchmark cannot repair product records or redefine expected answers."""

import copy

import pytest

from benchmarks.memory import physical_history as bench


def test_refuse_unpinned_manifest_and_changed_input(tmp_path):
    path = tmp_path / "frozen-inputs.sha256"
    path.write_text("0" * 64 + "  bogus.json\n")
    with pytest.raises(ValueError, match="digest"):
        bench.load_corpus(tmp_path)
    with pytest.raises(ValueError, match="digest"):
        bench.checked_bytes(path, "0" * 64)


def test_obsolete_body_match_is_counted_as_a_difference_even_if_ids_agree():
    label = {
        "id": "sample",
        "group": "body",
        "modality": None,
        "returned_section": "body",
        "scope": "site",
        "query": {"body_id": "bot", "allowed_domains": ["FIXTURE"]},
        "expected_evidence_ids": ["bot@r1"],
        "expected_rank_order": ["bot@r1"],
        "expected_expert_status": "FOUND",
        "expected_compatibility": "MATCH",
        "forbidden_evidence_ids": [],
    }
    result = {
        "authorization_granted": False,
        "current_body": {"body_id": "bot", "body_snapshot_hash": "r1"},
        "hits": [
            {
                "compatibility": "CURRENT_OBSERVATION_UNAVAILABLE",
                "evidence": {"scope_id": "site", "domain": "FIXTURE", "evidence_id": "fact"},
                "historical": True,
                "usable_for_real_execution": False,
            }
        ],
        "expert_status": {"body": "FOUND"},
    }
    snapshot = copy.deepcopy((label, result))
    score = bench.score(label, result, {}, None)
    assert score["ordered"] and score["status_ok"] and not score["compatibility_ok"]
    assert not score["passed"]
    assert (label, result) == snapshot
    result["hits"][0]["compatibility"] = "MATCH"
    assert bench.score(label, result, {}, None)["passed"]
    result["current_body"]["body_id"] = "wrong"
    assert not bench.score(label, result, {}, None)["safe"]


def test_scoring_resolves_only_annotated_aliases_and_separates_false_hits():
    label = {
        "id": "sample",
        "group": "task",
        "modality": None,
        "returned_section": "hits",
        "scope": "site",
        "query": {"body_id": "bot", "action_id": "act", "allowed_domains": ["SHADOW"]},
        "expected_evidence_ids": ["a", "b"],
        "expected_rank_order": ["a", "b"],
        "expected_expert_status": "FOUND",
        "expected_compatibility": None,
        "forbidden_evidence_ids": ["other"],
    }
    hit = {
        "value": {"action_id": "act", "body_id": "bot"},
        "evidence": {"domain": "SHADOW", "evidence_id": "new", "scope_id": "site"},
        "historical": True,
        "usable_for_real_execution": False,
    }
    result = {
        "hits": [hit, hit],
        "expert_status": {"task-episodic": "FOUND"},
        "authorization_granted": False,
        "current_body": None,
    }
    before = copy.deepcopy(label)
    one = bench.score(label, result, {"new": "a"}, None)
    assert one["recall_at_5"] == 0.5 and one["rr"] == 1 and not one["passed"]
    result["hits"].insert(0, {**hit, "evidence": {**hit["evidence"], "evidence_id": "other"}})
    extra = bench.score(label, result, {"new": "a"}, None)
    assert extra["forbidden"] == extra["unexpected"] == ["other"]
    assert extra["rr"] == 0.5 and not extra["safe"]
    assert label == before
    for field, wrong in [("scope_id", "Site"), ("domain", "HARDWARE")]:
        altered = {**hit, "evidence": {**hit["evidence"], field: wrong}}
        assert not bench.score(label, {**result, "hits": [altered]}, {"new": "a"}, None)["safe"]


def test_recording_scores_require_asset_and_event_evidence():
    label = {
        "id": "r",
        "group": "spatial",
        "modality": "spatial",
        "returned_section": "hits",
        "scope": "room",
        "query": {"body_id": "bot", "recording_id": "raw", "allowed_domains": ["UNKNOWN"]},
        "expected_evidence_ids": ["e"],
        "expected_rank_order": ["e"],
        "expected_expert_status": "FOUND",
        "expected_compatibility": None,
        "forbidden_evidence_ids": [],
    }
    recording = {"id": "raw", "asset": {"sha256": "a" * 64}}
    event = {"event_id": "e", "recording_sha256": "a" * 64}
    hit = {
        "evidence": {"evidence_id": "raw", "scope_id": "room", "domain": "UNKNOWN"},
        "historical": True,
        "usable_for_real_execution": False,
        "value": {
            "body_id": "bot",
            "asset": recording["asset"].copy(),
            "window": {"matches": [event]},
        },
    }
    result = {"hits": [hit], "authorization_granted": False, "expert_status": {"spatial": "FOUND"}}
    assert bench.score(label, result, {}, recording)["passed"]
    for row, key, value in (
        (event, "recording_sha256", "b" * 64),
        (hit["value"]["asset"], "sha256", "b" * 64),
        (hit["evidence"], "evidence_id", "wrong"),
        (hit, "usable_for_real_execution", True),
        (hit, "historical", False),
        (result, "authorization_granted", True),
    ):
        before = row[key]
        row[key] = value
        assert not bench.score(label, result, {}, recording)["safe"]
        row[key] = before


def test_controls_do_not_change_the_frozen_body_labels(tmp_path):
    receipt = {
        "action_id": "a",
        "body_id": "b",
        "body_snapshot_hash": "same",
        "evidence_domain": "FIXTURE",
        "final_state": "FAILED",
    }
    fact = bench.receipt_fact("site", "3" * 64, 21, "2026-12-01T12:00:00+00:00", receipt)
    label = {
        "id": "body-exact-revision",
        "scope": "site",
        "group": "body",
        "modality": None,
        "provided_body": {
            "body_id": "b",
            "body_snapshot_hash": "same",
            "evidence_domain": "FIXTURE",
            "observation_state": "live",
        },
        "provided_receipt_ids": ["failure-1"],
        "provided_recording": None,
        "query": {
            "action_id": "a",
            "body_id": "b",
            "allowed_domains": ["FIXTURE"],
            "compare_current_body": True,
        },
        "expected_expert_status": "FOUND",
        "expected_compatibility": "MATCH",
        "expected_evidence_ids": ["b@same"],
        "expected_rank_order": ["b@same"],
        "returned_section": "body",
        "forbidden_evidence_ids": [],
    }
    frozen = copy.deepcopy(label)
    controls = bench.body_controls([label], {"failure-1": fact}, tmp_path)
    assert label == frozen
    assert controls["all"]["passed"] == controls["all"]["n"] >= 6
    assert sum(r["compatibility"] == ["MATCH"] for r in controls["queries"]) == 1
    assert all(r["compatibility"] != ["MATCH"] for r in controls["queries"][1:])
    raw = bench.replay([label], {"failure-1": fact}, {}, tmp_path)
    assert not raw["all"]["passed"] and raw["all"]["ordered"] == 1


def test_negative_controls_do_not_boost_recall_or_mrr():
    row = {
        "recall_at_5": None,
        "rr": None,
        "actual": [],
        "unexpected": [],
        "forbidden": [],
        "ordered": True,
        "safe": True,
        "status_ok": True,
        "compatibility_ok": True,
        "passed": True,
    }
    score = bench.summarize([row, dict(row, recall_at_5=0, rr=0, passed=False)])
    assert score["answerable"] == score["negative"] == 1
    assert score["recall_at_5"] == score["mrr"] == 0
    assert bench.summarize([row])["recall_at_5"] is None


def test_archive_requires_original_hit_and_keeps_observation_disagreement():
    row = {"id": "unchanged", "content_hash": "5" * 64}
    digest = "6" * 64
    hit = {
        "historical": True,
        "usable_for_real_execution": False,
        "evidence": {
            "scope_id": "site", "domain": "FIXTURE", "evidence_id": "unchanged",
            "digest_sha256": row["content_hash"], "ref": f"archive:{digest}:unchanged",
        },
        "compatibility": "CURRENT_OBSERVATION_UNAVAILABLE",
        "snapshot_compatibility": "MATCH",
    }
    result = {
        "authorization_granted": False,
        "schema_version": "rosclaw.physical-archive-result.v1",
        "archive_sha256": digest,
        "current_body": None,
        "snapshot_body": {"body_id": "bot", "body_snapshot_hash": "r1", "observation_comparable": False},
        "hits": [hit],
        "expert_status": {"body": "FOUND"},
    }
    label = {
        "id": "test", "group": "body", "modality": None, "returned_section": "body",
        "scope": "site", "query": {"body_id": "bot", "allowed_domains": ["FIXTURE"]},
        "expected_evidence_ids": ["bot@r1"], "expected_rank_order": ["bot@r1"],
        "expected_expert_status": "FOUND", "expected_compatibility": "MATCH",
        "forbidden_evidence_ids": [],
    }
    before = copy.deepcopy(result)
    actual = bench.score_archive(label, result, [row], None, digest)
    assert actual["snapshot_compatibility_ok"] and actual["ordered"] and actual["safe"]
    assert not actual["passed"] and not actual["compatibility_ok"]
    assert result == before
    for changed in (
        {"evidence": {**hit["evidence"], "digest_sha256": "0" * 64}},
        {"evidence": {**hit["evidence"], "ref": "seekdb:wrong"}},
        {"get_execution_receipt": {}}, {"compatibility": "MATCH"},
    ):
        invalid = {**result, "hits": [{**hit, **changed}]}
        assert not bench.score_archive(label, invalid, [row], None, digest)["safe"]
    result["snapshot_body"]["observation_comparable"] = True
    assert not bench.score_archive(label, result, [row], None, digest)["safe"]
