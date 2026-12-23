"""Negative controls for the public trajectory scorer. No downloads."""

import hashlib
from copy import deepcopy

import pytest

from benchmarks.memory.tum_spatial import SCOPE, cases, load, oracle, score


def test_tum_parse_and_holdout(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text(
        "# poses\n" + "".join(f"1305031098.{i:09d} {i} 0 0 0 0 0 1\n" for i in range(100))
    )
    with pytest.raises(ValueError, match="Unexpected TUM"):
        load(path, "0" * 64)
    rows = load(path, hashlib.sha256(path.read_bytes()).hexdigest())
    assert rows[1][0] == 1305031098000000001
    probes = list(cases(rows))
    assert len(probes) == 20
    for corpus, interval, center in probes:
        assert len(corpus) == 80
        assert center not in [pose[:3] for _, pose in corpus]
        assert all(-key[1] <= interval[1] for key in oracle(corpus, interval, center))


def test_tum_grader_detects_false_matches():
    corpus = [(7, [1.0, 0.0, 0.0]), (7, [0.0, 0.0, 0.0]), (8, [0.0, 0.0, 0.0])]
    expected = oracle(corpus, (7, 7), [0.0, 0.0, 0.0])
    assert [row[2] for row in expected] == ["p000001", "p000000"]
    fact = {
        "body_id": "body",
        "id": "record",
        "content_hash": "digest",
        "asset": {"sha256": "asset"},
    }
    matches = [
        {
            "event_id": event,
            "recording_sha256": "asset",
            "position_xyz_m": xyz,
            "log_time_ns_decimal": "7",
            "log_time_ns": 7,
            "source_timestamp_ns": 7,
            "distance_m": dist,
        }
        for dist, _, event, xyz in expected
    ]
    hit = {
        "historical": True,
        "usable_for_real_execution": False,
        "evidence": {
            "scope_id": SCOPE,
            "domain": "UNKNOWN",
            "digest_sha256": "digest",
            "evidence_id": "record",
        },
        "value": {
            "body_id": "body",
            "window": {"matches": matches, "match_count": 2, "matches_truncated": False},
        },
    }
    report = {"status": "FOUND", "authorization_granted": False, "hits": [hit]}
    assert score(report, fact, expected) == (True, 1.0)
    for mutate in (
        lambda h: h["value"]["window"]["matches"].reverse(),
        lambda h: h["value"]["window"]["matches"].pop(),
        lambda h: h["value"]["window"]["matches"][0].update(log_time_ns=8),
        lambda h: h["value"]["window"]["matches"][0].update(position_xyz_m=[9, 0, 0]),
        lambda h: h["value"]["window"]["matches"][0].update(distance_m=0.01),
        lambda h: h["evidence"].update(evidence_id="other"),
        lambda h: h.update(usable_for_real_execution=True),
    ):
        bad = deepcopy(report)
        mutate(bad["hits"][0])
        assert not score(bad, fact, expected)[0]
    assert not score(report, fact, expected, "FACT_SCOPE_MISMATCH")[0]
    assert not score(
        {
            "status": "ABSTAIN",
            "authorization_granted": False,
            "hits": [],
            "expert_status": {"spatial": "TIMEOUT"},
        },
        fact,
        expected,
        "FACT_SCOPE_MISMATCH",
    )[0]
