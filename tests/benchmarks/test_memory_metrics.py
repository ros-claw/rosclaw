from benchmarks.memory.evaluate import aggregate, recall_at_k


def test_decoy_requires_an_empty_result():
    assert recall_at_k(["unrelated"], {}, 5) == 0
    assert recall_at_k([], {}, 5) == 1
    assert recall_at_k(["noise"], {"noise": 0, "target": 2}, 5) == 0


def test_decoys_reported_separately():
    row = {"latency_ms": 1, "expected_robot": None, "rr": 0, "stale": 0}
    row.update(dict.fromkeys(["recall@1", "recall@5", "recall@10", "ndcg@5", "precision@5"], 0))
    positive = {**row, "answerable": True, "recall@5": 1}
    assert aggregate([positive])["decoy_empty_rate"] is None
    result = aggregate([positive, {**row, "answerable": False}])
    assert result["answerable_hit@5"] == 1
    assert result["decoy_empty_rate"] == 0
    assert result["recall@5"] == 0.5


def test_grade_zero_and_repeated_ids_do_not_earn_extra_credit():
    from benchmarks.memory.evaluate import ndcg_at_k, precision_at_k, reciprocal_rank

    labels = {"old": 0, "new": 2}
    assert reciprocal_rank(["old", "new"], labels) == 0.5
    assert precision_at_k(["old", "new", "new"], labels, 3) == 1 / 3
    assert ndcg_at_k(["new", "new"], labels, 2) == 1
    assert recall_at_k([], {"old": 0}, 5) == 1


def test_required_evidence_checks_every_id_and_scope():
    import pytest

    from benchmarks.memory.evaluate import evidence_at_k

    def item(key, **kwargs):
        return {"memory_id": key, "robot_id": "r", "body_id": "b", "task_id": "t", **kwargs}

    query = {"robot_id": "r", "body_id": "b", "task_id": "t"}
    ranked = [
        item("a", stale=True),
        item("b", body_id="other"),
        item("a"),
        item("a"),
        item("b", task_id=None),
        item("b"),
    ]
    result = evidence_at_k(ranked, {"a", "b"}, query, 5)
    assert result["all_required"] == 0
    assert result["coverage"] == 0.5
    assert result["first_valid_rank"] == 3
    assert result["wrong_object_count"] == 2
    assert result["stale_count"] == 1
    assert result["missing"] == ["b"]
    assert evidence_at_k(ranked, {"a", "b"}, query, 6)["all_required"] == 1
    assert evidence_at_k([], {"a"}, query, 5)["first_valid_rank"] is None
    with pytest.raises(ValueError):
        evidence_at_k([], set(), query, 5)
