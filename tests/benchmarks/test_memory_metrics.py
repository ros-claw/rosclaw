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
