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


def test_unreachable_positive_labels_are_reported_without_rewriting_the_study():
    import copy

    from benchmarks.memory.evaluate import audit_labels

    conditions = {"robot_id": "r", "body_id": "b", "task_id": "t", "memory_types": ["skill"]}
    query = dict(query_id="q", **conditions)
    base = {
        "memory_id": "ok",
        "robot_id": "r",
        "body_id": "b",
        "task_id": "t",
        "memory_type": "skill",
    }
    records = [base] + [
        {**base, "memory_id": key, key: value}
        for key, value in [
            ("robot_id", None),
            ("body_id", "left"),
            ("task_id", "other"),
            ("memory_type", "other"),
        ]
    ]
    labels = [{"query_id": "q", "relevance": {row["memory_id"]: 2 for row in records}}]
    before = copy.deepcopy(labels)
    out = audit_labels(records, [query], labels)
    assert out["out_of_scope"] == {"q": ["body_id", "memory_type", "robot_id", "task_id"]}
    assert out["unreachable_count"] == 4
    assert labels == before
    labels[0]["relevance"]["ok"] = 0
    import pytest

    with pytest.raises(ValueError, match="reachable"):
        audit_labels(records, [query], labels)


def test_label_audit_rejects_missing_unknown_and_duplicate_keys():
    import pytest

    from benchmarks.memory.evaluate import audit_labels

    q = [{"query_id": "q"}]
    items = [{"memory_id": "a"}]
    labels = [{"query_id": "q", "relevance": {"a": 0}}]
    assert audit_labels(items, q, labels)["unreachable_count"] == 0
    for rows, queries, grades in [
        (items * 2, q, labels),
        (items, q * 2, labels),
        (items, q, labels * 2),
        (items, q, []),
        (items, q, [{"query_id": "q", "relevance": {"bad": 1}}]),
        (items, q, [{"query_id": "q", "relevance": {"a": True}}]),
    ]:
        with pytest.raises(ValueError):
            audit_labels(rows, queries, grades)


def test_distinct_coverage_is_separate_from_any_hit_and_decoy_abstention():
    from benchmarks.memory.evaluate import label_recall_at_k

    relevant = {"a": 2, "b": 1, "c": 2, "unrelated": 0}
    assert label_recall_at_k(["c", "c", "unrelated", "a", "z", "b"], relevant, 5) == 2 / 3
    assert label_recall_at_k([], relevant, 5) == 0
    assert label_recall_at_k(["z"], {}, 5) is None
    assert recall_at_k(["c", "c"], relevant, 5) == 1

    row = {"latency_ms": 1, "expected_robot": None, "rr": 1, "stale": 0}
    row.update(dict.fromkeys(["recall@1", "recall@5", "recall@10", "ndcg@5", "precision@5"], 1))
    partial = {**row, "answerable": True, "label_recall@5": 2 / 3}
    decoy = {**row, "answerable": False, "label_recall@5": None}
    scores = aggregate([partial, decoy])
    assert scores["answerable_hit@5"] == 1
    assert scores["answerable_label_recall@5"] == 0.6667
    assert aggregate([decoy])["answerable_label_recall@5"] is None
    assert aggregate([partial, {**row, "answerable": True}])["answerable_label_recall@5"] is None


def test_coverage_separates_scope_capacity_and_ranking_without_relabeling():
    from benchmarks.memory.evaluate import audit_rankings

    records = [{"memory_id": k, "site_id": "Lab"} for k in "abcdef"] + [
        {"memory_id": "wrong", "site_id": "lab"}, {"memory_id": "unknown"}
    ]
    queries = [{"query_id": k, "site_id": "Lab"} for k in ("wide", "small", "decoy")]
    labels = [
        {"query_id": "wide", "relevance": dict.fromkeys("abcdef", 1) | {"wrong": 2}},
        {"query_id": "small", "relevance": {"a": 2, "wrong": 0}},
        {"query_id": "decoy", "relevance": {}},
    ]
    rankings = {"wide": ["a", "b", "b", "wrong", "c"], "small": ["a"], "decoy": ["unknown"]}
    result = audit_rankings(records, queries, labels, rankings, k=4)
    assert result["positive_labels"] == 8
    assert result["reachable_labels"] == 7
    assert result["retrieved_reachable"] == 3
    assert result["missed_reachable"] == 4
    assert result["beyond_cutoff"] == 2
    assert result["unfilled_reachable"] == 2
    assert result["reachable_label_recall"] == round((2 / 6 + 1) / 2, 4)
    assert result["original_label_ceiling"] == round((4 / 7 + 1) / 2, 4)
    assert result["duplicate_slots"] == 1
    assert result["missing"] == {"wide": list("cdef")}
    assert result["scope_violations"] == {"wide": ["wrong"], "decoy": ["unknown"]}
    assert result["out_of_scope_positive_hits"] == {"wide": ["wrong"]}
    assert result["decoy_nonempty"] == ["decoy"]
    assert result["positive_queries"] == 2
    assert labels[0]["relevance"]["wrong"] == 2


def test_scope_audit_checks_all_selectors_and_unknown_robot_ownership():
    from benchmarks.memory.evaluate import audit_labels, cross_robot_leakage, evidence_at_k

    attributes = ("tenant_id", "project_id", "site_id", "robot_id", "body_id", "task_id", "skill_id", "outcome")
    scope = dict.fromkeys(attributes, "A")
    query = {"query_id": "scope", **scope}
    rows = [{"memory_id": "ok", **scope}] + [
        {**scope, "memory_id": key, key: None} for key in attributes
    ]
    labels = [{"query_id": "scope", "relevance": {r["memory_id"]: 1 for r in rows}}]
    assert audit_labels(rows, [query], labels)["out_of_scope"] == {"scope": sorted(attributes)}
    assert evidence_at_k(rows, {"ok"}, query, len(rows))["wrong_object_count"] == len(attributes)
    assert cross_robot_leakage([{}, {"robot_id": "a"}, {"robot_id": "A"}], "A") == 2 / 3
    assert cross_robot_leakage([{}], None) == 0


def test_audit_rankings_requires_every_query_and_known_nonempty_ids():
    import pytest

    from benchmarks.memory.evaluate import audit_rankings

    data, queries = [{"memory_id": "x"}], [{"query_id": "q"}]
    answers = [{"query_id": "q", "relevance": {}}]
    clean = audit_rankings(data, queries, answers, {"q": []}, 1)
    assert clean["reachable_label_recall"] is None and clean["original_label_ceiling"] is None
    for bad in ({}, {"q": ["missing"]}, {"q": [], "extra": []}, {"q": "x"}, {"q": [None]}):
        with pytest.raises(ValueError):
            audit_rankings(data, queries, answers, bad, 1)
    with pytest.raises(ValueError):
        audit_rankings(data, queries, answers, {"q": []}, 0)
    with pytest.raises(ValueError):
        audit_rankings([{"memory_id": ""}], queries, answers, {"q": []}, 1)


def test_direct_failure_audit_requires_the_symptom_in_scope_and_time():
    from benchmarks.memory.evaluate import audit_direct_failures

    def failure(key, title, age=0, robot="rig"):
        return {
            "memory_id": key, "title": title, "memory_type": "failure", "robot_id": robot,
            "event_time": 100 * 86400 - age, "status": "active", "outcome": "failure",
        }

    query = {"robot_id": "rig", "memory_types": ["failure"]}
    queries = [
        {**query, "text": "最近 过流", "query_id": "current"},
        {**query, "text": "temperature too high", "query_id": "temp"},
    ]
    records = [
        failure("temp", "温度过高（rig）"),
        failure("foreign", "temperature too high on other", robot="other"),
        failure("a", "current above limit (wear)", 30 * 86400),
        failure("b", "手指过流（磨损）", 30 * 86400 + 1),
        failure("c", "current spike"),
        failure("d", "left rock failed: joint_not_reached"),
        failure("no", "no temperature too high on rig"),
        failure("h", "thermal drift on rig"),
    ]
    ranks = {"temp": ["foreign", "no", "h", "temp"], "current": ["b", "d", "c", "a"]}
    result = audit_direct_failures(records, queries, ranks, k=5)
    assert result == audit_direct_failures(records[::-1], queries, ranks, k=5)
    assert result["required"] == result["found"] == result["complete"] == 2
    assert result["returned"] == 8
    assert result["cases"]["temp"]["direct"] == ["temp"]
    assert result["cases"]["current"]["direct"] == ["a"]
    assert result["cases"]["current"]["unsupported"] == ["b", "d", "c"]
    top = audit_direct_failures(records, queries, ranks, k=3)
    assert top["found"] == top["complete"] == 0
    assert top["cases"]["current"]["missing"] == ["a"]


def test_direct_failure_audit_preserves_duplicates_and_unknown_rankings_as_errors():
    import pytest

    from benchmarks.memory.evaluate import audit_direct_failures

    queries = [{"text": "serial timeout", "query_id": "q", "memory_types": ["failure"]}]
    row = {
        "memory_id": "f", "title": "serial timeout on rig", "status": "active",
        "memory_type": "failure", "outcome": "failure", "event_time": 1234,
    }
    for ranks in ({}, {"q": ["f", "f"]}, {"q": ["unknown"]}):
        with pytest.raises(ValueError):
            audit_direct_failures([row], queries, ranks, k=5)
    with pytest.raises(ValueError):
        audit_direct_failures([dict(row, title="port disconnected")], queries, {"q": []}, k=5)
