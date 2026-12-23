"""No model, benchmark corpus or optional BM25 dependency required."""

import pytest

from benchmarks.memory.longmemeval import evaluate, metrics


def test_session_keys_and_markers_cannot_reach_the_ranker():
    entry = {
        "question_id": "example",
        "question_type": "multi-session",
        "question": "where",
        "answer": "hidden",
        "answer_session_ids": ["answer_a"],
        "haystack_session_ids": ["answer_a", "answer_b", "answer_c"],
        "haystack_sessions": [
            [{"role": "user", "content": "one", "has_answer": True}],
            [
                {"role": "assistant", "content": "hidden", "has_answer": True},
                {"role": "user", "content": "two", "has_answer": False},
            ],
            [{"role": "user", "content": "three", "has_answer": True}],
        ],
    }

    def rank(question, docs):
        assert question == "where"
        assert docs == ["one", "two", "three"]
        return [0, 1, 2]

    row = evaluate(entry, {"test": rank, "invalid": lambda *_: [0, 0]})
    scores = row["arms"]["test"]["scores"]
    assert scores["any@1"] == 1 and scores["all@1"] == 0 and scores["all@3"] == 1
    assert row["arms"]["invalid"]["scores"]["any@5"] == 0
    assert row["arms"]["invalid"]["error"] == "ValueError"
    entry["question_id"] = "example_abs"
    assert evaluate(entry, {"test": rank})["excluded"] == "abstention"
    entry["question_id"] = "example"
    for session in entry["haystack_sessions"]:
        for turn in session:
            if turn["role"] == "user":
                turn["has_answer"] = False
    assert evaluate(entry, {"test": rank})["excluded"] == "no_user_target"


def test_session_metrics_match_upstream_rank_discounts():
    result = metrics([2, 0, 1], ["answer_a", "answer_b", "distractor"])
    assert result["ndcg@3"] == pytest.approx((1 + 1 / 1.584962500721156) / 2)
    assert result["all@3"] == 1
    with pytest.raises(ValueError):
        metrics([-1], ["answer_a"])
