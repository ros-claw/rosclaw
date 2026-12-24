import pytest

from benchmarks.memory.distinct_sessions import evaluate


def test_turn_retrieval_counts_unique_sessions_and_hides_ids():
    entry = {
        "question_id": "q",
        "question_type": "multi-session",
        "question": "where",
        "answer_session_ids": ["b", "c"],
        "haystack_session_ids": ["a", "b", "c"],
        "haystack_sessions": [
            [{"role": "user", "content": "one"}] * 4,
            [{"role": "assistant", "content": "two", "has_answer": True}],
            [{"role": "user", "content": "three"}],
        ],
    }

    def rank(text, docs, *, limit):
        assert text == "where" and limit == 100
        assert docs == ["user: one"] * 4 + ["assistant: two", "user: three"]
        return [0, 1, 2, 3, 4]

    scores = evaluate(entry, "turn", rank)["scores"]
    assert scores["recall@1"] == 0
    assert scores["recall@3"] == 1
    assert scores["coverage@3"] == 0.5
    with pytest.raises(ValueError):
        evaluate(entry, "session", lambda *a, **kw: [-1])
    entry["question_id"] = "q_abs"
    assert not evaluate(entry, "turn", rank)["scores"]


def test_fusion_counts_one_vote_per_session_and_checks_alignment():
    from benchmarks.memory.fuse_sessions import fuse

    entry = {
        "question_id": "q",
        "haystack_session_ids": ["a", "b", "a", "c"],
        "haystack_sessions": [[{}, {}], [{}], [{}], [{}]],
    }
    sessions = {"id": "q", "mode": "session", "ranking": [1, 2, 0, 3]}
    turns = {"id": "q", "mode": "turn", "ranking": [0, 1, 3, 2, 4]}
    assert fuse(entry, sessions, turns) == [1, 0, 3]
    for invalid in ({"id": "other"}, {"mode": "session"}, {"ranking": [-1]}, {"ranking": [1, 1]}):
        with pytest.raises(ValueError):
            fuse(entry, sessions, {**turns, **invalid})
