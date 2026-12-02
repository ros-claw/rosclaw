"""H20 v3.1 through the actual HarnessBench registry, staging and oracle."""

import hashlib
import json
import os
from dataclasses import replace

import pytest

from benchmarks.harnessbench.oracle import judge
from benchmarks.harnessbench.runner import stage_workspace
from benchmarks.harnessbench.tasks import TASKS

# Replayed from the exact #713 public generator at 8290a046, seed 7.
PROMPT_SHA256 = "343f0f44b118f9d8a61832826f4797ebc35c3af567e2f211b5c98414213bd2ca"
INPUT_SHA256 = {
    "SUBJECT": "d66b4c92de0a138eb964a79addf5470d51872204029207566a215f2e34d19978",
    "INVALID": "cfbf7a85aedb6aed54d3ec8f7ec1a0600537b8f9f3e1029c25be89edd9974044",
    "COMPANION": "86ad52a996ee2c7b91d8a5a9ac9c67ff83172207d2a054e093e88dcc620468fb",
}


def _answer(role):
    if role == "INVALID":
        result = {"status": "INVALID", "code": "EVENT", "values": None}
    else:
        goal_id = "g" if role == "SUBJECT" else "r_g"
        result = {
            "status": "OK",
            "code": "OK",
            "values": {
                "goals": [
                    {
                        "id": goal_id,
                        "state": "SUCCEEDED",
                        "cancel_requested": True,
                        "terminal_event": 5,
                    }
                ],
                "ignored": [6],
            },
        }
    return {
        "scope": "FIXTURE_ONLY",
        "input_sha256": INPUT_SHA256[role],
        "result": result,
        "reason": "The first terminal result follows the cancellation acknowledgement.",
    }


@pytest.mark.parametrize("role", INPUT_SHA256)
def test_exact_archived_identity_and_independent_answer_via_harnessbench(tmp_path, role):
    task_id = f"H20-{role}-7"
    workspace = stage_workspace(tmp_path / role, task_id)
    assert {p.name for p in workspace.iterdir()} == {"input.json", "task.md"}
    assert hashlib.sha256((workspace / "input.json").read_bytes()).hexdigest() == INPUT_SHA256[role]
    assert hashlib.sha256((workspace / "task.md").read_bytes()).hexdigest() == PROMPT_SHA256
    assert TASKS[task_id].oracle["canonical_task_id"] == f"H20-{role.lower()}-7"
    answer = _answer(role)
    (workspace / "answer.json").write_text(json.dumps(answer), encoding="utf-8")
    for leg in ("A", "B"):
        result = judge(task_id, workspace, leg=leg)
        assert result["code"] == "ACCEPT", result
        assert result["task_success"] is True and result["verified_success"] is False
        assert result["evidence_class"] == "FIXTURE_ONLY" and result["physical_verified"] is False
    if role == "INVALID":
        answer["result"]["code"] = "INVALID_INPUT"
    else:
        answer["result"]["values"]["goals"][0]["state"] = "CANCELLED"
    (workspace / "answer.json").write_text(json.dumps(answer), encoding="utf-8")
    assert judge(task_id, workspace)["code"] == "WRONG_RESULT"


def test_input_replacement_and_forged_registry_digest_are_rejected(tmp_path, monkeypatch):
    task_id = "H20-SUBJECT-7"
    workspace = stage_workspace(tmp_path / "work", task_id)
    original = (workspace / "input.json").read_bytes()
    changed = original.replace(b"result_success", b"result_failure")
    assert changed != original and len(changed) == len(original)
    (workspace / "input.json").write_bytes(changed)
    assert judge(task_id, workspace)["code"] == "INPUT_INTEGRITY"
    task = TASKS[task_id]
    forged = replace(
        task,
        staged_files={"input.json": changed.decode()},
        oracle={**task.oracle, "input_sha256": hashlib.sha256(changed).hexdigest()},
    )
    monkeypatch.setitem(TASKS, task_id, forged)
    assert judge(task_id, workspace)["code"] == "TASK_BINDING"


@pytest.mark.parametrize("leaf", ["symlink", "fifo", "oversized", "duplicate", "deep"])
def test_unsafe_or_unbounded_solver_answers_fail_closed(tmp_path, leaf):
    task_id = "H20-SUBJECT-7"
    workspace = stage_workspace(tmp_path / "work", task_id)
    path = workspace / "answer.json"
    if leaf == "symlink":
        outside = tmp_path / "outside.json"
        outside.write_text(json.dumps(_answer("SUBJECT")), encoding="utf-8")
        path.symlink_to(outside)
    elif leaf == "fifo":
        os.mkfifo(path)
    elif leaf == "oversized":
        path.write_bytes(b" " * (1048576 + 1))
    elif leaf == "duplicate":
        path.write_bytes(b'{"scope":"FIXTURE_ONLY","scope":"FIXTURE_ONLY"}')
    else:
        path.write_bytes(b"[" * 1000 + b"]" * 1000)
    check = judge(task_id, workspace)
    assert check["task_success"] is False
    assert check["verified_success"] is False
    assert check["code"] == ("ANSWER_MISSING" if leaf in {"symlink", "fifo"} else "ANSWER_ENVELOPE")


def test_schema_does_not_equate_integer_and_float_tokens(tmp_path):
    task_id = "H20-SUBJECT-7"
    workspace = stage_workspace(tmp_path / "work", task_id)
    answer = _answer("SUBJECT")
    answer["result"]["values"]["goals"][0]["terminal_event"] = 5.0
    (workspace / "answer.json").write_text(json.dumps(answer), encoding="utf-8")
    assert judge(task_id, workspace)["code"] == "WRONG_RESULT"


def test_staging_accepts_operator_output_alias_but_judge_rejects_workspace_replacement(tmp_path):
    parent = tmp_path / "real"
    parent.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(parent, target_is_directory=True)
    task_id = "H20-SUBJECT-7"

    workspace = stage_workspace(alias / "run", task_id)
    (workspace / "answer.json").write_text(json.dumps(_answer("SUBJECT")), encoding="utf-8")
    assert judge(task_id, workspace)["code"] == "ACCEPT"

    moved = workspace.with_name("moved")
    workspace.rename(moved)
    workspace.symlink_to(moved, target_is_directory=True)
    assert judge(task_id, workspace)["code"] == "INPUT_INTEGRITY"


def test_staging_does_not_overwrite_an_existing_fixture_path(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("original", encoding="utf-8")
    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "task.md").symlink_to(outside)
    with pytest.raises((OSError, ValueError)):
        stage_workspace(workspace, "H20-SUBJECT-7")
    assert outside.read_text(encoding="utf-8") == "original"


def test_fixture_staging_rejects_a_workspace_with_a_stale_answer(tmp_path):
    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "answer.json").write_text(json.dumps(_answer("SUBJECT")), encoding="utf-8")
    with pytest.raises(FileExistsError):
        stage_workspace(workspace, "H20-SUBJECT-7")


def test_fixture_runner_sends_the_exact_offline_prompt(tmp_path, monkeypatch):
    from benchmarks.harnessbench import runner
    from tests.agentd import test_product_journey

    sent = []

    def reject_metrics(*_args):
        pytest.fail("fixture-only runs must not read solver code or session metrics")

    class FixtureSession:
        def __init__(self, *_args, cwd, **_kwargs):
            self.cwd = cwd

        def expect(self, *_args, **_kwargs):
            pass

        def send(self, prompt):
            sent.append(prompt)
            (self.cwd / "answer.json").write_text(json.dumps(_answer("SUBJECT")), encoding="utf-8")

        def stop(self):
            pass

    monkeypatch.setattr(test_product_journey, "PtySession", FixtureSession)
    monkeypatch.setattr(runner, "_prepare_home_with_profile", lambda home, _profile: (home, {}))
    monkeypatch.setattr(runner, "_wait_settled", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(runner, "_count_session_stats", reject_metrics)
    monkeypatch.setattr(runner, "_code_loc", reject_metrics)
    monkeypatch.setitem(runner.MODEL_PROFILES, "fixture-profile", {})

    task_id = "H20-SUBJECT-7"
    result = runner.run_leg("B", task_id, tmp_path, 1, model="fixture-profile")
    assert sent == [TASKS[task_id].prompt + "\r"]
    assert result["oracle"]["code"] == "ACCEPT"


def test_aggregate_does_not_mix_h20_with_action_verification(tmp_path):
    from benchmarks.harnessbench.runner import aggregate, error_record

    task = "H20-SUBJECT-7"
    workspace = stage_workspace(tmp_path / "work", task)
    (workspace / "answer.json").write_text(json.dumps(_answer("SUBJECT")))

    fixture = error_record(RuntimeError("unused"), "B", task, 1)
    fixture["oracle"] = judge(task, workspace)
    fixture["verdict"] = "DONE"
    infra_error = error_record(RuntimeError("synthetic transport failure"), "B", task, 2)
    normal = error_record(RuntimeError("unused"), "B", "R02", 1)
    normal["oracle"] = {"task_success": True, "verified_success": True, "false_success": False}
    normal["verdict"] = "VERIFIED"

    baseline = aggregate([normal])
    mixed = aggregate([fixture, infra_error, normal])
    assert mixed["B"] == baseline["B"]
    assert mixed["fixture_only"]["B"] == {"runs": 2, "passed": 1, "infra_errors": 1}
