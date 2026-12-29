"""Replay synthetic proposal traces without a model, daemon or device."""

import json

import pytest

from rosclaw.integrations.lerobot.practice_normalizer import (
    NormalizationError,
    normalize_practice_episode,
)
from rosclaw.integrations.lerobot.rollout.practice_bridge import finalize_rollout_practice_session
from rosclaw.integrations.lerobot.rollout.recorder import RolloutRecorder
from rosclaw.integrations.lerobot.rollout.state import RolloutStopReason
from rosclaw.practice.storage.catalog import PracticeCatalog
from rosclaw.practice.storage.events import read_session
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.practice.verifier import PracticeVerifier

RESULT = {"stop_reason": "completed", "hardware_actions_executed": 0, "metrics": {"proposals": 1}}
SCOPE = {
    "practice_id": "trial",
    "robot_id": "bot",
    "session_id": "session",
    "episode_id": "episode",
    "task_id": "stack",
    "policy_id": "local-policy",
    "body_id": "arm",
}


def trial(tmp_path, **kw):
    trace = tmp_path / "source.jsonl"
    recorder = RolloutRecorder(trace, **{**SCOPE, **kw})
    root = recorder.record_runtime_started({"policy": "local-policy"})
    recorder.record_session_created({"fixture": True}, parent_event_id=root)
    recorder.record_summary(RESULT)
    return trace


def test_import_preserves_recorded_identity_summary_and_original_bytes(tmp_path):
    trace = trial(tmp_path)
    layout = PracticeLayout(tmp_path / "data")
    pid = finalize_rollout_practice_session(trace, RESULT, data_root=layout.data_root)
    assert pid == "trial"
    assert layout.events_jsonl_path(pid).read_bytes() == trace.read_bytes()
    binding, rows = read_session(layout.session_dir(pid))
    assert all(binding[k] == v for k, v in SCOPE.items())
    assert rows[-1]["event_type"] == "episode.summary"
    assert rows[-1]["payload"]["event_count"] == len(rows) - 1
    with PracticeCatalog(layout.catalog_db_path, read_only=True) as catalog:
        assert catalog.count_events(pid) == len(rows)
        assert catalog.get_practice(pid)["session_id"] == "session"
    assert PracticeVerifier(layout.data_root).verify(pid).passed


@pytest.mark.parametrize("reason", list(RolloutStopReason))
def test_rollout_binds_headers_and_keeps_original_stop_reason(tmp_path, reason):
    trace = tmp_path / "trace"
    recorder = RolloutRecorder(trace, **SCOPE)
    recorder.record_runtime_started({})
    result = {**RESULT, "stop_reason": reason.value}
    if reason != RolloutStopReason.COMPLETED:
        recorder.record_failure(reason.value, "fixture fault")
    recorder.record_summary(result)
    layout = PracticeLayout(tmp_path / "db")
    pid = finalize_rollout_practice_session(trace, result, data_root=layout.data_root)
    with PracticeCatalog(layout.catalog_db_path, read_only=True) as catalog:
        artifacts = list(catalog.session_artifacts("session"))
        assert {e["artifact_id"] for e in artifacts} == {
            f"{pid}_{kind}" for kind in ("events_jsonl", "episode_json", "manifest", "timeline_jsonl")
        }
        session = catalog.get_session("session")
        assert session["artifact_count"] == len(artifacts)
        assert session["metadata_json"]["stop_reason"] == reason.value
        expected = "SUCCESS" if reason == RolloutStopReason.COMPLETED else "FAILED"
        assert catalog.get_practice(pid)["outcome"] == expected
    verified = PracticeVerifier(layout.data_root).verify(pid, strict=True)
    assert verified.passed, verified.issues
    events = list(layout.export_stream(pid).events())
    assert events[-1]["payload"]["outcome"] == reason.value
    assert layout.events_jsonl_path(pid).read_bytes() == trace.read_bytes()
    assert layout.read_manifest(pid)["end_time"] == events[-1]["timestamp_utc"]


@pytest.mark.parametrize("kind", ["manifest", "episode_json", "events_jsonl", "timeline_jsonl"])
def test_rollout_rejects_even_parseable_changes_after_import(tmp_path, kind):
    trace = trial(tmp_path)
    layout = PracticeLayout(tmp_path / "data")
    pid = finalize_rollout_practice_session(trace, RESULT, data_root=layout.data_root)
    path = getattr(layout, kind + "_path")(pid)
    path.write_bytes(path.read_bytes() + b" ")
    result = PracticeVerifier(layout.data_root).verify(pid)
    assert any(kind in e.message and "sha256" in e.message for e in result.issues)
    if kind != "timeline_jsonl":
        with pytest.raises(ValueError):
            list(layout.export_stream(pid).events())


@pytest.mark.parametrize(
    "fault",
    [
        *SCOPE,
        "duplicate",
        "wrong_parent",
        "wrong_sequence",
        "unknown_schema",
        "empty",
        "incomplete",
        "missing_event_id",
        "trailing",
        "wrong_hardware",
        "wrong_reason",
        "wrong_success",
        "wrong_count",
        "wrong_metrics",
        "split_summary",
        "explicit_practice",
        "result_practice",
        "result_task",
        "repeated_field",
        "non_finite",
    ],
)
def test_invalid_trace_never_writes_practice_or_catalog(tmp_path, fault):
    trace = trial(tmp_path)
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    result = RESULT.copy()
    pid = None
    summary = rows[-1]["payload"]
    if fault in SCOPE:
        rows[1][fault] = "foreign"
    elif fault == "duplicate":
        rows[1]["event_id"] = rows[0]["event_id"]
    elif fault == "wrong_parent":
        rows[1]["parent_event_id"] = "elsewhere"
    elif fault == "wrong_sequence":
        rows[-1]["sequence_id"] = 4
    elif fault == "unknown_schema":
        rows[0]["schema_version"] = "unknown"
    elif fault == "missing_event_id":
        del rows[0]["event_id"]
    elif fault == "empty":
        rows.clear()
    elif fault == "incomplete":
        rows.pop()
    elif fault == "trailing":
        rows.append({**rows[1], "sequence_id": 4, "event_id": "trailing"})
    elif fault == "wrong_hardware":
        summary["hardware_actions_executed"] = 1
    elif fault == "wrong_reason":
        result["stop_reason"] = "runtime_failure"
    elif fault == "wrong_success":
        summary["success"] = False
    elif fault == "wrong_count":
        summary["event_count"] = 1
    elif fault == "wrong_metrics":
        summary["metrics"] = {"proposals": 2}
    elif fault == "split_summary":
        rows[0]["event_type"] = "episode.summary"
    elif fault == "explicit_practice":
        pid = "other"
    elif fault == "result_practice":
        result["practice_id"] = "other"
    elif fault == "result_task":
        result["task_id"] = "other"
    content = "".join(json.dumps(row) + "\n" for row in rows)
    if fault == "repeated_field":
        content = (
            content.replace('{"schema_version":', '{"robot_id":"alias","schema_version":', 1)
            if '{"schema_version":' in content
            else content.replace('"robot_id":', '"robot_id":"alias","robot_id":', 1)
        )
    if fault == "non_finite":
        content = content.replace('"fixture": true', '"fixture": NaN')
    trace.write_text(content)
    root = tmp_path / "lab"
    with pytest.raises(ValueError):
        finalize_rollout_practice_session(trace, result, data_root=root, practice_id=pid)
    assert not root.exists()


def test_import_cannot_relabel_or_replace_an_earlier_recording(tmp_path):
    trace = trial(tmp_path)
    root = tmp_path / "lab"
    finalize_rollout_practice_session(trace, RESULT, data_root=root, practice_id="trial")
    layout = PracticeLayout(root)
    before = layout.events_jsonl_path("trial").read_bytes()
    trace.unlink()
    replacement = trial(tmp_path, task_id="second")
    with pytest.raises((ValueError, FileExistsError)):
        finalize_rollout_practice_session(replacement, RESULT, data_root=root, practice_id="trial")
    assert layout.events_jsonl_path("trial").read_bytes() == before
    assert read_session(layout.session_dir("trial"))[0]["task_id"] == "stack"


def test_second_recorder_cannot_append_to_preexisting_trace(tmp_path):
    trace = trial(tmp_path)
    before = trace.read_bytes()
    with pytest.raises(FileExistsError):
        RolloutRecorder(trace, robot_id="other").record_runtime_started({})
    assert trace.read_bytes() == before


def _proposal_trace(tmp_path):
    trace = tmp_path / "source"
    rec = RolloutRecorder(trace, **SCOPE)
    rec.record_session_created({"session_id": "worker"})
    for step in (0, 1):
        parent = rec.record_observation_validated(
            {"session_id": "worker", "features": {"observation.state": {"values": [step]}}},
            {"status": "ok"},
            frame_id=str(step),
        )
        rec.record_inference(
            {
                "proposal_id": f"proposal-{step}",
                "session_id": "worker",
                "step_index": step,
                "action": {"values": [step + 2]},
                "policy": {"path": "local-policy"},
            },
            0.1,
            parent_event_id=parent,
            frame_id=str(step),
        )
    rec.record_summary(RESULT)
    return trace, rec.read_trace()


@pytest.mark.parametrize(
    "fault", ["valid", "relocated", "action", "resealed", "raw", "manifest", "missing", "domain",
              "detached", "substitute", "robot", "task", "linked"]
)
def test_normalizer_checks_rollout_before_training(tmp_path, fault):
    import hashlib
    import shutil

    trace, _ = _proposal_trace(tmp_path)
    root = tmp_path / "data"
    pid = finalize_rollout_practice_session(trace, RESULT, data_root=root)
    if fault == "relocated":
        moved = tmp_path / "moved"
        root.rename(moved)
        root = moved
    layout = PracticeLayout(root)
    path = layout.frames_episode_path(pid)
    original = path.read_bytes()
    overrides = {}
    if fault in {"action", "resealed", "domain", "substitute"}:
        raw = json.loads(original)
        raw["frames"][0]["action"] = [99]
        if fault == "domain":
            raw["metadata"]["evidence_domain"] = "REAL"
        if fault == "substitute":
            raw["metadata"] = {}
        payload = json.dumps(raw).encode()
        path.write_bytes(payload)
        if fault == "resealed":
            with PracticeCatalog(layout.catalog_db_path) as catalog:
                artifact = catalog.get_artifact_v2(f"{pid}_frames_episode_json")
                artifact.update(sha256=hashlib.sha256(payload).hexdigest(), size_bytes=len(payload))
                artifact["metadata"] = artifact.pop("metadata_json")
                catalog.insert_artifact_v2(artifact)
    elif fault == "raw":
        raw_path = layout.events_jsonl_path(pid)
        raw_path.write_bytes(raw_path.read_bytes() + b" ")
    elif fault == "manifest":
        layout.manifest_path(pid).unlink()
    elif fault == "missing":
        layout.catalog_db_path.unlink()
    elif fault == "detached":
        path = shutil.copy(path, tmp_path / "orphan.json")
    elif fault == "linked":
        path.unlink()
        temp = tmp_path / "replaced.json"
        temp.write_bytes(original)
        path.symlink_to(temp)
    elif fault in {"robot", "task"}:
        overrides["robot_id" if fault == "robot" else "task"] = "other"
    if fault in {"valid", "relocated"}:
        episode = normalize_practice_episode(path)
        assert episode.episode_id == SCOPE["episode_id"]
        assert episode.metadata["evidence_domain"] == "FIXTURE"
        assert episode.frames[0].action == [2]
        return
    with pytest.raises(NormalizationError) as error:
        normalize_practice_episode(path, **overrides)
    assert error.value.code == "rollout_evidence_invalid"
    assert layout.catalog_db_path.exists() == (fault != "missing")


@pytest.mark.parametrize(
    "fault",
    [
        "positive",
        "frame",
        "alias_frame",
        "observation",
        "proposal",
        "policy",
        "action_id",
        "step",
        "wrong_parent",
        "double_action",
        "double_observation",
        "reused_proposal",
        "missing_frame",
        "session",
        "missing_task",
        "missing_policy",
        "wrong_time",
        "zero_timestamp",
        "bool_steps",
    ],
)
def test_observation_and_proposal_need_the_same_step_and_model(tmp_path, fault):
    trace, rows = _proposal_trace(tmp_path)
    obs, action = rows[3:5]
    proposal = action["payload"]["inference"]
    if fault == "frame":
        action["frame_id"] = "0"
    elif fault == "alias_frame":
        action["frame_id"] = "01"
    elif fault == "observation":
        obs["payload"]["snapshot"]["session_id"] = "other"
    elif fault == "proposal":
        proposal["session_id"] = "other"
    elif fault == "policy":
        proposal["policy"]["path"] = "other"
    elif fault == "action_id":
        action["action_id"] = "other"
    elif fault == "step":
        proposal["step_index"] = 0
    elif fault == "wrong_parent":
        action["parent_event_id"] = rows[1]["event_id"]
    elif fault == "double_action":
        rows[3] = {**rows[2], "event_id": "duplicate", "sequence_id": 4}
    elif fault == "double_observation":
        obs["frame_id"] = "0"
    elif fault == "reused_proposal":
        proposal["proposal_id"] = action["action_id"] = "proposal-0"
    elif fault == "missing_frame":
        action["frame_id"] = None
    elif fault == "session":
        rows[0]["payload"]["session_id"] = "elsewhere"
    elif fault == "missing_task":
        rows[0]["task_id"] = None
    elif fault == "missing_policy":
        rows[0]["policy_id"] = None
    elif fault == "wrong_time":
        action["timestamp_utc"] = obs["timestamp_utc"]
    elif fault == "zero_timestamp":
        action["source_timestamp_ns"] = 0
    elif fault == "bool_steps":
        proposal["step_index"] = True
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    root = tmp_path / "db"
    if fault == "positive":
        pid = finalize_rollout_practice_session(trace, RESULT, data_root=root)
        path = PracticeLayout(root).session_dir(pid)
        frames_file = path / "frames_episode.json"
        frames = json.loads(frames_file.read_bytes())["frames"]
        verifier = PracticeVerifier(root)
        assert verifier.verify(pid, strict=True).passed
        frames_file.write_bytes(frames_file.read_bytes() + b" ")
        changed = verifier.verify(pid)
        assert any("frames_episode_json" in e.message and "sha256" in e.message for e in changed.issues)
        assert [(f["observation"]["state"], f["action"]) for f in frames] == [
            ([0], [2]),
            ([1], [3]),
        ]
        for i, frame in enumerate(frames):
            assert frame["metadata"]["observation_event_id"] == rows[1 + 2 * i]["event_id"]
            assert frame["metadata"]["proposal_event_id"] == rows[2 + 2 * i]["event_id"]
            assert not frame["metadata"].get("executed")
    else:
        with pytest.raises(ValueError):
            finalize_rollout_practice_session(trace, RESULT, data_root=root)
        assert not root.exists()


def test_joint_import_never_exposes_completed_rows_on_event_collision(tmp_path):
    trace = trial(tmp_path)
    root = tmp_path / "db"
    first = finalize_rollout_practice_session(trace, RESULT, data_root=root)
    first_event = json.loads(trace.read_text().splitlines()[0])
    trace.unlink()
    second = trial(tmp_path, practice_id="trial-2", session_id="session-2", episode_id="episode-2")
    rows = [json.loads(line) for line in second.read_bytes().splitlines()]
    rows[-1]["event_id"] = first_event["event_id"]
    second.write_text("".join(json.dumps(row) + "\n" for row in rows))
    layout = PracticeLayout(root)
    with pytest.raises(ValueError):
        finalize_rollout_practice_session(trace, RESULT, data_root=root)
    with PracticeCatalog(layout.catalog_db_path, read_only=True) as cat:
        assert cat.get_practice("trial-2") is None
        assert cat.get_session("session-2") is None
        assert cat.get_episode("episode-2") is None
        assert cat.count_events("trial-2") == 0
        assert cat.count_events(first) == 3
    assert not layout.manifest_path("trial-2").exists()


@pytest.mark.parametrize(
    "fault", ["positive", "wrong_proposal", "missing_parent", "altered_state", "feedback_only"]
)
def test_synthetic_feedback_never_replaces_an_observation(tmp_path, fault):
    trace = tmp_path / "source"
    rec = RolloutRecorder(trace, **SCOPE)
    rec.record_session_created({"session_id": "worker"})
    obs = rec.record_observation_validated(
        {"session_id": "worker", "features": {"observation.state": {"values": [3]}}},
        {"status": "ok"},
        frame_id="0",
    )
    rec.record_inference(
        {
            "proposal_id": "proposal-0",
            "session_id": "worker",
            "step_index": 0,
            "action": {"values": [4]},
            "policy": {"path": "local-policy"},
        },
        0.1,
        parent_event_id=obs if fault != "missing_parent" else None,
        frame_id="0",
    )
    kind = "execution.feedback.verified" if fault == "feedback_only" else "execution.step.completed"
    rec._emit(
        "runtime",
        kind,
        {
            "proposal_id": "wrong" if fault == "wrong_proposal" else "proposal-0",
            "result": {"actual": [44]},
        },
        frame_id="0" if fault in {"altered_state", "feedback_only"} else None,
    )
    rec.record_summary(RESULT)
    root = tmp_path / "db"
    if fault in {"wrong_proposal", "missing_parent"}:
        with pytest.raises(ValueError):
            finalize_rollout_practice_session(trace, RESULT, data_root=root)
        assert not root.exists()
    else:
        pid = finalize_rollout_practice_session(trace, RESULT, data_root=root)
        doc = json.loads(
            (PracticeLayout(root).session_dir(pid) / "frames_episode.json").read_bytes()
        )
        frame = doc["frames"][0]
        assert frame["observation"]["state"] == [3.0]
        assert doc["metadata"]["evidence_domain"] == "FIXTURE"
        assert not frame["metadata"].get("executed")
        if fault == "feedback_only":
            assert not frame["metadata"].get("fixture_feedback")
        else:
            assert frame["metadata"]["fixture_feedback"]["actual"] == [44.0]


@pytest.mark.parametrize("fault", ["manifest", "episode", "before_commit", "last_artifact"])
def test_failed_offline_projection_leaves_no_committed_rows(tmp_path, monkeypatch, fault):
    trace = trial(tmp_path)
    root = tmp_path / "db"

    def fail(*args, **kw):
        raise OSError("injected failure")

    if fault == "last_artifact":
        insert = PracticeCatalog.insert_artifact_v2

        def after_manifest(self, record):
            insert(self, record)
            if record["artifact_type"] == "manifest":
                fail()

        monkeypatch.setattr(PracticeCatalog, "insert_artifact_v2", after_manifest)
    elif fault == "before_commit":
        monkeypatch.setattr(PracticeCatalog, "insert_artifact_v2", fail)
    else:
        monkeypatch.setattr(
            PracticeLayout, "write_manifest" if fault == "manifest" else "write_episode_json", fail
        )
    with pytest.raises(OSError):
        finalize_rollout_practice_session(trace, RESULT, data_root=root)
    layout = PracticeLayout(root)
    with PracticeCatalog(layout.catalog_db_path, read_only=True) as cat:
        assert cat.get_practice("trial") is None
        assert cat.get_session("session") is None
        assert cat.get_episode("episode") is None
        assert cat.count_events("trial") == 0
    assert not layout.session_dir("trial").exists()
    monkeypatch.undo()
    assert finalize_rollout_practice_session(trace, RESULT, data_root=root) == "trial"
    assert PracticeVerifier(root).verify("trial", strict=True).passed


@pytest.mark.parametrize("case", ["valid", "modified", "existing", "output_in_session", "cwd_shadow", "rate", "override", "worker_declined", "fractional_override"])
def test_rollout_cli_never_marks_proposals_as_executed(
    tmp_path, monkeypatch, capsys, case,
):
    from pathlib import Path

    from rosclaw.cli import main
    from rosclaw.integrations.lerobot.dataset_worker_schema import (
        DatasetInfo,
        DatasetValidationResult,
        DatasetWorkerResponse,
    )

    root = tmp_path / "data"
    layout = PracticeLayout(root)
    import time
    from types import SimpleNamespace

    interval_ns = 200_000_000 if case == "rate" else 250_000_000
    clock = iter(range(1_800_000_000_000_000_000, 1_900_000_000_000_000_000, interval_ns))
    monkeypatch.setattr(
        "rosclaw.integrations.lerobot.rollout.recorder.time",
        SimpleNamespace(time_ns=clock.__next__, monotonic_ns=time.monotonic_ns),
    )
    trace, _ = _proposal_trace(tmp_path)
    pid = finalize_rollout_practice_session(trace, RESULT, data_root=root)
    frames = layout.frames_episode_path(pid)
    output = tmp_path / "dataset"
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / "home"))
    if case == "modified":
        frames.write_bytes(frames.read_bytes() + b" ")
    elif case == "existing":
        output.mkdir()
    elif case == "output_in_session":
        output = layout.session_dir(pid) / "other"
    elif case == "cwd_shadow":
        monkeypatch.chdir(tmp_path)
        Path(pid).mkdir()
        fake = json.loads(frames.read_bytes())
        fake["metadata"] = {}
        fake["frames"][0]["action"] = [-8]
        (Path(pid) / "episode.json").write_text(json.dumps(fake))

    calls = []

    def export(**options):
        staged = json.loads(Path(options["normalized_episode_path"]).read_bytes())
        calls.append((staged, options["fps"]))
        output.mkdir(exist_ok=True)
        if case == "worker_declined":
            return DatasetWorkerResponse(status="error", op="export_dataset")
        return DatasetWorkerResponse(
            status="ok", op="export_dataset", output_dir=str(output), repo_id=options["repo_id"],
            dataset=DatasetInfo(num_episodes=1, num_frames=2, fps=options["fps"]),
            validation=DatasetValidationResult(load_ok=True, index_ok=True),
        )

    monkeypatch.setattr("rosclaw.integrations.lerobot.cli.run_dataset_export", export)
    override = {"override": ["--fps", "4"], "fractional_override": ["--fps", "2.2"]}
    monkeypatch.setattr("sys.argv", [
        "rosclaw", "practice", "export", pid, "--data-root", str(root),
        "--format", "lerobot", "--writer", "real", "--output", str(output), "--json", *override.get(case, []),
    ])
    rc = main()
    if case == "worker_declined":
        assert rc != 0 and len(calls) == 1
        assert not list(output.iterdir())
        return
    if case in {"modified", "existing", "output_in_session", "fractional_override"}:
        assert rc != 0 and not calls
        assert not (output / "rosclaw_export_report.json").exists()
        return
    assert rc == 0
    ((episode, fps),) = calls
    assert episode["frames"][0]["action"] == [2]
    assert episode["fps"] == json.loads(frames.read_bytes())["fps"]
    assert fps == {"rate": 3, "override": 4}.get(case, 2)
    report = json.loads((output / "rosclaw_export_report.json").read_bytes())
    assert report["source"]["practice_id"] == pid
    assert report["synchronization"]["recorded_fps"] == episode["fps"]
    assert report["synchronization"]["target_fps"] == fps
    assert report["synchronization"]["recorded_offsets_sec"] == [0, interval_ns * 2 / 1e9]
    assert report["source"]["evidence_domain"] == "FIXTURE"
    assert report["safety"]["contains_executed_actions"] is False
    assert report["safety"]["action_source"] == "policy_proposal"
    assert json.loads(capsys.readouterr().out)["safety"] == report["safety"]
