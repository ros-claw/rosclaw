"""Large public observations retain exact tails and refs in owned task evidence."""

import hashlib
import json
import sqlite3
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from rosclaw.agentd.cli import cmd_artifact_export
from rosclaw.agentd.pi_bridge.tool_dispatch import ToolBridgeError, _envelope_result
from rosclaw.storage.migrations import MigrationRunner
from rosclaw.task_kernel.service import TaskKernel


@pytest.fixture
def context(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "project"
    workspace.mkdir()
    (home / "agentd").mkdir(parents=True)
    connection = sqlite3.connect(home / "agentd" / "missions.db")
    connection.row_factory = sqlite3.Row
    MigrationRunner().apply(connection, "sqlite")
    kernel = TaskKernel(connection, home)
    bound = kernel.bind_message(
        mission_id="mission",
        session_ref="native",
        backend_native_id="native",
        message_id="input",
        text="Inspect public observations",
        cwd=str(workspace),
    )
    task = kernel.get_task(bound["task_id"])
    yield (
        SimpleNamespace(_task_kernel=kernel),
        SimpleNamespace(request_id="request", mission_id="mission", pi_session_id="native"),
        task,
        workspace,
    )
    connection.close()


def envelope(value=None, capability="ros_inspect_system"):
    return SimpleNamespace(
        status=SimpleNamespace(value="SUCCEEDED"),
        capability_id=capability,
        value=value
        or {
            "head": "x" * 9000,
            "tail": {"actual_source": "public ROS", "critical_status": "UNKNOWN"},
        },
        artifact_refs=[{"artifact_id": "previous_ref", "path": "original.json"}],
    )


def test_registered_result_preserves_complete_observation_and_references(context):
    service, request, task, workspace = context
    original = envelope()
    result = _envelope_result(request, original, service=service)
    pointer = json.loads(result.summary)
    assert result.ok and len(result.summary) <= 8000
    assert pointer["value"]["read_full_result_required"] is True
    assert pointer["value"]["task_success_asserted"] is False
    ref = pointer["artifact_refs"][0]
    path = Path(ref["path"])
    (row,) = service._task_kernel.artifacts_for_revision(task["task_id"])
    metadata = json.loads(row["metadata_json"])
    assert Path(metadata["source_path"]).parent == Path(task["run_dir"]) / "evidence"
    assert path == Path(row["path"]) and path != Path(metadata["source_path"])
    assert not (workspace / "outputs").exists()
    content = path.read_bytes()
    assert hashlib.sha256(content).hexdigest() == ref["sha256"]
    assert len(content) == ref["size_bytes"]
    document = json.loads(content)
    assert document["value"] == original.value
    assert document["artifact_refs"] == original.artifact_refs
    repeated = _envelope_result(request, original, service=service)
    assert json.loads(repeated.summary)["artifact_refs"][0]["artifact_id"] == ref["artifact_id"]


def test_captured_observation_remains_exact_when_staging_changes_before_registration(
    context, monkeypatch, tmp_path
):
    service, request, task, _workspace = context
    kernel = service._task_kernel
    register = kernel.register_artifact
    captured = None
    staging = None

    def mutate_then_register(**kwargs):
        nonlocal captured, staging
        staging = Path(kwargs["path"])
        captured = staging.read_bytes()
        replacement = captured.replace(b"UNKNOWN", b"ALTERED", 1)
        assert replacement != captured and len(replacement) == len(captured)
        staging.write_bytes(replacement)
        record = register(**kwargs)
        assert register(**kwargs)["artifact_id"] == record["artifact_id"]
        return record

    monkeypatch.setattr(kernel, "register_artifact", mutate_then_register)
    pointer = json.loads(_envelope_result(request, envelope(), service=service).summary)
    (ref,) = pointer["artifact_refs"]
    (row,) = kernel.artifacts_for_revision(task["task_id"])
    payload = Path(row["path"])
    assert payload == Path(ref["path"]) and payload != staging
    assert payload.read_bytes() == captured
    assert row["producer"] == "kernel:capability:ros_inspect_system"
    assert row["sha256"] == ref["sha256"] == hashlib.sha256(captured).hexdigest()
    meta = json.loads(row["metadata_json"])
    assert meta["source_path"] == str(staging)
    assert meta["captured_sha256"] == row["sha256"]
    assert meta["zone"] == "evidence" and meta["task_success_asserted"] is False
    assert b"ALTERED" in staging.read_bytes()
    staging.unlink()
    kernel._conn.commit()
    destination = tmp_path / "observation-export.json"
    assert (
        cmd_artifact_export(
            Namespace(home=kernel._home, artifact_id=ref["artifact_id"], dest=destination)
        )
        == 0
    )
    assert destination.read_bytes() == captured


@pytest.mark.parametrize("failure", ["scope", "producer", "digest"])
def test_captured_bytes_require_kernel_provenance_and_exact_digest(context, failure):
    service, _request, task, workspace = context
    kernel = service._task_kernel
    valid_source = Path(task["run_dir"]) / "evidence" / "capture.json"
    content = b'{"captured": true}\n'
    producer = (
        "model:rosclaw_artifact_register" if failure == "producer" else "kernel:capability:test"
    )
    source = workspace / "capture.json" if failure == "scope" else valid_source
    source.write_bytes(content)
    digest = "0" * 64 if failure == "digest" else hashlib.sha256(content).hexdigest()

    with pytest.raises(ValueError, match="ARTIFACT_CAPTURE_"):
        kernel.register_artifact(
            task_id=task["task_id"],
            path=str(source),
            media_type="application/json",
            producer=producer,
            captured_bytes=content,
            captured_sha256=digest,
        )
    assert kernel.artifacts_for_revision(task["task_id"]) == []
    assert not list(kernel._home.glob("artifact-*"))


def test_raw_artifact_metadata_cannot_supply_capture_provenance(context):
    service, _request, task, _workspace = context
    kernel = service._task_kernel
    source = Path(task["run_dir"]) / "evidence" / "capture.json"
    content = b'{"captured": true}\n'
    source.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    args = {
        "task_id": task["task_id"],
        "path": str(source),
        "media_type": "application/json",
        "producer": "kernel:capability:test",
    }
    raw = kernel.register_artifact(**args, metadata={"captured_sha256": digest})
    assert "captured_sha256" not in json.loads(raw["metadata_json"])
    captured = kernel.register_artifact(**args, captured_bytes=content, captured_sha256=digest)
    assert captured["artifact_id"] != raw["artifact_id"]
    assert json.loads(captured["metadata_json"])["captured_sha256"] == digest


def test_no_active_owner_or_unsupported_capability_does_not_create_fake_success(context):
    service, request, task, _workspace = context
    request.pi_session_id = "foreign"
    with pytest.raises(ToolBridgeError, match="No partial JSON"):
        _envelope_result(request, envelope(), service=service)
    request.pi_session_id = "native"
    with pytest.raises(ToolBridgeError, match="No partial JSON"):
        _envelope_result(
            request, envelope(capability="semantic.observe_candidates"), service=service
        )
    assert not list((Path(task["run_dir"]) / "evidence").iterdir())


def test_existing_file_alias_is_rejected_without_overwriting_target(context, tmp_path):
    service, request, _task, _workspace = context
    first = json.loads(_envelope_result(request, envelope(), service=service).summary)
    path = Path(first["artifact_refs"][0]["path"])
    path.unlink()
    target = tmp_path / "unrelated"
    target.write_text("untouched")
    path.symlink_to(target)
    with pytest.raises(ToolBridgeError):
        _envelope_result(request, envelope(), service=service)
    assert target.read_text() == "untouched"


@pytest.mark.parametrize("alias_parent", [False, True])
def test_evidence_directory_alias_is_rejected_without_writing_outside_task(
    context, tmp_path, alias_parent
):
    service, request, task, _workspace = context
    folder = Path(task["run_dir"]) / "evidence"
    other = tmp_path / "outside"
    other.mkdir()
    target = other / "evidence" if alias_parent else other
    alias = folder.parent if alias_parent else folder
    if alias_parent:
        target.mkdir()
    alias.rename(tmp_path / "original-directory")
    alias.symlink_to(other, target_is_directory=True)
    with pytest.raises(ToolBridgeError):
        _envelope_result(request, envelope(), service=service)
    assert not list(target.iterdir())


def test_large_artifact_budget_fails_explicitly_before_writing(context, monkeypatch):
    from rosclaw.agentd.pi_bridge import observation_projection

    service, request, task, _workspace = context
    monkeypatch.setattr(observation_projection, "MAX_OBSERVATION_BYTES", 1024)
    with pytest.raises(ToolBridgeError):
        _envelope_result(request, envelope(), service=service)
    assert not list((Path(task["run_dir"]) / "evidence").iterdir())


@pytest.mark.parametrize("sync_target", ["evidence", "snapshot_parent"])
def test_observation_does_not_register_unsynced_directory(context, monkeypatch, sync_target):
    import os

    service, request, task, _workspace = context
    kernel = service._task_kernel
    directory = Path(task["run_dir"]) / "evidence" if sync_target == "evidence" else kernel._home
    target = directory.stat()
    fsync = os.fsync
    attempts = []

    def fail_directory(fd):
        info = os.fstat(fd)
        if (info.st_dev, info.st_ino) == (target.st_dev, target.st_ino):
            attempts.append(sync_target)
            raise OSError("injected observation directory sync failure")
        fsync(fd)

    with monkeypatch.context() as patches:
        patches.setattr(os, "fsync", fail_directory)
        with pytest.raises(ToolBridgeError):
            _envelope_result(request, envelope(), service=service)

    assert attempts == [sync_target]
    assert not kernel.artifacts_for_revision(task["task_id"])
    assert not list(kernel._home.glob("artifact-*"))
    result = _envelope_result(request, envelope(), service=service)
    assert result.ok and len(kernel.artifacts_for_revision(task["task_id"])) == 1


def test_existing_content_is_never_overwritten_to_match_an_observation(context):
    service, request, _task, _workspace = context
    pointer = json.loads(_envelope_result(request, envelope(), service=service).summary)
    path = Path(pointer["artifact_refs"][0]["path"])
    path.chmod(0o600)
    path.write_text("changed outside the observation producer")
    with pytest.raises(ToolBridgeError):
        _envelope_result(request, envelope(), service=service)
    assert path.read_text() == "changed outside the observation producer"


def test_non_regular_existing_artifact_is_refused_without_blocking(context):
    import os

    service, request, _task, _workspace = context
    pointer = json.loads(_envelope_result(request, envelope(), service=service).summary)
    path = Path(pointer["artifact_refs"][0]["path"])
    path.unlink()
    os.mkfifo(path)
    with pytest.raises(ToolBridgeError):
        _envelope_result(request, envelope(), service=service)


def test_interrupted_publish_does_not_expose_or_register_partial_json(context, monkeypatch):
    from rosclaw.task_kernel import artifact_payload

    service, request, task, _workspace = context
    original_link = artifact_payload.os.link

    def interrupted(*args, **kwargs):
        raise OSError("injected publish interruption")

    monkeypatch.setattr(artifact_payload.os, "link", interrupted)
    with pytest.raises(ToolBridgeError):
        _envelope_result(request, envelope(), service=service)
    folder = Path(task["run_dir"]) / "evidence"
    assert not list(folder.iterdir())
    monkeypatch.setattr(artifact_payload.os, "link", original_link)
    pointer = json.loads(_envelope_result(request, envelope(), service=service).summary)
    assert (
        json.loads(Path(pointer["artifact_refs"][0]["path"]).read_text())["value"]["tail"][
            "critical_status"
        ]
        == "UNKNOWN"
    )
