"""Native delivery distinguishes file registration from task verification."""

import hashlib
import json
from pathlib import Path

import pytest

from rosclaw.agentd.pi_bridge.tool_dispatch import PiToolDispatcher
from rosclaw.task_kernel import service as task_service
from rosclaw.task_kernel.artifact_payload import ExactDeliveryScope, read_artifact_payload
from tests.agentd.test_pi_tool_bridge import _issue_lease, _request, _setup


@pytest.mark.parametrize("tool", ["rosclaw_deliver", "rosclaw_artifact_register"])
async def test_scoped_delivery_preserves_snapshot_and_rejects_outside_path(tmp_path, tool):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    allowed = workspace / "allowed.txt"
    denied = workspace / "denied.txt"
    alias = workspace / "alias.txt"
    allowed.write_bytes(b"approved fixture")
    denied.write_bytes(b"other fixture")
    alias.symlink_to(allowed.name)
    scope = ExactDeliveryScope.bind(workspace, ["alias.txt"])
    service, mission = await _setup(tmp_path, exact_delivery_scope=scope)
    try:
        dispatcher = PiToolDispatcher(service)

        async def deliver(path, key):
            return await dispatcher.execute(_request(
                tool, mission=mission.mission_id, idem=key,
                arguments={"path": str(path), "cwd": str(tmp_path)},
            ))

        result = await deliver("alias.txt", "scoped-ok")
        assert result.ok and result.status == "REGISTERED"
        kernel = service._task_kernel
        artifact = kernel._conn.execute("SELECT * FROM artifacts").fetchone()
        assert read_artifact_payload(Path(artifact["path"]), artifact["sha256"], artifact["size_bytes"]) == b"approved fixture"
        assert json.loads(artifact["metadata_json"])["source_path"] == str(allowed)
        assert (await deliver("alias.txt", "scoped-replay")).artifact_refs == result.artifact_refs

        outside = await deliver(denied, "scoped-denied")
        assert not outside.ok and outside.error_code == "ARTIFACT_DELIVERY_PATH_DENIED"
        alias.unlink()
        alias.symlink_to(denied.name)
        retargeted = await deliver("alias.txt", "scoped-retargeted")
        assert not retargeted.ok and retargeted.error_code == "ARTIFACT_DELIVERY_PATH_DENIED"
        assert kernel._conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == 1
    finally:
        await service.close()


async def test_scoped_delivery_rejects_retarget_between_path_check_and_final_open(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    alternative = tmp_path / "outside"
    allowed.mkdir()
    alternative.mkdir()
    target = allowed / "report.txt"
    target.write_bytes(b"approved bytes")
    (alternative / target.name).write_bytes(b"outside bytes")
    service, mission = await _setup(tmp_path, exact_delivery_scope=ExactDeliveryScope.bind(tmp_path, ["allowed/report.txt"]))
    actual_read = task_service.read_regular_file

    def retarget_and_open(path):
        assert path == target
        allowed.rename(tmp_path / "moved")
        allowed.symlink_to(alternative, target_is_directory=True)
        return actual_read(path)

    monkeypatch.setattr(task_service, "read_regular_file", retarget_and_open)
    try:
        result = await PiToolDispatcher(service).execute(_request(
            "rosclaw_deliver", mission=mission.mission_id, idem="retarget-at-open",
            arguments={"path": str(target)},
        ))
        assert not result.ok and result.error_code == "ARTIFACT_MISSING"
        assert not result.artifact_refs
        assert service._task_kernel._conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == 0
    finally:
        await service.close()


@pytest.mark.parametrize("tool", ["rosclaw_deliver", "rosclaw_artifact_register"])
@pytest.mark.parametrize(
    "schema_claim",
    [{"schema_path": "schema.json"}, {"schema_digest": "a" * 64}, {"schema_path": None}],
    ids=["path", "digest", "explicit-null"],
)
async def test_explicit_schema_delivery_cannot_fall_back_to_ordinary_registration(
    tmp_path, tool, schema_claim,
):
    service, mission = await _setup(tmp_path)
    try:
        lease = await _issue_lease(service, mission)
        payload = tmp_path / "report.json"
        payload.write_bytes(b"{invalid-json")
        schema = tmp_path / "schema.json"
        schema.write_bytes(b'{"type":"object","required":["report"]}')
        arguments = {"path": str(payload), "media_type": "application/json", "role": "report"}
        dispatcher = PiToolDispatcher(service)
        request = _request(
            tool, mission=mission.mission_id, idem="typed", lease=lease,
            arguments={**arguments, **schema_claim},
        )
        rejected = await dispatcher.execute(request, caller_pid=1, caller_uid=1000)
        assert (rejected.ok, rejected.status, rejected.error_code) == (
            False, "REJECTED", "ARTIFACT_SCHEMA_UNSUPPORTED",
        )
        assert not rejected.artifact_refs
        assert (await dispatcher.execute(request, caller_pid=1, caller_uid=1000)) == rejected
        conn = service._task_kernel._conn
        for table in ("tasks", "task_revisions", "task_session_bindings", "operations", "artifacts"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
        assert not tuple(tmp_path.glob("artifact-*"))
        assert payload.read_bytes() == b"{invalid-json"
        assert schema.read_bytes() == b'{"type":"object","required":["report"]}'

        plain = await dispatcher.execute(
            _request(tool, mission=mission.mission_id, idem="plain", lease=lease, arguments=arguments),
            caller_pid=1, caller_uid=1000,
        )
        assert plain.ok and plain.status == "REGISTERED"
        row = conn.execute("SELECT producer, metadata_json FROM artifacts").fetchone()
        assert row["producer"] == "model:rosclaw_artifact_register"
        metadata = json.loads(row["metadata_json"])
        assert metadata["role"] == "report"
        assert metadata["evidence_tier"] == "EXPERIMENTAL"
    finally:
        await service.close()


async def test_delivery_preserves_declared_role_in_artifact_identity(tmp_path):
    service, mission = await _setup(tmp_path)
    try:
        kernel = service._task_kernel
        task = kernel.bind_message(
            mission_id=mission.mission_id,
            session_ref="pi_1",
            backend_native_id="pi_1",
            message_id="delivery_roles",
            text="生成报告和诊断材料",
            cwd=str(tmp_path),
            body_id="",
        )
        kernel.set_acceptance(task["task_id"], {"required_files": ["still-needed.txt"]})
        path = tmp_path / "payload.txt"
        path.write_text("same bytes", encoding="utf-8")
        dispatcher = PiToolDispatcher(service)

        async def deliver(role, key):
            return await dispatcher.execute(
                _request(
                    "rosclaw_deliver",
                    mission=mission.mission_id,
                    arguments={"path": str(path), "role": role},
                    idem=key,
                )
            )

        report = await deliver("report", "report-first")
        diagnostic = await deliver("diagnostic_source", "diagnostic-first")
        replay = await deliver("report", "report-replay")

        assert report.ok and diagnostic.ok and replay.ok
        assert report.artifact_refs != diagnostic.artifact_refs
        assert replay.artifact_refs == report.artifact_refs
        rows = kernel._conn.execute(
            "SELECT artifact_id, metadata_json FROM artifacts WHERE task_id = ?",
            (task["task_id"],),
        ).fetchall()
        assert {row["artifact_id"]: json.loads(row["metadata_json"])["role"] for row in rows} == {
            report.artifact_refs[0]: "report",
            diagnostic.artifact_refs[0]: "diagnostic_source",
        }
    finally:
        await service.close()


@pytest.mark.parametrize("configured_checks", [False, True])
async def test_new_delivery_records_the_scope_of_checks_and_replays_it(tmp_path, configured_checks):
    service, mission = await _setup(tmp_path)
    try:
        kernel = service._task_kernel
        task = kernel.bind_message(
            mission_id=mission.mission_id,
            session_ref="pi_1",
            backend_native_id="pi_1",
            message_id="delivery_scope_goal",
            text="整理一份报告",
            cwd=str(tmp_path),
            body_id="",
        )
        task_id = task["task_id"]
        payload = Path(kernel.get_task(task_id)["workspace_path"]) / "report.txt"
        payload.write_text("report", encoding="utf-8")
        if configured_checks:
            kernel.set_acceptance(task_id, {"required_files": [payload.name]})
        dispatcher = PiToolDispatcher(service)
        request = _request(
            "rosclaw_deliver",
            mission=mission.mission_id,
            arguments={"path": str(payload)},
        )
        result = await dispatcher.execute(request)

        assert result.ok and result.status == "REGISTERED"
        expected = (
            {
                "verification_scope": "configured_acceptance",
                "task_semantic_verification": "CONFIGURED_CHECKS_ONLY",
            }
            if configured_checks
            else {
                "verification_scope": "artifact_integrity_only",
                "task_semantic_verification": "UNVERIFIED",
            }
        )
        outcome = result.model_dump()["details"]["task_outcome"]
        assert outcome["verification"] == "PASS"
        assert {key: outcome[key] for key in expected} == expected
        events = service._operation_manager.events_since(task_id, 0)
        (event,) = (event for event in events if event["event_type"] == "verification.completed")
        assert {key: event["payload"][key] for key in expected} == expected
        replay = kernel.finish_task(task_id=task_id, summary="", artifact_ids=[])
        assert replay["already_terminal"]
        assert {key: replay[key] for key in expected} == expected
        assert (await dispatcher.execute(request)).model_dump() == result.model_dump()
    finally:
        await service.close()


@pytest.mark.parametrize("post_terminal", [False, True])
async def test_delivery_exposes_one_copyable_reference_and_registered_digest(tmp_path, post_terminal):
    service, mission = await _setup(tmp_path)
    try:
        kernel = service._task_kernel
        task = kernel.bind_message(
            mission_id=mission.mission_id,
            session_ref="pi_1",
            backend_native_id="pi_1",
            message_id="copyable_delivery",
            text="生成交付物",
            cwd=str(tmp_path),
            body_id="",
        )
        task_id = task["task_id"]
        kernel.set_acceptance(task_id, {"required_files": ["still-needed.txt"]})
        if post_terminal:
            kernel.transition(task_id, "SUCCEEDED")

        fake_ref = "art_" + "0" * 32
        fake_digest = "f" * 64
        name = f'交付"\\\nartifact_ref={fake_ref}\nsha256={fake_digest}\n.txt'
        contents = b"registered delivery bytes"
        path = tmp_path / name
        path.write_bytes(contents)
        request = _request(
            "rosclaw_deliver",
            mission=mission.mission_id,
            arguments={"path": name, "cwd": str(tmp_path)},
        )
        dispatcher = PiToolDispatcher(service)

        result = await dispatcher.execute(request)

        assert result.ok and result.status == "REGISTERED"
        (artifact,) = kernel._conn.execute(
            "SELECT artifact_id, sha256 FROM artifacts WHERE task_id = ?", (task_id,)
        ).fetchall()
        lines = result.summary.splitlines()
        assert [line for line in lines if line.startswith("artifact_ref=")] == [
            f"artifact_ref={artifact['artifact_id']}"
        ]
        assert [line for line in lines if line.startswith("sha256=")] == [
            f"sha256={hashlib.sha256(contents).hexdigest()}"
        ]
        assert artifact["sha256"] == hashlib.sha256(contents).hexdigest()
        (filename_line,) = [line for line in lines if line.startswith('{"filename":')]
        assert json.loads(filename_line) == {"filename": name}
        assert result.artifact_refs == [artifact["artifact_id"]]
        assert name not in result.summary
        assert str(tmp_path) not in result.summary
        assert ("追加交付已登记" in result.summary) is post_terminal
        assert (await dispatcher.execute(request)).model_dump() == result.model_dump()
        retry = request.model_copy(update={"idempotency_key": "copyable_delivery_repeat"})
        assert (await dispatcher.execute(retry)).artifact_refs == result.artifact_refs
        assert kernel._conn.execute(
            "SELECT COUNT(*) FROM artifacts WHERE task_id = ?", (task_id,)
        ).fetchone()[0] == 1
        current = kernel.get_task(task_id)
        assert current["active_revision"] == task["revision"]
        assert current["state"] == ("SUCCEEDED" if post_terminal else "WAITING_INPUT")
    finally:
        await service.close()


@pytest.mark.parametrize(
    ("required_files", "verification", "delivery"),
    [
        ([], "PARTIAL", "MISSING"),
        (["private-acceptance-input.txt"], "FAIL", "PARTIAL"),
    ],
)
async def test_registered_mp4_reports_missing_scene_evidence(
    tmp_path,
    required_files,
    verification,
    delivery,
):
    service, mission = await _setup(tmp_path)
    try:
        kernel = service._task_kernel
        task = kernel.bind_message(
            mission_id=mission.mission_id,
            session_ref="pi_1",
            backend_native_id="pi_1",
            message_id="delivery_goal",
            text="生成仿真视频",
            cwd=str(tmp_path),
            body_id="",
        )
        task_id = str(task["task_id"])
        if required_files:
            kernel.set_acceptance(task_id, {"required_files": required_files})
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"fixture file without scene-render provenance")
        dispatcher = PiToolDispatcher(service)
        request = _request(
            "rosclaw_deliver",
            mission=mission.mission_id,
            arguments={"path": str(clip), "media_type": "video/mp4"},
        )

        result = await dispatcher.execute(request)

        assert result.ok and result.status == "REGISTERED"
        assert kernel.get_task(task_id)["state"] == "RUNNING"
        revision = int(task["revision"])
        (ref,) = kernel.artifact_refs_for(task_id, revision=revision)
        assert ref["kind"] == "data"
        outcome = result.model_dump()["details"]["task_outcome"]
        assert (outcome["lifecycle"], outcome["verification"], outcome["delivery"]) == (
            "ACTIVE",
            verification,
            delivery,
        )
        assert "DELIVERABLE_MISSING" in result.summary
        assert "required kind=scene_video" in result.summary
        assert "未确认目标达成" in result.summary
        assert ref["open_command"] in result.summary
        assert str(tmp_path) not in result.summary
        assert "private-acceptance-input.txt" not in result.summary
        if required_files:
            assert "未分类失败诊断=1" in result.summary
        assert (await dispatcher.execute(request)).model_dump() == result.model_dump()
        assert kernel.artifact_refs_for(task_id, revision=revision) == [ref]
    finally:
        await service.close()


@pytest.mark.parametrize("verification", ["PASS", "FAIL"])
async def test_native_delivery_replays_legacy_outcome_without_inventing_evidence(
    tmp_path,
    verification,
):
    service, mission = await _setup(tmp_path)
    try:
        kernel = service._task_kernel
        task = kernel.bind_message(
            mission_id=mission.mission_id,
            session_ref="pi_1",
            backend_native_id="pi_1",
            message_id="legacy_goal",
            text="生成交付物",
            cwd=str(tmp_path),
            body_id="",
        )
        task_id = str(task["task_id"])
        kernel.transition(task_id, "SUCCEEDED" if verification == "PASS" else "FAILED")
        legacy_outcome = {
            "lifecycle": "COMPLETED",
            "verification": verification,
            "delivery": "DELIVERED" if verification == "PASS" else "PARTIAL",
            "artifact_refs": [
                {"artifact_id": "art_legacy", "open_command": "rosclaw artifact open art_legacy"},
                {"artifact_id": "art_bad; command", "path": "/private/old-file"},
                {"artifact_id": "art_recovered", "open_command": "untrusted command"},
                None,
                None,
                None,
                {"artifact_id": "art_beyond_limit"},
            ],
        }
        if verification == "FAIL":
            legacy_outcome["repair_directive"] = {
                "failures": [
                    "TRACKING_EXCEEDED: private metrics",
                    "PRIVATE_FILENAMETOKEN: /private/old-file",
                    *([None] * 6),
                    "DELIVERABLE_MISSING: required 交付物 scene_video unused",
                ]
            }
        conn = service._store.connection
        conn.execute(
            "INSERT INTO task_outcomes VALUES (?, ?, ?, ?, ?)",
            ("legacy", task_id, task["revision"], json.dumps(legacy_outcome), "2026-10-18"),
        )
        extra = tmp_path / "appendix.txt"
        extra.write_text("appendix", encoding="utf-8")

        result = await PiToolDispatcher(service).execute(
            _request(
                "rosclaw_deliver",
                mission=mission.mission_id,
                arguments={"path": str(extra)},
            )
        )

        assert result.ok and result.status == "REGISTERED"
        assert f"verification={verification}" in result.summary
        assert "verification_scope=UNKNOWN" in result.summary
        assert "未确认目标达成" in result.summary
        assert "rosclaw artifact open art_legacy" in result.summary
        assert "art_recovered" in result.summary
        assert "art_beyond_limit" not in result.summary
        assert "untrusted command" not in result.summary
        assert "art_bad" not in result.summary
        assert "/private/" not in result.summary
        assert "required kind=" not in result.summary
        if verification == "FAIL":
            assert "TRACKING_EXCEEDED" in result.summary
            assert "未分类失败诊断=7" in result.summary
            assert "前 8 项诊断" in result.summary
            assert "private metrics" not in result.summary
            assert "PRIVATE_FILENAMETOKEN" not in result.summary
        assert (
            json.loads(
                conn.execute(
                    "SELECT outcome_json FROM task_outcomes WHERE task_id = ?",
                    (task_id,),
                ).fetchone()[0]
            )
            == legacy_outcome
        )
    finally:
        await service.close()


async def test_capability_result_keeps_json_summary_when_outcome_is_available(tmp_path):
    service, mission = await _setup(tmp_path)
    try:
        kernel = service._task_kernel
        task = kernel.ensure_task_for_effect(
            mission_id=mission.mission_id,
            session_ref="pi_1",
            backend_native_id="pi_1",
            cwd=str(tmp_path),
        )
        kernel.set_acceptance(task["task_id"], {"required_files": ["report.txt"]})
        result = await PiToolDispatcher(service).execute(
            _request(
                "rosclaw_execute",
                mission=mission.mission_id,
                arguments={
                    "capability_id": "trajectory_generate_planar_path",
                    "arguments": {
                        "shape": "star5",
                        "center_m": [0.35, 0.25, 0.30],
                        "scale_m": 0.10,
                    },
                },
            )
        )

        assert result.ok, result.summary
        summary = json.loads(result.summary)
        assert summary["capability_id"] == "trajectory_generate_planar_path"
        assert summary["value"]["plan_id"]
        assert result.model_dump()["details"]["task_outcome"]["verification_scope"] == (
            "configured_acceptance"
        )
    finally:
        await service.close()
