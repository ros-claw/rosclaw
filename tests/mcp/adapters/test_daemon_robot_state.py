"""Configured Sense crosses authenticated UDS without an Agent-side Runtime.

All telemetry below is explicitly a software fixture. No ROS/DDS/model/device.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from rosclaw.daemon.client import DaemonClient, DaemonRequestError
from rosclaw.kernel import ExecutionMode
from rosclaw.mcp.adapters.runtime_client import RuntimeClient
from rosclaw.mcp.schemas.common import MCPError
from rosclaw.sense.schemas import BodyReadiness, BodySense, BodyState, ReadinessItem

pytest_plugins = ("tests.daemon.test_server",)


def sense(source="hardware:fixture", stale=False, collector="ros2"):
    state = BodyState("rh56-test", 123.0, source=source)
    state.energy.battery_percent = 42.0
    return SimpleNamespace(
        config=SimpleNamespace(collector=collector),
        get_latest_state=lambda: state,
        get_body_sense=lambda: {},
        get_readiness=lambda: {},
        is_stale=stale,
        state_age_ms=42,
        stop=lambda: None,
    )


def mcp(daemon_client, tmp_path, monkeypatch, observed):
    rpc, runtime, _, _ = daemon_client
    runtime._sense = observed
    client = RuntimeClient(
        project_root=tmp_path, robot_id="rh56-test", runtime_profile={}, daemon_client=rpc
    )
    monkeypatch.setattr(
        "rosclaw.core.runtime.Runtime.__init__",
        Mock(side_effect=AssertionError("No Runtime construction during read")),
    )
    return client


async def test_replay_offset_uses_one_recorded_sample_and_never_dispatches(
    daemon_client, tmp_path, monkeypatch
):
    from rosclaw.mcp.tools import ToolSession, get_robot_state, tool_session

    observed = sense("file_replay:trajectory", stale=True, collector="file_replay")
    observed.get_latest_state().raw = {"x_m": 0.119, "y_m": -0.0095, "sample": 94}
    client = mcp(daemon_client, tmp_path, monkeypatch, observed)
    token = tool_session.set(ToolSession(client=client))
    try:
        initial = json.loads(await get_robot_state())["data"]
        assert "replay_offset" not in initial
        from rosclaw.contracts.observation import ReplayOffset

        offset = ReplayOffset(field="x_m", reference="recorded_position", offset_mm=1)
        for invalid in (True, None, "3.0", float("nan"), float("inf"), 1e30):
            body = {**initial["body_state"], "raw": {"x_m": invalid}}
            with pytest.raises((ValueError, ArithmeticError)):
                offset.project({**initial, "body_state": body})
        for field, anchor, delta, rounded, reference, target in (
            ("x_m", "origin", -99, False, 0.0, -0.099),
            ("x_m", "recorded_position", -99, False, 0.119, 0.020),
            ("y_m", "origin", 15, False, 0.0, 0.015),
            ("y_m", "recorded_position", 15, False, -0.0095, 0.0055),
            ("y_m", "recorded_position", 15, True, -0.010, 0.005),
        ):
            args = {"field": field, "offset_mm": delta, "round_reference_mm": rounded}
            args["reference"] = anchor
            result = json.loads(await get_robot_state(replay_offset=args))["data"]
            assert result["body_state"] == initial["body_state"]
            assert result["is_stale"] is True
            assert result["replay_offset"] == {
                **args,
                "source": "file_replay:trajectory",
                "offset_m": delta / 1000,
                "reference_m": reference,
                "target_m": target,
                "usable_for_real_execution": False,
            }
        for args in (
            {"field": "x_m", "offset_mm": 1},
            {"field": "x_m", "reference": "unknown", "offset_mm": 1},
            {"field": "x_m", "reference": "origin", "offset_mm": 1, "round_reference_mm": True},
            {"field": "z_m", "reference": "origin", "offset_mm": 1},
            {"field": "z_m", "reference": "recorded_position", "offset_mm": 1},
            {"field": "sample", "reference": "recorded_position", "offset_mm": -1},
            {"field": "x_m", "reference": "recorded_position", "offset_mm": False},
            {"field": "x_m", "reference": "origin", "offset_mm": "3"},
            {"field": "x_m", "reference": "recorded_position", "offset_mm": 3, "target_m": 0},
        ):
            error = json.loads(await get_robot_state(replay_offset=args))["error"]
            assert error["code"] == "REPLAY_OFFSET_UNAVAILABLE"
        observed.get_latest_state().source = "hardware:fixture"
        observed.config.collector = "ros2"
        observed.is_stale = False
        args = {"field": "x_m", "reference": "origin", "offset_mm": 1}
        result = json.loads(await get_robot_state(replay_offset=args))
        assert result["error"]["code"] == "REPLAY_OFFSET_UNAVAILABLE"
        assert daemon_client[0].get_runtime_status()["queue"]["RUNNING"] == 0
    finally:
        tool_session.reset(token)
        await client.aclose()


async def test_shadow_displacement_checked_before_session_and_kept_out_of_actions(
    daemon_client, tmp_path, monkeypatch
):
    from rosclaw.mcp.tools import ToolSession, get_robot_state, request_action, tool_session

    observed = sense("file_replay:trajectory", stale=True, collector="file_replay")
    sample = observed.get_latest_state()
    sample.raw = {"x_m": -0.0941, "y_m": 0.087}
    client = mcp(daemon_client, tmp_path, monkeypatch, observed)
    submit = AsyncMock(return_value={"action_id": "one", "receipt": {"final_state": "COMPLETED"}})
    monkeypatch.setattr(client, "request_action", submit)
    token = tool_session.set(ToolSession(client=client))
    try:
        offset = {
            "field": "x_m",
            "reference": "recorded_position",
            "offset_mm": 125,
            "round_reference_mm": True,
        }
        projected = json.loads(await get_robot_state(replay_offset=offset))["data"]["replay_offset"]
        assert projected["target_m"] == 0.031
        proposal = {
            "capability_id": "test.translate",
            "body_id": "rh56-test",
            "arguments": {"target_m": 0.031},
            "replay_offset": offset,
        }

        async def reject(code, **changes):
            result = json.loads(await request_action(**{**proposal, **changes}))
            assert result["error"]["code"] == code
            submit.assert_not_called()

        for value in (-0.031, 0.125, -0.094, True, "0.031", None, float("nan")):
            await reject("REPLAY_TARGET_MISMATCH", arguments={"target_m": value})
        await reject("REPLAY_TARGET_MISMATCH", arguments={})
        await reject(
            "REPLAY_TARGET_MISMATCH",
            arguments={"target_m": 0.087},
            replay_offset={**offset, "field": "y_m", "offset_mm": -97},
        )
        await reject("REPLAY_OFFSET_UNAVAILABLE", body_id="other")
        await reject("REPLAY_OFFSET_UNAVAILABLE", body_id=None)
        await reject("REPLAY_OFFSET_UNAVAILABLE", replay_offset={**offset, "offset_mm": True})
        await reject("REPLAY_OFFSET_UNAVAILABLE", replay_offset={**offset, "target_m": 0.031})
        await reject("REPLAY_OFFSET_UNAVAILABLE", execution_mode="REPLAY")
        await reject("INTERACTION_REQUIRED", execution_mode="REAL")
        sample.raw["x_m"] = -0.091
        await reject("REPLAY_TARGET_MISMATCH")
        sample.raw["x_m"] = -0.0941
        result = json.loads(await request_action(**proposal))["data"]
        assert result == {**submit.return_value, "replay_offset": projected}
        assert submit.return_value == {"action_id": "one", "receipt": {"final_state": "COMPLETED"}}
        submit.assert_awaited_once()
        assert "replay_offset" not in submit.await_args.kwargs
        assert submit.await_args.kwargs["arguments"] == {"target_m": 0.031}
        submit.reset_mock()
        observed.config.collector = "ros2"
        observed.is_stale = False
        sample.source = "hardware:fixture"
        await reject("REPLAY_OFFSET_UNAVAILABLE")
        # No projection or read required for an independently supplied absolute target.
        monkeypatch.setattr(client, "get_robot_state", AsyncMock(side_effect=AssertionError))
        del proposal["replay_offset"]
        assert json.loads(await request_action(**proposal))["data"] == submit.return_value
        submit.assert_awaited_once()
    finally:
        tool_session.reset(token)
        await client.aclose()


async def test_shadow_origin_requires_an_explicit_reference_before_submission(
    daemon_client, tmp_path, monkeypatch
):
    from rosclaw.mcp.tools import ToolSession, request_action, tool_session

    observed = sense("file_replay:trajectory", stale=True, collector="file_replay")
    client = mcp(daemon_client, tmp_path, monkeypatch, observed)
    submit = AsyncMock(return_value={"action_id": "one"})
    monkeypatch.setattr(client, "request_action", submit)
    token = tool_session.set(ToolSession(client=client))
    try:
        # Relative to the origin, -70 mm means -0.070 m even from x=+0.084 m.
        sample = observed.get_latest_state()
        sample.raw["x_m"] = 0.084
        ambiguous = {"field": "x_m", "offset_mm": -70}
        origin = {**ambiguous, "reference": "origin"}
        proposal = {
            "capability_id": "test.translate",
            "body_id": "rh56-test",
            "arguments": {"target_m": 0.014},
        }
        for ref, code in (
            (ambiguous, "REPLAY_OFFSET_UNAVAILABLE"),
            (origin, "REPLAY_TARGET_MISMATCH"),
        ):
            reply = json.loads(await request_action(**proposal, replay_offset=ref))
            submit.assert_not_called()
            assert reply["error"]["code"] == code
        proposal.update(arguments={"target_m": -0.070}, replay_offset=origin)
        result = json.loads(await request_action(**proposal))["data"]
        assert result["replay_offset"]["reference_m"] == 0
        assert result["replay_offset"]["target_m"] == -0.070
        submit.assert_awaited_once()
        assert submit.await_args.kwargs["arguments"] == {"target_m": -0.070}
    finally:
        tool_session.reset(token)
        await client.aclose()


@pytest.mark.parametrize(
    "source,mode,robot_id",
    [
        ("FILE_REPLAY:demo", "live", "rh56-test"),
        ("Mock:normal", "live", "rh56-test"),
        ("file_replay:unknown", "replay", "rh56-test"),
        ("file_replay:file_replay:empty", "replay", "rh56-test"),
        ("file_replay:mock:stub", "replay", "rh56-test"),
        ("file_replay:demo", "live", "rh56-test"),
        ("file_replay:demo", "stale", "rh56-test"),
        ("hardware:demo", "replay", "rh56-test"),
        ("file_replay:", "replay", "rh56-test"),
        ("file_replay:empty", "replay", "rh56-test"),
        ("file_replay:demo", "replay", "other"),
    ],
)
async def test_read_rejects_mislabeled_replay(
    daemon_client, tmp_path, monkeypatch, source, mode, robot_id
):
    observed = sense("file_replay:demo" if mode == "replay" else "hardware:demo", mode == "stale")
    client = mcp(daemon_client, tmp_path, monkeypatch, observed)
    reply = await client.get_robot_state()
    reply["body_state"].update(source=source, robot_id=robot_id)
    monkeypatch.setattr(client._daemon_client, "get_robot_state", lambda: reply)
    with pytest.raises(MCPError) as err:
        await client.get_robot_state()
    assert err.value.code == "STATE_PROVENANCE_UNAVAILABLE"
    await client.aclose()


async def test_replay_collector_cannot_supply_live_observation(
    daemon_client, tmp_path, monkeypatch
):
    client = mcp(daemon_client, tmp_path, monkeypatch, sense(collector="file_replay"))
    with pytest.raises(MCPError) as err:
        await client.get_robot_state()
    assert err.value.code == "STATE_PROVENANCE_UNAVAILABLE"
    await client.aclose()


async def test_harness_inventory_tracks_daemon_and_rejects_caller_configuration(
    daemon_client, tmp_path, monkeypatch
):
    rpc, runtime, _, _ = daemon_client
    observed = sense()
    runtime._sense = observed
    runtime.robot_pack_status = {
        "loaded": True,
        "instance_id": "rh56-test",
        "pack_ref": "fixture-pack",
        "manifest_digest": "fixture-digest",
        "adapter_status": "installed",
        "body_snapshot_hash": "fixture-body-hash",
        "support_tier": "H1_CONTRACT_VERIFIED",
        "safety": {"actuation": "forbidden"},
    }
    runtime.robot_pack_capabilities = {
        "fixture.registered": {"supported_modes": ["REAL"], "safety_class": "read_only"},
        "fixture.unregistered": {"supported_modes": ["REAL"], "safety_class": "read_only"},
    }
    executor = Mock(side_effect=AssertionError("inventory must not invoke the executor"))
    runtime.action_gateway.register_executor("fixture.registered", ExecutionMode.REAL, executor)
    client = RuntimeClient(
        project_root=tmp_path,
        robot_id="other-body",
        runtime_profile={},
        daemon_client=rpc,
        tool_profile="harness",
    )
    monkeypatch.setattr(client, "_body_workspace", Mock(side_effect=AssertionError("host Body")))
    first = await client.list_body_capabilities()
    assert first == rpc.get_capability_inventory()
    assert first["robot_id"] == "rh56-test" and first["inventory_owner"] == "rosclawd"
    assert first["body"]["support_tier"] == "H1_CONTRACT_VERIFIED"
    assert first["body"]["actuation"] == "forbidden"
    assert first["observation"]["state"] == "live"
    assert first["observation"]["timestamp"] == 123.0
    assert first["usable_for_real_execution"] is False
    assert first["capabilities"]["fixture.registered"]["registered_modes"] == ["REAL"]
    assert first["capabilities"]["fixture.registered"]["readiness"]["reason"] == (
        "CAPABILITY_READINESS_UNAVAILABLE"
    )
    assert first["capabilities"]["fixture.unregistered"]["registered_modes"] == []
    observed.get_body_sense = lambda: BodySense(
        "rh56-test",
        123.0,
        readiness=BodyReadiness(
            "rh56-test",
            123.0,
            source="hardware:fixture",
            capabilities={"fixture.registered": ReadinessItem("fixture.registered", "not_ready")},
        ),
        source_state_id="state_123.0",
        evidence={"collector_source": "hardware:fixture"},
    )
    latest = await client.list_body_capabilities(status="disabled")
    assert latest["capabilities"]["fixture.registered"]["readiness"]["status"] == "not_ready"
    observed.get_latest_state().timestamp = 124.0
    newer = await client.list_body_capabilities()
    assert newer["capabilities"]["fixture.registered"]["readiness"]["status"] == "unknown"
    observed.is_stale = True
    later = await client.list_body_capabilities(status="enabled")
    assert later["observation"]["state"] == "stale"
    assert later["capabilities"]["fixture.registered"]["readiness"]["reason"] == "OBSERVATION_STALE"
    assert "fixture.unregistered" not in later["capabilities"]
    with pytest.raises(DaemonRequestError, match="only a status filter"):
        rpc.call("capability.inventory", {"robot_id": "other-body"})
    with pytest.raises(MCPError) as error:
        await client.list_body_capabilities(status="unsupported")
    assert error.value.code == "INVALID_PARAMS"
    assert "enabled" in str(error.value) and "forbidden" in str(error.value)
    assert rpc.get_runtime_status()["queue"]["RUNNING"] == 0
    executor.assert_not_called()


@pytest.mark.parametrize(
    "source,stale,mode,trust",
    [
        ("hardware:fixture", False, "live", "OBSERVED"),
        ("hardware:fixture", True, "stale", "STALE"),
        ("file_replay:hardware:fixture", False, "replay", "RECORDED"),
    ],
)
async def test_original_state_and_provenance_over_authenticated_socket(
    daemon_client, tmp_path, monkeypatch, source, stale, mode, trust
):
    observed = sense(source, stale)
    client = mcp(daemon_client, tmp_path, monkeypatch, observed)
    result = await client.get_robot_state()
    assert result["robot_id"] == "rh56-test"
    assert result["mode"] == mode and result["trust_level"] == trust
    assert result["body_state"]["timestamp"] == 123.0
    assert result["body_state"]["source"] == source
    assert result["body_state"]["energy"]["battery_percent"] == 42
    assert result["usable_for_real_execution"] is False
    assert result["execution_mode"] == ("REPLAY" if mode == "replay" else "UNKNOWN")
    assert result["observation_owner"] == "rosclawd" and result["daemon_instance_id"]
    assert result["daemon_peer"]["uid"] >= 0
    assert not hasattr(client, "_runtime")
    observed.get_latest_state().energy.battery_percent = None
    assert (await client.get_robot_state())["body_state"]["energy"]["battery_percent"] is None
    assert daemon_client[0].get_runtime_status()["queue"]["RUNNING"] == 0


@pytest.mark.parametrize(
    "source,collector,code",
    [
        ("mock:normal", "mock", "SYNTHETIC_SOURCE_NOT_ALLOWED"),
        ("mock:normal", "ros2", "SYNTHETIC_SOURCE_NOT_ALLOWED"),
        ("unconfigured", "unconfigured", "STATE_PROVENANCE_UNAVAILABLE"),
        ("file_replay:empty", "file_replay", "STATE_PROVENANCE_UNAVAILABLE"),
        ("ros2:stub", "ros2", "STATE_PROVENANCE_UNAVAILABLE"),
        ("ros2:STUB", "ros2", "STATE_PROVENANCE_UNAVAILABLE"),
        ("file_replay :sensor", "ros2", "STATE_PROVENANCE_UNAVAILABLE"),
        ("sensor:\x00sample", "ros2", "STATE_PROVENANCE_UNAVAILABLE"),
        ("FILE_REPLAY:recorded", "ros2", "STATE_PROVENANCE_UNAVAILABLE"),
        ("UNKNOWN", "ros2", "STATE_PROVENANCE_UNAVAILABLE"),
        ("unknown", "ros2", "STATE_PROVENANCE_UNAVAILABLE"),
        (None, "ros2", "STATE_PROVENANCE_UNAVAILABLE"),
        ([], "ros2", "STATE_PROVENANCE_UNAVAILABLE"),
    ],
)
async def test_unavailable_sources_stay_unavailable_without_local_fallback(
    daemon_client, tmp_path, monkeypatch, source, collector, code
):
    client = mcp(daemon_client, tmp_path, monkeypatch, sense(source, False, collector))
    with pytest.raises(MCPError) as error:
        await client.get_robot_state()
    assert error.value.code == code
    assert error.value.details["trust_level"] == "UNAVAILABLE"
    assert error.value.details["usable_for_real_execution"] is False
    assert not hasattr(client, "_runtime")


async def test_disabled_daemon_sense_is_unknown_and_does_not_enable_mock(
    daemon_client, tmp_path, monkeypatch
):
    client = mcp(daemon_client, tmp_path, monkeypatch, None)
    with pytest.raises(MCPError) as error:
        await client.get_robot_state()
    assert error.value.code == "SENSE_NOT_CONFIGURED"
    assert daemon_client[1].sense is None


async def test_state_query_before_first_sample_does_not_read_collector(
    daemon_client, tmp_path, monkeypatch
):
    observed = sense()
    observed.get_latest_state = lambda: None
    observed.get_readiness = Mock(side_effect=AssertionError("would sample the collector"))
    client = mcp(daemon_client, tmp_path, monkeypatch, observed)

    with pytest.raises(MCPError) as error:
        await client.get_robot_state()

    assert error.value.code == "STATE_PROVENANCE_UNAVAILABLE"
    observed.get_readiness.assert_not_called()


@pytest.mark.parametrize(
    ("operation", "method"),
    [
        ("get_robot_state", "observation.robot_state"),
        ("list_body_capabilities", "capability.inventory"),
    ],
)
@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("METHOD_NOT_ALLOWED", "DAEMON_UPGRADE_REQUIRED"),
        ("STATE_PROVENANCE_UNAVAILABLE", "STATE_PROVENANCE_UNAVAILABLE"),
    ],
)
async def test_daemon_read_failure_never_falls_back_to_local_runtime(
    tmp_path, monkeypatch, operation, method, code, expected
):
    rpc = DaemonClient(socket_path=tmp_path / "daemon.sock")
    call = Mock(side_effect=DaemonRequestError(code, "private daemon detail"))
    monkeypatch.setattr(rpc, "call", call)
    client = RuntimeClient(
        project_root=tmp_path,
        robot_id="fixture",
        runtime_profile={},
        daemon_client=rpc,
        tool_profile="harness",
    )
    monkeypatch.setattr(
        "rosclaw.core.runtime.Runtime.__init__",
        Mock(side_effect=AssertionError("No local fallback")),
    )
    with pytest.raises(MCPError) as error:
        await getattr(client, operation)()
    assert error.value.code == expected
    assert not hasattr(client, "_runtime")
    call.assert_called_once()
    assert call.call_args.args[0] == method
    assert "private daemon detail" not in str(error.value)
    if expected == "DAEMON_UPGRADE_REQUIRED":
        assert method in str(error.value) and "Upgrade rosclawd" in str(error.value)


async def test_invalid_replay_clock_explains_adapter_contract(daemon_client, tmp_path):
    rpc, runtime, _, _ = daemon_client
    observed = sense("file_replay:trajectory", stale=True, collector="file_replay")
    runtime._sense = observed
    observed.state_age_ms = 1500.75
    client = RuntimeClient(
        project_root=tmp_path,
        robot_id="rh56-test",
        runtime_profile={},
        daemon_client=rpc,
        tool_profile="harness",
    )
    try:
        with pytest.raises(MCPError) as error:
            await client.get_robot_state()
        assert error.value.code == "STATE_PROVENANCE_UNAVAILABLE"
        assert "nonnegative integer" in str(error.value)
        observed.state_age_ms = 1500
        result = await client.get_robot_state()
        assert result["is_stale"] and not result["usable_for_real_execution"]
    finally:
        await client.aclose()


def test_read_endpoint_rejects_caller_collector_or_body_configuration(daemon_client):
    rpc, runtime, _, _ = daemon_client
    with pytest.raises(DaemonRequestError) as error:
        rpc.call("observation.robot_state", {"collector": "mock"})
    assert error.value.code == "INVALID_PARAMS" and runtime.sense is None


@pytest.mark.parametrize(
    "change",
    [
        {"usable_for_real_execution": True},
        {"trust_level": "SIMULATED"},
        {"observation_owner": "local"},
        {"daemon_instance_id": ""},
        {"mode": {}},
        {"mode": "diagnostic", "trust_level": "DIAGNOSTIC"},
        {"body_state": {"source": "ros1:limo_scan"}},
        {"execution_mode": []},
    ],
)
async def test_malformed_or_promoted_daemon_projection_is_rejected(tmp_path, change):
    result = {
        "mode": "live",
        "execution_mode": "UNKNOWN",
        "trust_level": "OBSERVED",
        "usable_for_real_execution": False,
        "observation_owner": "rosclawd",
        "daemon_instance_id": "fixture",
        "body_state": {},
        "readiness": {},
    }
    result.update(change)
    client = RuntimeClient(
        project_root=tmp_path,
        robot_id="fixture",
        runtime_profile={},
        daemon_client=SimpleNamespace(get_robot_state=lambda: result),
    )
    with pytest.raises(MCPError) as error:
        await client.get_robot_state()
    assert error.value.code == "STATE_PROVENANCE_UNAVAILABLE"


async def test_harness_mcp_tools_hide_process_identity_while_sdk_retains_socket_provenance(
    daemon_client,
    tmp_path,
    monkeypatch,
):
    import json

    from rosclaw.mcp.tools import ToolSession, get_robot_state, list_body_capabilities, tool_session

    rpc, runtime, _, daemon = daemon_client
    monkeypatch.setattr(daemon.service, "_receipt_feed_scope", "private-workspace")
    runtime._sense = sense()
    client = RuntimeClient(
        project_root=tmp_path,
        robot_id="rh56-test",
        runtime_profile={},
        daemon_client=rpc,
        tool_profile="harness",
    )
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    token = tool_session.set(ToolSession(client=client))
    try:
        for tool, sdk in (
            (get_robot_state, rpc.get_robot_state),
            (list_body_capabilities, rpc.get_capability_inventory),
        ):
            original = sdk()
            assert original["daemon_peer"]["uid"] >= 0
            result = json.loads(await tool())["data"]
            assert "daemon_peer" not in result
            if tool is list_body_capabilities:
                assert original["receipt_feed_scope"] == "private-workspace"
                assert "receipt_feed_scope" not in result
                assert "private-workspace" not in json.dumps(result)
            assert result["daemon_instance_id"] == original["daemon_instance_id"]
    finally:
        tool_session.reset(token)


async def test_emergency_response_keeps_stop_evidence_and_private_socket_identity_separate(
    daemon_client, tmp_path, monkeypatch
):
    import json

    from rosclaw.mcp.tools import ToolSession, emergency_stop, tool_session

    rpc, _, _, _ = daemon_client
    original = rpc.emergency_stop("offline test", source="mcp.emergency_stop")
    assert original["authenticated_peer"]["uid"] >= 0
    assert original["daemon_peer"]["uid"] >= 0
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setattr(rpc, "emergency_stop", Mock(return_value=original))
    client = RuntimeClient(
        project_root=tmp_path,
        robot_id="rh56-test",
        runtime_profile={},
        daemon_client=rpc,
        tool_profile="harness",
    )
    token = tool_session.set(ToolSession(client=client))
    try:
        result = json.loads(await emergency_stop(reason="offline test"))["data"]
        assert result == {
            k: v for k, v in original.items() if k not in {"daemon_peer", "authenticated_peer"}
        }
        assert "authenticated_peer" in original
        assert result["physical_stop_observed"] is False
    finally:
        tool_session.reset(token)


@pytest.mark.parametrize("stage", ["producer", "transport"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("robot_id", None),
        ("robot_id", "another-body"),
        ("source", "ros2:unavailable"),
        ("source", "ros2:unconfigured"),
        ("source", "dds:stub"),
        ("source", "mock:normal"),
        ("source", " mock:normal"),
        ("source", "file_replay"),
        ("source", "file_replay: "),
        ("raw", ["unexpected"]),
        ("raw", None),
        ("timestamp", False),
        ("timestamp", None),
        ("timestamp", -1),
    ],
)
async def test_observation_identity_bound_on_both_sides(
    daemon_client, tmp_path, monkeypatch, stage, field, value
):
    observed = sense()
    client = mcp(daemon_client, tmp_path, monkeypatch, observed)
    try:
        if stage == "producer":
            setattr(observed.get_latest_state(), field, value)
        else:
            reply = await client.get_robot_state()
            reply["body_state"][field] = value
            monkeypatch.setattr(client._daemon_client, "get_robot_state", lambda: reply)
        with pytest.raises(MCPError) as error:
            await client.get_robot_state()
        assert error.value.code in {"STATE_PROVENANCE_UNAVAILABLE", "SYNTHETIC_SOURCE_NOT_ALLOWED"}
    finally:
        await client.aclose()


@pytest.mark.parametrize("stage", ["producer", "transport"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("is_stale", "false"),
        ("is_stale", 0),
        ("age_ms", False),
        ("age_ms", -1),
        ("age_ms", 42.5),
    ],
)
async def test_observation_age_requires_an_explicit_valid_clock(
    daemon_client, tmp_path, monkeypatch, stage, field, value
):
    observed = sense()
    client = mcp(daemon_client, tmp_path, monkeypatch, observed)
    try:
        if stage == "producer":
            setattr(observed, "state_age_ms" if field == "age_ms" else field, value)
        else:
            reply = await client.get_robot_state()
            reply[field] = value
            monkeypatch.setattr(client._daemon_client, "get_robot_state", lambda: reply)
        with pytest.raises(MCPError) as error:
            await client.get_robot_state()
        assert error.value.code == "STATE_PROVENANCE_UNAVAILABLE"
    finally:
        await client.aclose()


@pytest.mark.parametrize("stage", ["producer", "transport"])
@pytest.mark.parametrize(
    "target,field,value",
    [
        ("summary", "robot_id", "other"),
        ("summary", "timestamp", 122.0),
        ("summary", "source_state_id", "state_122.0"),
        ("readiness", "robot_id", "other"),
        ("readiness", "timestamp", 124.0),
        ("readiness", "source", "mock:normal"),
        ("evidence", "collector_source", "file_replay:other"),
    ],
)
async def test_readiness_must_come_from_the_same_body_sample(
    daemon_client, tmp_path, monkeypatch, stage, target, field, value
):
    observed = sense()
    summary = BodySense(
        "rh56-test",
        123.0,
        readiness=BodyReadiness(
            "rh56-test", 123.0, source="hardware:fixture", overall_status="ready"
        ),
        source_state_id="state_123.0",
        evidence={"collector_source": "hardware:fixture"},
    ).to_dict()
    observed.get_body_sense = lambda: summary
    client = mcp(daemon_client, tmp_path, monkeypatch, observed)
    try:
        reply = await client.get_robot_state()
        assert reply["readiness"]["overall_status"] == "ready"
        if stage == "transport":
            summary = reply["body_sense"]
            monkeypatch.setattr(client._daemon_client, "get_robot_state", lambda: reply)
        (summary if target == "summary" else summary[target])[field] = value
        if stage == "producer":
            result = await client.get_robot_state()
            assert result["body_sense"] == result["readiness"] == {}
            assert result["body_state"]["energy"]["battery_percent"] == 42
        else:
            with pytest.raises(MCPError) as error:
                await client.get_robot_state()
            assert error.value.code == "STATE_PROVENANCE_UNAVAILABLE"
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    "replacement",
    [
        {"readiness": {"overall_status": "ready"}},
        {"is_stale": True},
        {"age_ms": None},
        {"mode": "stale", "trust_level": "STALE"},
        {"body_sense": []},
    ],
)
async def test_transport_cannot_insert_readiness_or_invert_staleness(
    daemon_client, tmp_path, monkeypatch, replacement
):
    client = mcp(daemon_client, tmp_path, monkeypatch, sense())
    try:
        reply = await client.get_robot_state()
        monkeypatch.setattr(client._daemon_client, "get_robot_state", lambda: reply | replacement)
        with pytest.raises(MCPError) as error:
            await client.get_robot_state()
        assert error.value.code == "STATE_PROVENANCE_UNAVAILABLE"
    finally:
        await client.aclose()


@pytest.mark.parametrize("second", ["fresh", "expired", "malformed", "restart", "wrong_body", "invalid_first"])
async def test_diagnostic_expires_while_waiting_for_event_loop(tmp_path, monkeypatch, second):
    """A scan can be fresh in the RPC thread but expired after a slow host startup."""
    from rosclaw.mcp.adapters import runtime_client

    def scan(stamp):
        return {
            "robot_id": "limo",
            "daemon_instance_id": "daemon-a",
            "observation_owner": "rosclawd",
            "mode": "diagnostic",
            "execution_mode": "UNKNOWN",
            "trust_level": "DIAGNOSTIC",
            "usable_for_real_execution": False,
            "is_stale": False,
            "age_ms": 200,
            "body_sense": {},
            "readiness": {},
            "body_state": {
                "robot_id": "limo",
                "source": "ros1:limo_scan",
                "timestamp": stamp,
                "raw": {
                    "source_clock": "ros_unspecified",
                    "source_time": {"secs": stamp, "nsecs": 0},
                    "received_wall_time": stamp + 0.1,
                    "scan": {
                        "frame_id": "laser", "range_min_m": 0.1, "range_max_m": 12,
                        "nearest_return_m": 0.7, "valid_count": 1, "sample_count": 450,
                    },
                },
            },
        }

    rpc = Mock(spec=DaemonClient)
    fresh = scan(103)
    replacement = {"mode": "diagnostic"} if second == "malformed" else fresh
    first = scan(100)
    if second == "invalid_first":
        first["usable_for_real_execution"] = True
    if second == "restart":
        replacement["daemon_instance_id"] = "daemon-b"
    if second == "wrong_body":
        replacement["robot_id"] = replacement["body_state"]["robot_id"] = "other"
    rpc.get_robot_state.side_effect = [first, replacement]
    client = RuntimeClient(project_root=tmp_path, robot_id="limo", runtime_profile={}, daemon_client=rpc)
    # Times at RPC completion and after the coroutine is scheduled again.
    clock = Mock(side_effect=[100.2, 103.2, 106.2 if second == "expired" else 103.2])
    monkeypatch.setattr(runtime_client, "time", SimpleNamespace(time=clock))
    if second == "fresh":
        assert await client.get_robot_state() == fresh
    else:
        with pytest.raises(MCPError) as exc:
            await client.get_robot_state()
        assert exc.value.code == "STATE_PROVENANCE_UNAVAILABLE"
    if second == "invalid_first":
        rpc.get_robot_state.assert_called_once_with()
    else:
        assert rpc.get_robot_state.call_count == 2
        rpc.get_robot_state.assert_called_with(wait_for_first_sec=0)


@pytest.mark.parametrize(
    "stale,changed,feed_scope",
    [
        (False, False, "site"),
        (True, False, "site"),
        (False, True, "site"),
        (False, False, None),
        (False, False, "other-site"),
    ],
)
async def test_memory_replay_comparison_uses_daemon_freshness_and_binding(
    daemon_client, monkeypatch, stale, changed, feed_scope
):
    from rosclaw.daemon.receipt_feed import receipt_fact
    from rosclaw.mcp.tools import _query_physical_memory
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    rpc, runtime, _, daemon = daemon_client
    monkeypatch.setattr(daemon.service, "_receipt_feed_scope", feed_scope)
    if changed:
        monkeypatch.setattr(daemon.service, "_check_binding", Mock(side_effect=ValueError))
    runtime._sense = sense("file_replay:trajectory", stale=stale, collector="file_replay")
    runtime.robot_pack_status = {"instance_id": "rh56-test", "body_snapshot_hash": "revision"}
    monkeypatch.setattr("rosclaw.daemon.client.DaemonClient", lambda **kwargs: rpc)
    receipt = {
        "action_id": "past", "body_id": "rh56-test",
        "body_snapshot_hash": "revision", "evidence_domain": "REPLAY",
    }
    row = receipt_fact("site", "b" * 64, 1, "2026-12-01T00:00:00Z", receipt)
    read_receipts = Mock(return_value=[row])
    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "site")
    monkeypatch.setenv("ROSCLAW_MEMORY_SEEKDB_URL", "seekdb://reader@fixture/rosclaw")
    # Preserve class identity for modules imported lazily during this call.
    monkeypatch.setattr(SeekDBSQLStore, "read_receipt_facts", read_receipts)
    report = await _query_physical_memory({
        "body_id": "rh56-test", "action_id": "past", "allowed_domains": ["REPLAY"],
        "compare_current_body": True,
    })
    read_receipts.assert_called_once_with({
        "scope_id": "site", "body_id": "rh56-test", "action_id": "past", "evidence_domain": "REPLAY",
    })
    assert report["authorization_granted"] is False
    assert report["usable_for_real_execution"] is False
    assert report["hits"][0]["value"]["action_id"] == "past"
    live = report["current_body"]
    if feed_scope == "other-site":
        assert live is None
        assert "other-site" not in json.dumps(report)
        assert report["omissions"]["body"] == "CURRENT_BODY_SCOPE_MISMATCH"
        assert "compatibility" not in report["hits"][0]
        return
    assert live["is_stale"] is stale
    assert live["binding_current"] is (not changed)
    expected = (
        "CURRENT_OBSERVATION_UNAVAILABLE" if stale or changed or feed_scope is None else "MATCH"
    )
    assert report["hits"][0]["compatibility"] == expected


@pytest.mark.parametrize(
    "source,metadata",
    [
        ("file_replay:odom", {"original_source": "mock:test"}),
        ("file_replay:odom", {}),
        ("file_replay:odom", None),
        ("hardware:fixture", {"original_source": "odom"}),
    ],
)
async def test_replay_origins_cannot_disagree_with_the_wire_label(
    daemon_client, tmp_path, monkeypatch, source, metadata
):
    client = mcp(daemon_client, tmp_path, monkeypatch, sense(source))
    try:
        reply = await client.get_robot_state()
        reply["body_state"]["raw"]["replay"] = metadata
        monkeypatch.setattr(client._daemon_client, "get_robot_state", lambda: reply)
        with pytest.raises(MCPError) as error:
            await client.get_robot_state()
        assert error.value.code == "STATE_PROVENANCE_UNAVAILABLE"
    finally:
        await client.aclose()


def test_memory_read_preserves_daemon_scope_across_socket(daemon_client, monkeypatch):
    from rosclaw.memory.physical_cli import _read_current_body

    rpc, runtime, _, daemon = daemon_client
    runtime._sense = sense("file_replay:odom", collector="file_replay")
    runtime.robot_pack_status = {
        "instance_id": "rh56-test",
        "body_snapshot_hash": "body-recorded",
        "safety": {"actuation": "forbidden"},
    }
    monkeypatch.setattr("rosclaw.daemon.client.DaemonClient", lambda **_: rpc)
    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "other-site")
    assert _read_current_body(timeout_sec=1)["observation_comparable"] is False
    monkeypatch.setattr(daemon.service, "_receipt_feed_scope", "site-a")
    assert rpc.get_capability_inventory()["receipt_feed_scope"] == "site-a"
    live = _read_current_body(timeout_sec=1)
    assert live["scope_id"] == "site-a"
    assert live["evidence_domain"] == "REPLAY"
