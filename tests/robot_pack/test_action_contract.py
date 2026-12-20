"""Validate the signed input schema at each entry to the physical control plane."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

from rosclaw.kernel.contracts import (
    ActionEnvelope,
    EvidenceLevel,
    ExecutionMode,
    VerificationPolicy,
    pack_action_blocker,
)
from rosclaw.robot_pack.catalog import RobotPackCatalog
from rosclaw.robot_pack.runtime_loader import (
    RobotPackRuntimeError,
    _load_capability_descriptors,
    validate_daemon_loader_contract,
)
from rosclaw.robot_pack.schema import RobotPackManifest

ID = "camera.capture_rgbd"
BODY = {"instance_id": "rs", "body_snapshot_hash": "abc"}
INPUT = {
    "type": "object",
    "properties": {"serial": {"type": "string"}},
    "additionalProperties": False,
}


def _descriptor():
    return {
        "supported_modes": ["REAL"],
        "input_schema": INPUT,
        "required_evidence": "PHYSICALLY_OBSERVED",
    }


def _action(**arguments):
    return ActionEnvelope(
        actor_id="agent",
        agent_framework="test",
        session_id="session",
        body_id="rs",
        body_snapshot_hash="abc",
        execution_mode=ExecutionMode.REAL,
        capability_id=ID,
        arguments=arguments,
        verification_policy=VerificationPolicy(required_evidence=EvidenceLevel.PHYSICALLY_OBSERVED),
    )


def test_installed_descriptors_validate_all_declared_modes_without_opening_devices():
    from types import SimpleNamespace

    from tests.robot_pack.test_runtime_loader import (
        _limo_action,
        _limo_navigation_action,
        _limo_speech_action,
        _limo_tone_action,
    )

    for pack, actions in (
        ("realsense", [_action()]),
        (
            "limo",
            [
                factory(SimpleNamespace(**BODY))
                for factory in (
                    _limo_action,
                    _limo_navigation_action,
                    _limo_tone_action,
                    _limo_speech_action,
                )
            ],
        ),
    ):
        root = RobotPackCatalog().resolve(pack).root
        manifest = RobotPackManifest.from_path(root / "robot-pack.yaml")
        descriptors = _load_capability_descriptors(manifest, root)
        for action in actions:
            for mode in descriptors[action.capability_id]["supported_modes"]:
                action.execution_mode = ExecutionMode(mode)
                assert pack_action_blocker(action, BODY, descriptors) is None
                action.arguments["undeclared"] = True
                assert (
                    pack_action_blocker(action, BODY, descriptors)[0]
                    == "ROBOT_PACK_ARGUMENTS_INVALID"
                )
                del action.arguments["undeclared"]


@pytest.mark.parametrize(
    "schema",
    [
        None,
        [],
        {},
        {"type": "array"},
        {"type": "object", "properties": {"serial": {"type": "bad"}}},
        {"type": "object", "$ref": "urn:test:offline"},
        {"type": "object", "properties": {"serial": {"pattern": "."}}},
        {"type": "object", "additionalProperties": True},
        *[
            {**INPUT, "properties": {"serial": child}}
            for child in (
                {},
                {"title": "description only"},
                {"type": ["string", "object"]},
                {"type": "array"},
                {"type": ["array", "integer"]},
                {"type": "array", "items": {}},
                {"type": "array", "items": {"type": ["null", "object"]}},
            )
        ],
        {
            "type": "object",
            "properties": {"a": {"type": "object", "properties": {}}},
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {"a": {"$ref": "urn:test:offline"}},
            "additionalProperties": False,
        },
        {"type": "object", "description": "x" * 65536, "additionalProperties": False},
    ],
)
def test_malformed_or_open_contract_cannot_be_used(schema):
    descriptor = {**_descriptor(), "input_schema": schema}
    assert (
        pack_action_blocker(_action(), BODY, {ID: descriptor})[0] == "ROBOT_PACK_CONTRACT_INVALID"
    )


def test_closed_arrays_and_typed_unions_preserve_their_element_contract():
    schema = {
        **INPUT,
        "properties": {
            "serial": {
                "type": ["array", "null"],
                "items": {"type": ["integer", "string"]},
            },
        },
    }
    descriptors = {ID: {**_descriptor(), "input_schema": schema}}
    for value in (None, ["id", 42]):
        assert pack_action_blocker(_action(serial=value), BODY, descriptors) is None
    for value in ([True], [{}], [1.0]):
        error = pack_action_blocker(_action(serial=value), BODY, descriptors)
        assert error is not None and error[0] == "ROBOT_PACK_ARGUMENTS_INVALID"


def test_malformed_signed_input_rejected_at_load(copied_pack: Path):
    manifest = RobotPackManifest.from_path(copied_pack / "robot-pack.yaml")
    component = next(c for c in manifest.components if c.kind == "capability")
    path = copied_pack / component.path
    content = yaml.safe_load(path.read_bytes())
    content["input"]["properties"]["serial"] = {"$ref": "urn:test:offline"}
    path.write_text(yaml.safe_dump(content))
    component.digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(RobotPackRuntimeError, match="Invalid signed descriptor"):
        _load_capability_descriptors(manifest, copied_pack)


def test_manifest_and_executor_cannot_disagree_on_required_evidence(builtin_pack_root):
    manifest = RobotPackManifest.from_path(builtin_pack_root / "robot-pack.yaml")
    manifest.capabilities[0].required_evidence = "REQUESTED"
    assert not validate_daemon_loader_contract(manifest)[0]


def test_manifest_and_descriptor_must_agree_on_required_evidence(copied_pack):
    manifest = RobotPackManifest.from_path(copied_pack / "robot-pack.yaml")
    manifest.capabilities[0].required_evidence = "REQUESTED"
    with pytest.raises(RobotPackRuntimeError, match="Invalid signed descriptor"):
        _load_capability_descriptors(manifest, copied_pack)


@pytest.mark.parametrize(
    "field,bad",
    [("timeout_sec", True), ("timeout_sec", "1"), ("fail_closed", "false"), ("fail_closed", 1)],
)
def test_verification_policy_rejects_noncanonical_wire_types(field, bad):
    with pytest.raises((ValueError, TypeError)):
        VerificationPolicy.from_dict({field: bad})


def test_schema_cache_cannot_outlive_contract_change_or_leak_input():
    descriptor = {
        **_descriptor(),
        "input_schema": {
            "type": "object",
            "properties": {"serial": {"type": "string"}},
            "additionalProperties": False,
        },
    }
    action = _action(serial="private-device")
    assert pack_action_blocker(action, BODY, {ID: descriptor}) is None
    descriptor["input_schema"]["properties"]["serial"]["maxLength"] = 2
    code, message = pack_action_blocker(action, BODY, {ID: descriptor})
    assert code == "ROBOT_PACK_ARGUMENTS_INVALID" and "private-device" not in message


@pytest.mark.parametrize(
    "field,bad",
    [
        ("verification_policy", []),
        ("arguments", []),
        ("arguments", [["serial", "first"], ["serial", "second"]]),
    ],
)
def test_wire_objects_cannot_be_silently_normalized(field, bad):
    with pytest.raises((ValueError, TypeError)):
        ActionEnvelope.from_dict({**_action().to_dict(), field: bad})


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), False, pytest.param(2**11000, id="oversized")],
)
def test_pack_number_must_be_representable(value):
    descriptor = {
        **_descriptor(),
        "input_schema": {
            "type": "object",
            "properties": {"serial": {"type": "number"}},
            "additionalProperties": False,
        },
    }
    assert (
        pack_action_blocker(_action(serial=value), BODY, {ID: descriptor})[0]
        == "ROBOT_PACK_ARGUMENTS_INVALID"
    )
