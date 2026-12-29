"""P5 §13.2 execution permit tests."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from rosclaw.integrations.lerobot.execution import PermitError, PermitManager
from rosclaw.integrations.lerobot.execution.permit import load_permit, save_permit

HASHES = {
    "policy_contract_hash": "sha256:policy",
    "body_hash": "sha256:body",
    "calibration_hash": "sha256:calib",
    "mapping_hash": "sha256:mapping",
    "transport_profile_hash": "sha256:transport",
}


def _issue(pm: PermitManager, **overrides):
    params = {
        "body_id": "rh56_mock",
        **HASHES,
        "operator_armed": True,
        "physical_estop_confirmed": True,
    }
    params.update(overrides)
    return pm.issue(**params)


def _validate(pm: PermitManager, permit_id: str, **overrides):
    params = {
        "body_id": "rh56_mock",
        **HASHES,
        "representation": "joint_position",
        "units": "raw_device_unit",
    }
    params.update(overrides)
    return pm.validate(permit_id, **params)


def test_permit_requires_valid_calibration() -> None:
    pm = PermitManager()
    with pytest.raises(PermitError, match="calibration_not_validated"):
        _issue(pm, calibration_status="uncalibrated")
    permit = _issue(pm, calibration_status="validated")
    assert permit.permit_id.startswith("permit_")


def test_permit_requires_operator_arm_and_estop() -> None:
    pm = PermitManager()
    with pytest.raises(PermitError, match="permit_not_armed"):
        _issue(pm, operator_armed=False)
    with pytest.raises(PermitError, match="permit_estop_unconfirmed"):
        _issue(pm, physical_estop_confirmed=False)


def test_fixture_permit_is_explicit_and_never_real_authorization() -> None:
    pm = PermitManager()

    permit = _issue(
        pm,
        execution_mode="FIXTURE",
        operator_armed=False,
        physical_estop_confirmed=False,
    )

    payload = permit.to_dict()
    assert payload["execution_mode"] == "FIXTURE"
    assert payload["trust_level"] == "SYNTHETIC"
    assert payload["usable_for_real_execution"] is False
    with pytest.raises(PermitError, match="permit_mode_mismatch"):
        _validate(pm, permit.permit_id, execution_mode="REAL")


def test_fixture_permit_persistence_roundtrip(tmp_path: Path) -> None:
    permit = _issue(
        PermitManager(),
        execution_mode="FIXTURE",
        operator_armed=False,
        physical_estop_confirmed=False,
    )

    save_permit(permit, tmp_path)
    restored = load_permit(permit.permit_id, tmp_path)

    assert restored is not None
    assert restored.execution_mode == "FIXTURE"
    assert restored.to_dict()["usable_for_real_execution"] is False


def test_permit_expires() -> None:
    pm = PermitManager()
    permit = _issue(pm, expires_in_sec=0.05)
    time.sleep(0.1)
    with pytest.raises(PermitError, match="permit_expired|permit_revoked"):
        _validate(pm, permit.permit_id)


def test_body_hash_change_revokes_permit() -> None:
    pm = PermitManager()
    permit = _issue(pm)
    with pytest.raises(PermitError, match="permit_hash_mismatch"):
        _validate(pm, permit.permit_id, body_hash="sha256:tampered")
    assert pm.is_revoked(permit.permit_id)


def test_policy_hash_change_revokes_permit() -> None:
    pm = PermitManager()
    permit = _issue(pm)
    with pytest.raises(PermitError, match="permit_hash_mismatch"):
        _validate(pm, permit.permit_id, policy_contract_hash="sha256:tampered")
    assert pm.is_revoked(permit.permit_id)


def test_mapping_hash_change_revokes_permit() -> None:
    pm = PermitManager()
    permit = _issue(pm)
    with pytest.raises(PermitError, match="permit_hash_mismatch"):
        _validate(pm, permit.permit_id, mapping_hash="sha256:tampered")
    assert pm.is_revoked(permit.permit_id)


def test_transport_hash_change_revokes_permit() -> None:
    pm = PermitManager()
    permit = _issue(pm)
    with pytest.raises(PermitError, match="permit_hash_mismatch"):
        _validate(pm, permit.permit_id, transport_profile_hash="sha256:tampered")
    assert pm.is_revoked(permit.permit_id)


def test_worker_restart_revokes_permit() -> None:
    pm = PermitManager()
    permit = _issue(pm)
    assert pm.on_worker_restart() == 1
    with pytest.raises(PermitError, match="permit_revoked"):
        _validate(pm, permit.permit_id)


def test_representation_and_unit_mismatch_blocked() -> None:
    pm = PermitManager()
    permit = _issue(pm)
    with pytest.raises(PermitError, match="permit_representation_mismatch"):
        _validate(pm, permit.permit_id, representation="cartesian_pose")
    with pytest.raises(PermitError, match="permit_unit_mismatch"):
        _validate(pm, permit.permit_id, units="radian")


def test_valid_permit_roundtrip() -> None:
    pm = PermitManager()
    permit = _issue(pm, calibration_status="validated")
    validated = _validate(pm, permit.permit_id)
    assert validated.permit_id == permit.permit_id
    assert validated.max_step_delta_raw == 30.0


@pytest.mark.parametrize(
    "field, value",
    [
        ("max_step_delta_raw", float("nan")),
        ("max_step_delta_raw", float("inf")),
        ("max_speed", -10),
        ("max_speed", True),
        ("max_force_g", -1),
        ("max_force_g", float("nan")),
        ("operator_armed", "false"),
        ("physical_estop_confirmed", "false"),
        ("expires_in_sec", -1),
        ("expires_in_sec", float("nan")),
    ],
)
def test_permit_invalid_input_is_not_coerced(field, value):
    with pytest.raises(PermitError):
        _issue(PermitManager(), **{field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("expires_at", "invalid"),
        ("expires_at", "2099-01-01T00:00:00"),
        ("expires_at_monotonic_ns", float("nan")),
        ("max_step_delta_raw", float("nan")),
        ("operator_armed", False),
        ("physical_estop_confirmed", "true"),
    ],
)
def test_malformed_persisted_permit_cannot_authorize(tmp_path, field, value):
    pm = PermitManager()
    permit = _issue(pm)
    setattr(permit, field, value)
    with pytest.raises(PermitError):
        _validate(pm, permit.permit_id)


def test_saved_permit_cannot_be_loaded_as_a_different_permit(tmp_path):
    from rosclaw.integrations.lerobot.execution.permit import load_permit_into_manager

    pm = PermitManager()
    first = _issue(pm)
    second = _issue(pm)
    path = save_permit(first, tmp_path)
    other = save_permit(second, tmp_path)
    path.write_bytes(other.read_bytes())
    restored = PermitManager()
    with pytest.raises(PermitError):
        load_permit_into_manager(first.permit_id, tmp_path, restored)
    assert restored.get(first.permit_id) is restored.get(second.permit_id) is None
