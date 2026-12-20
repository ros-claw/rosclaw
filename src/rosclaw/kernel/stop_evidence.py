"""Stop receipt checks shared by Runtime, daemon clients and the ROS bridge."""

from __future__ import annotations

from typing import Any

from rosclaw.contracts.common import fact_time_key


def _number(value: Any) -> bool:
    return type(value) in (int, float) and -1e308 <= value <= 1e308


def valid_stop_sample(result: dict[str, Any]) -> bool:
    for key in ("acknowledged", "physical_stop_observed", "timeout"):
        if key in result and type(result[key]) is not bool:
            return False
    speed = result.get("observed_velocity")
    joints = result.get("observed_joint_velocity")
    if speed is not None and not _number(speed):
        return False
    if joints is not None and (
        not isinstance(joints, list) or not joints or not all(_number(value) for value in joints)
    ):
        return False
    for key in ("execution_mode", "verification_source", "code"):
        if result.get(key) is not None and not isinstance(result[key], str):
            return False
    return True


def witnessed_stop(result: dict[str, Any], mode: str, requested_at: str, received_at: str) -> bool:
    """A driver must witness its own target in the correct domain and time window."""
    source = result.get("verification_source")
    if (
        mode not in ("REAL", "SIMULATION")
        or result.get("execution_mode") != mode
        or result.get("driver_called") is not True
        or result.get("acknowledged") is not True
        or result.get("physical_stop_observed") is not True
        or not isinstance(source, str)
        or not source.strip()
        or any(result.get(key) for key in ("timeout", "code", "error", "errors"))
        or not valid_stop_sample(result)
    ):
        return False
    if mode == "SIMULATION":
        return True
    if result.get("mode", "real") != "real" or result.get("trust_level", "OBSERVED") not in (
        "VERIFIED",
        "OBSERVED",
    ):
        return False
    # The generic protocol supplies no device-specific velocity tolerance.
    # Nonzero measurements require a qualified, body-bound verifier.
    velocities = list(result.get("observed_joint_velocity") or [])
    if result.get("observed_velocity") is not None:
        velocities.append(result["observed_velocity"])
    observed = result.get("observed_at")
    if not velocities or any(velocities) or not isinstance(observed, str):
        return False
    try:
        return (
            fact_time_key(requested_at)
            <= fact_time_key(result.get("driver_called_at", ""))
            < fact_time_key(observed)
            <= fact_time_key(result.get("driver_returned_at", ""))
            <= fact_time_key(received_at)
        )
    except (ValueError, TypeError):
        return False


def physical_stop_confirmed(receipt: dict[str, Any]) -> bool:
    """Verify each target even when an older daemon asserts a successful aggregate."""
    targets = receipt.get("targets")
    results = receipt.get("driver_results")
    if (
        not isinstance(receipt.get("request_id"), str)
        or not receipt["request_id"].strip()
        or not valid_stop_sample(receipt)
        or receipt.get("execution_mode") != "REAL"
        or receipt.get("mode") != "real"
        or receipt.get("trust_level") != "VERIFIED"
        or receipt.get("simulation_stop_observed") is not False
        or receipt.get("final_status") != "PHYSICALLY_VERIFIED"
        or receipt.get("stopped") is not True
        or receipt.get("physical_stop_observed") is not True
        or receipt.get("request_dispatched") is not True
        or receipt.get("driver_acknowledged") is not True
        or receipt.get("timeout") is not False
        or receipt.get("errors") != []
        or not isinstance(targets, list)
        or not targets
        or not all(isinstance(name, str) and name.strip() for name in targets)
        or not isinstance(results, dict)
        or len(results) != len(targets)
        or len(set(targets)) != len(targets)
        or set(targets) != results.keys()
        or receipt.get("acknowledged_drivers") != targets
        or receipt.get("unacknowledged_drivers") != []
    ):
        return False
    if not all(
        isinstance(result, dict)
        and witnessed_stop(
            result, "REAL", receipt.get("requested_at", ""), receipt.get("finished_at", "")
        )
        for result in results.values()
    ):
        return False
    summary = results[targets[0]] if len(targets) == 1 else {}
    sources = {result["verification_source"] for result in results.values()}
    return (
        receipt.get("verification_source") == ",".join(sorted(sources))
        and receipt.get("observed_velocity") == summary.get("observed_velocity")
        and receipt.get("observed_joint_velocity") == summary.get("observed_joint_velocity")
    )
