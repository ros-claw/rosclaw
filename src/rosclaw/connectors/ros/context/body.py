"""Read static connector bindings from the already compiled, matching Body."""

from rosclaw.body.registry import BodyRegistryError
from rosclaw.body.resolver import BodyResolver


def configured_ros_body(robot_id: str, expected_hash: str | None = None) -> dict:
    resolver = BodyResolver(body_id=robot_id)
    if not resolver.effective_body_path.exists():
        raise ValueError("compiled Body is missing")
    try:
        effective = resolver.get_effective_body(recompile_if_stale=False)
    except (BodyRegistryError, ValueError) as exc:
        raise ValueError(f"compiled Body does not match the mission binding: {exc}") from exc
    actual_hash = effective.effective_body_hash
    if expected_hash is not None and actual_hash != expected_hash:
        raise ValueError("compiled Body hash does not match the mission binding")
    return {
        "effective_body_hash": actual_hash,
        "frames": effective.frames,
        "action_observation_requirements": effective.provider_interfaces.get(
            "ros_action_observation_requirements", {}
        ),
        "observation_contracts": effective.provider_interfaces.get("ros_observation_contracts", {}),
        "ros_capability_bindings": effective.provider_interfaces.get("ros_capability_bindings", {}),
    }
