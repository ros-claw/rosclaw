"""Adapt ROSClaw observation input into a worker observation dict.

The output follows LeRobot-style flat keys:

- ``task``: optional text task description.
- ``observation.state``: list of floats.
- ``observation.images.<name>``: path to image file on disk.

This module must not import torch or lerobot.

P4 contract semantics:

- State order must be deterministic. If ``state`` is a list, ``state_names`` or
  an explicit ``ObservationContract`` must be supplied to name/order the joints.
- A mapping uses contract order or explicit names, never insertion order.
- Flat LeRobot vectors may already be in policy order.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rosclaw.integrations.lerobot.contracts.observation import (
    ObservationContract,
    validate_joint_names,
)


@dataclass(frozen=True)
class AdaptedObservation:
    """One policy input and the corresponding joint order for trace channels."""

    worker: dict[str, Any]
    names: list[str] | None
    indices: list[int] | None
    source: dict[str, Any]


def adapt_observation_for_worker(
    input_data: dict[str, Any],
    contract: ObservationContract | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert a ROSClaw provider input dict into a worker observation dict.

    Supported ``input_data`` shapes:

    1. LeRobot-style flat dict::

        {
          "task": "pick the red cube",
          "observation.state": [0.1, 0.2, ...],
          "observation.images.front": "/tmp/front.jpg"
        }

    2. ROSClaw nested dict with explicit state names::

        {
          "observation": {
            "task": "pick the red cube",
            "state": [0.1, 0.2, ...],
            "state_names": ["joint_a", "joint_b"],
            "images": {"front": "/tmp/front.jpg"}
          }
        }

    Raises:
        ValueError: if state ordering/naming cannot be determined.
        FileNotFoundError: if a referenced image file does not exist.
    """
    if isinstance(contract, dict):
        contract = ObservationContract.from_dict(contract)
    return adapt_observation(input_data, contract).worker


def adapt_observation(
    input_data: dict[str, Any], contract: ObservationContract | None = None
) -> AdaptedObservation:
    observation = input_data.get("observation", input_data)
    if not isinstance(observation, dict):
        raise ValueError(f"Expected observation dict, got {type(observation).__name__}")
    if observation is not input_data and any(
        k in input_data for k in ("state", "observation.state", "state_names")
    ):
        raise ValueError("Conflicting outer and nested joint input")
    base_dir_raw = input_data.get("_base_dir") or observation.get("_base_dir")
    base_dir = Path(base_dir_raw) if base_dir_raw else None

    out: dict[str, Any] = {}

    # Task
    task = observation.get("task", input_data.get("task", ""))
    if task:
        out["task"] = str(task)

    # State: support both flat and nested keys.
    state, names, indices = _extract_state(observation, contract)
    if state is not None:
        out["observation.state"] = state

    # Images: support flat keys and nested images dict.
    images = _extract_images(observation)
    for name, path in images.items():
        image_path = Path(path)
        if base_dir is not None and not image_path.is_absolute():
            image_path = base_dir / image_path
        if not image_path.is_file():
            raise FileNotFoundError(f"Observation image not found: {image_path}")
        out[f"observation.images.{name}"] = str(image_path.resolve())

    return AdaptedObservation(out, names, indices, observation)


def _extract_state(
    observation: dict[str, Any],
    contract: ObservationContract | None,
) -> tuple[list[float] | None, list[str] | None, list[int] | None]:
    flat = "observation.state" in observation
    if flat and "state" in observation:
        raise ValueError("Conflicting state and observation.state inputs")
    feature = contract.get_state_feature() if contract else None
    if not flat and "state" not in observation:
        if feature and feature.required:
            raise ValueError("Missing required observation.state")
        return None, None, None

    state = observation["observation.state" if flat else "state"]
    expected = contract.get_state_names() if contract else None
    declared = (
        validate_joint_names(observation["state_names"]) if "state_names" in observation else None
    )
    names = expected or declared
    indices = None
    if isinstance(state, dict) and not flat:
        if names is None:
            raise ValueError("Dictionary state requires state_names or an ObservationContract")
        if any(name not in state for name in names):
            raise ValueError("State is missing expected joints")
        values = [state[name] for name in names]
    elif isinstance(state, list):
        if names is None and not flat:
            raise ValueError("State list has no state_names or ObservationContract")
        if names and len(state) != len(names):
            raise ValueError("State length does not match joint names")
        values = state
    else:
        raise ValueError("Expected a state vector or a joint mapping")

    if declared and expected:
        if set(declared) != set(expected):
            raise ValueError("State names do not match the ObservationContract")
        positions = {name: i for i, name in enumerate(declared)}
        indices = [positions[name] for name in expected]
        if isinstance(state, list):
            values = [state[i] for i in indices]
    if not values or (feature and feature.shape and feature.shape != [len(values)]):
        raise ValueError("Unexpected observation.state shape")
    if any(type(v) not in (int, float) or not abs(v) <= 3.4028234e38 for v in values):
        raise ValueError("Expected finite float32 joint values")
    return [float(v) for v in values], names, indices


def _extract_images(observation: dict[str, Any]) -> dict[str, str]:
    images: dict[str, str] = {}

    # Flat keys.
    for key, value in observation.items():
        if key.startswith("observation.images."):
            name = key.split(".", 2)[2]
            images[name] = str(value)

    # Nested dict.
    nested = observation.get("images")
    if isinstance(nested, dict):
        for name, path in nested.items():
            if name not in images:
                images[name] = str(path)

    return images
