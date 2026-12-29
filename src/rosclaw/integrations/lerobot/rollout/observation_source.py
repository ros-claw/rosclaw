"""Observation sources for proposal-only and shadow rollouts."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from rosclaw.integrations.lerobot.contracts import ObservationContract
from rosclaw.integrations.lerobot.contracts.observation import validate_joint_names
from rosclaw.sense.interface import SenseInterface

FEEDBACK_CHANNELS = (
    "observation.force",
    "observation.current",
    "observation.temperature",
    "observation.status",
)


class ObservationSource(ABC):
    """Abstract source of observations for a rollout loop."""

    @abstractmethod
    def get_observation(self, step_index: int) -> dict[str, Any] | None:
        """Return the observation dict for the given step, or None if exhausted."""

    @abstractmethod
    def is_exhausted(self, step_index: int) -> bool:
        """Return True when no more observations are available."""

    def close(self) -> None:
        """Release any resources."""
        return None


class FixtureObservationSource(ObservationSource):
    """Load observations from a JSON fixture file.

    Supported shapes:
    - A list of observation dicts.
    - A dict with ``observations`` key containing a list.
    - A list of Practice events from a proposal trace. Only validated
      observations can contribute joints. Other events are not observations.
    """

    def __init__(self, fixture_path: str | Path) -> None:
        self.fixture_path = Path(fixture_path)
        raw = json.loads(self.fixture_path.read_text(encoding="utf-8"))
        items = raw.get("observations", [raw]) if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            raise ValueError("Expected a list of observations")
        self.observations: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("Expected an observation object")
            obs = self._extract_observation(item)
            if obs is not None:
                obs.setdefault("_base_dir", str(self.fixture_path.parent))
                self.observations.append(obs)
        if not self.observations:
            raise ValueError(f"No observations found in fixture: {self.fixture_path}")

    @staticmethod
    def _extract_observation(item: dict[str, Any]) -> dict[str, Any] | None:
        if "event_type" not in item:
            return item
        if item["event_type"] != "rollout.observation.validated":
            return None
        payload = item.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("Invalid observation event")
        snapshot = payload.get("snapshot", payload.get("observation"))
        if not isinstance(snapshot, dict):
            raise ValueError("Missing observation snapshot")
        if "features" not in snapshot:
            return snapshot
        features = snapshot["features"]
        state = features.get("observation.state") if isinstance(features, dict) else None
        if not isinstance(state, dict) or state.get("valid") is not True:
            raise ValueError("Missing or invalid recorded joint state")
        # Never substitute replay time or event publication time for capture.
        obs = {
            "observation.state": state.get("values"),
            "task": snapshot.get("task", ""),
            "captured_at_monotonic_ns": state.get(
                "captured_at_monotonic_ns", snapshot.get("captured_at_monotonic_ns")
            ),
        }
        if "names" in state:
            obs["state_names"] = state["names"]
        for key in FEEDBACK_CHANNELS:
            if key not in features:
                continue
            channel = features[key]
            if (
                not isinstance(channel, dict)
                or channel.get("valid") is not True
                or channel.get("names") != state.get("names")
            ):
                raise ValueError(f"Invalid or misaligned recorded feedback: {key}")
            obs[key] = channel.get("values")
        return obs

    def get_observation(self, step_index: int) -> dict[str, Any] | None:
        if step_index < 0 or step_index >= len(self.observations):
            return None
        return self.observations[step_index]

    def is_exhausted(self, step_index: int) -> bool:
        return step_index >= len(self.observations)


class BodyObservationSource(ObservationSource):
    """Read live joint positions from the effective body via SenseInterface.

    The observation is returned as a LeRobot-style flat dict:
    ``{"observation.state": [...], "task": "..."}``.  Joint ordering follows
    the provided ``ObservationContract`` state names, falling back to the body
    joint order.
    """

    def __init__(
        self,
        robot_id: str = "rosclaw_default",
        collector: str = "mock",
        scenario: str = "normal",
        contract: ObservationContract | dict[str, Any] | None = None,
        body_joint_names: list[str] | None = None,
    ):
        self.robot_id = robot_id
        self.interface = SenseInterface(
            robot_id=robot_id,
            collector=collector,
            scenario=scenario,
        )
        self.interface.initialize()
        self.contract: ObservationContract | None = None
        if isinstance(contract, dict):
            self.contract = ObservationContract.from_dict(contract)
        else:
            self.contract = contract
        self.body_joint_names = body_joint_names or []

    def get_observation(self, step_index: int) -> dict[str, Any] | None:
        state = self.interface.get_body_state()
        if state.robot_id != self.robot_id:
            raise ValueError("Observation belongs to a different robot")
        names = self.contract.get_state_names() if self.contract else None
        names = validate_joint_names(names or self.body_joint_names or list(state.joints))
        joint_positions: list[float] = []
        for name in names:
            joint = state.joints.get(name)
            pos = joint.get("position_rad") if isinstance(joint, dict) else getattr(joint, "position_rad", None)
            if not isinstance(pos, (int, float)) or isinstance(pos, bool) or not abs(pos) <= 3.4028234e38:
                raise ValueError(f"Missing or invalid position for joint {name!r}")
            joint_positions.append(float(pos))
        observation: dict[str, Any] = {
            "observation.state": joint_positions,
            "state_names": list(names),
            "task": "",
        }
        # Forward local monotonic evidence supplied by the producer. BodyState's
        # wall timestamp and the time we retrieved it cannot establish freshness.
        if isinstance(state.raw, dict) and "captured_at_monotonic_ns" in state.raw:
            observation["captured_at_monotonic_ns"] = state.raw["captured_at_monotonic_ns"]
        return observation

    def is_exhausted(self, step_index: int) -> bool:
        return False

    def close(self) -> None:
        self.interface.stop()
