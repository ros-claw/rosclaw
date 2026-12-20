"""Software RH56 hand interface for recorded demonstrations."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

from ..gesture_schema import HandTelemetry

_MOCK_DOF_NAMES = ("little", "ring", "middle", "index", "thumb", "thumb_rot")


class HandController(ABC):
    """Interface for a dexterous hand controller."""

    @abstractmethod
    def move_to_gesture(
        self, gesture_name: str, angles: list[int], speed: int, force: int
    ) -> bool: ...

    @abstractmethod
    def read_telemetry(self) -> HandTelemetry: ...

    @abstractmethod
    def safe_open(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...


class MockHandController(HandController):
    """Software-only hand controller for mock rounds."""

    def __init__(self, initial_angles: list[int] | None = None):
        self._angles = list(initial_angles) if initial_angles else [1000] * 6
        self._last_gesture = "ready"
        self._connected = True

    def move_to_gesture(self, gesture_name: str, angles: list[int], speed: int, force: int) -> bool:
        self._angles = list(angles)
        self._last_gesture = gesture_name
        return True

    def read_telemetry(self) -> HandTelemetry:
        return HandTelemetry(
            timestamp=time.time(),
            angle_actual={name: self._angles[i] for i, name in enumerate(_MOCK_DOF_NAMES)},
            angle_set={name: self._angles[i] for i, name in enumerate(_MOCK_DOF_NAMES)},
        )

    def safe_open(self) -> None:
        self._angles = [1000] * 6
        self._last_gesture = "error"

    def close(self) -> None:
        self._connected = False


def build_hand_controller(config: dict) -> HandController:
    if config.get("controller", "mock") != "mock":
        raise ValueError("Only mock hands are available in the example")
    return MockHandController()
