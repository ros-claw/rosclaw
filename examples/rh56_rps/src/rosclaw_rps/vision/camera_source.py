"""Camera frame source abstractions."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np

from ..gesture_schema import CameraFrame


class CameraSource(ABC):
    @abstractmethod
    def read(self) -> CameraFrame | None: ...

    @abstractmethod
    def release(self) -> None: ...


class MockCameraSource(CameraSource):
    """Returns blank frames for mock mode."""

    def __init__(self, width: int = 640, height: int = 480):
        self.width = width
        self.height = height

    def read(self) -> CameraFrame | None:
        return CameraFrame(
            color=np.zeros((self.height, self.width, 3), dtype=np.uint8),
            timestamp=time.time(),
        )

    def release(self) -> None:
        pass


def build_camera_source(config: dict) -> CameraSource:
    if config.get("source", "mock") != "mock":
        raise ValueError("Only mock frames are available in the example")
    return MockCameraSource(
        width=int(config.get("width", 640)), height=int(config.get("height", 480))
    )
