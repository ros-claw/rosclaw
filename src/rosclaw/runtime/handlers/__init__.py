"""Load the built-in camera and navigation handlers via their decorators."""

from __future__ import annotations

from rosclaw.runtime.handlers import camera, navigation
from rosclaw.runtime.plugin import get_runtime_plugin

__all__ = ["get_runtime_plugin", "camera", "navigation"]
