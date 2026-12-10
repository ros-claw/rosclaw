"""Sandbox session interface and the explicit no-physics session."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

from rosclaw.sandbox.backends.registry import SandboxPlugin, SandboxPluginError, load_mujoco_plugin

logger = logging.getLogger(__name__)
SUPPORTED_MUJOCO_WORLDS = frozenset({"empty", "tabletop"})


class SandboxSession:
    def __init__(self, session_id: str):
        self.session_id = session_id


class Sandbox:
    """Open a trusted optional physics session or an unavailable/fixture session."""

    _plugin_error: SandboxPluginError | None = None
    _plugin: SandboxPlugin | None = None

    def __new__(cls, robot_id: str, world_id: str, engine: str = "mujoco", publisher: Any = None):
        session = super().__new__(cls)
        if cls is Sandbox and engine.lower() == "mujoco":
            try:
                plugin = load_mujoco_plugin()
            except SandboxPluginError as exc:
                session._plugin_error = exc
            else:
                physics_session = super().__new__(plugin.session)
                physics_session._plugin = plugin
                return physics_session
        return session

    def __init__(self, robot_id: str, world_id: str, engine: str = "mujoco", publisher: Any = None):
        self._robot_id = robot_id
        self._world_id = world_id
        self._engine = engine
        self._publisher = publisher
        self.session = SandboxSession(str(uuid.uuid4()))
        self._model: Any | None = None
        self._data: Any | None = None
        self._model_path: Path | None = None
        self._load_error: str | None = None
        self._world_metadata: dict[str, Any] = {}
        self._load_model()

    @classmethod
    def create(
        cls, robot_id: str, world_id: str, engine: str = "mujoco", publisher: Any = None
    ) -> Sandbox:
        return cls(robot_id, world_id, engine, publisher)

    def _load_model(self) -> None:
        if self._plugin_error:
            self._load_error = str(self._plugin_error)
            logger.warning("%s", self._load_error)
        else:
            self._load_error = f"Engine '{self._engine}' does not execute physics."

    @property
    def plugin(self) -> SandboxPlugin:
        if self._plugin_error:
            raise self._plugin_error
        if self._plugin is None:
            raise SandboxPluginError(
                "PLUGIN_MISSING", f"Engine '{self._engine}' has no physics backend."
            )
        return self._plugin

    def reset(self, keyframe: str | None = "home") -> None:
        return None

    def close(self) -> None:
        self._model = self._data = None

    def step(self, joint_positions: list[float]) -> dict[str, Any] | None:
        return None

    def get_state(self) -> dict[str, Any] | None:
        return None

    def get_observation(self, normalize: bool = True) -> dict[str, Any] | None:
        return None

    def resource_manifest(self) -> dict:
        return {
            "resource_id": f"robot:{self._robot_id}",
            "world_id": self._world_id,
            "loaded": False,
        }

    @property
    def load_error_code(self) -> str:
        return self._plugin_error.code if self._plugin_error else "PHYSICS_UNAVAILABLE"

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def has_physics(self) -> bool:
        return self._model is not None and self._data is not None

    @property
    def model_path(self) -> Path | None:
        return self._model_path

    @property
    def world_metadata(self) -> dict[str, Any]:
        return dict(self._world_metadata)

    @property
    def physics_model(self) -> Any | None:
        return self._model

    @property
    def physics_data(self) -> Any | None:
        return self._data
