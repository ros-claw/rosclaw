"""Truthful, pluggable sandbox simulation backends."""

from rosclaw.sandbox.backends.base import (
    BackendCapabilities,
    CompiledScenario,
    ReplayReport,
    RolloutRequest,
    ScenarioSpec,
    TrajectorySimulationReceipt,
)
from rosclaw.sandbox.backends.fixture import FixtureBackend
from rosclaw.sandbox.backends.registry import SandboxBackendRegistry, create_trajectory_backend


def __getattr__(name):
    if name == "MujocoCpuBackend":
        from rosclaw.sandbox.backends.registry import load_mujoco_plugin

        return load_mujoco_plugin().trajectory_backend
    raise AttributeError(name)

__all__ = [
    "BackendCapabilities",
    "CompiledScenario",
    "FixtureBackend",
    "MujocoCpuBackend",
    "ReplayReport",
    "RolloutRequest",
    "SandboxBackendRegistry",
    "ScenarioSpec",
    "TrajectorySimulationReceipt",
    "create_trajectory_backend",
]
