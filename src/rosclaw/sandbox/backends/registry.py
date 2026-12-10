"""Fail-closed backend registry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING

from packaging.utils import canonicalize_name

from rosclaw import __version__
from rosclaw.sandbox.backends.base import SandboxBackend

if TYPE_CHECKING:
    from rosclaw.kernel import ActionExecutionResult
    from rosclaw.sandbox.sandbox_api import Sandbox


@dataclass(frozen=True)
class SandboxPlugin:
    session: type[Sandbox]
    model_zoo: Callable[[], Path]
    trajectory_backend: Callable[[Sandbox], SandboxBackend]
    run_reach: Callable[..., ActionExecutionResult]


class SandboxPluginError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def load_mujoco_plugin() -> SandboxPlugin:
    """Load the packaged first-party backend only when validation requests it."""
    entries = metadata.entry_points(group="rosclaw.sandbox_plugins", name="mujoco")
    if not entries:
        raise SandboxPluginError(
            "PLUGIN_MISSING", "Install rosclaw-sandbox-mujoco for MuJoCo verification."
        )
    if len(entries) != 1:
        raise SandboxPluginError(
            "PLUGIN_DUPLICATE", "Multiple packages advertise the MuJoCo backend."
        )
    (entry,) = entries
    distribution = entry.dist
    if (
        distribution is None
        or canonicalize_name(distribution.metadata.get("Name") or "") != "rosclaw-sandbox-mujoco"
        or entry.value != "rosclaw_sandbox_mujoco:PLUGIN"
    ):
        raise SandboxPluginError(
            "PLUGIN_UNTRUSTED", "MuJoCo backend has an unexpected distribution or entry point."
        )
    if distribution.version != __version__:
        raise SandboxPluginError(
            "PLUGIN_INCOMPATIBLE", f"MuJoCo backend requires ROSClaw {distribution.version}."
        )
    try:
        plugin = entry.load()
    except Exception as exc:
        raise SandboxPluginError(
            "PLUGIN_LOAD_FAILED", f"MuJoCo backend could not load: {exc}"
        ) from exc
    from rosclaw.sandbox.sandbox_api import Sandbox

    if not (
        isinstance(plugin, SandboxPlugin)
        and isinstance(plugin.session, type)
        and issubclass(plugin.session, Sandbox)
        and callable(plugin.model_zoo)
        and callable(plugin.trajectory_backend)
        and callable(plugin.run_reach)
    ):
        raise SandboxPluginError(
            "PLUGIN_INCOMPATIBLE", "MuJoCo backend does not implement the Sandbox contract."
        )
    return plugin


class SandboxBackendRegistry:
    def __init__(self) -> None:
        self._factories: dict[str, Callable[..., SandboxBackend]] = {}

    def register(self, name: str, factory: Callable[..., SandboxBackend]) -> None:
        normalized = name.strip().lower()
        if not normalized or not callable(factory):
            raise ValueError("A backend name and callable factory are required")
        if normalized in self._factories:
            raise ValueError(f"Sandbox backend {normalized!r} is already registered")
        self._factories[normalized] = factory

    def create(self, name: str, **kwargs: object) -> SandboxBackend:
        normalized = name.strip().lower()
        factory = self._factories.get(normalized)
        if factory is None:
            raise KeyError(f"SANDBOX_BACKEND_NOT_REGISTERED: {normalized}")
        return factory(**kwargs)

    def available(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))


def create_trajectory_backend(sandbox: Sandbox) -> SandboxBackend:
    registry = SandboxBackendRegistry()
    registry.register("mujoco", sandbox.plugin.trajectory_backend)
    return registry.create("mujoco", sandbox=sandbox)
