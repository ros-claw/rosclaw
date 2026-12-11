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


MUJOCO_ENTRY_POINT = "rosclaw_sandbox_mujoco:PLUGIN"


def load_mujoco_plugin() -> SandboxPlugin:
    """Load the packaged first-party backend only when validation requests it."""
    plugin = load_packaged_plugin("mujoco", MUJOCO_ENTRY_POINT)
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


def find_packaged_plugin(name: str, target: str) -> metadata.EntryPoint:
    """Validate the installed metadata without importing the plugin."""
    distribution_name = f"rosclaw-sandbox-{name}"
    entries = metadata.entry_points(group="rosclaw.sandbox_plugins", name=name)
    if not entries:
        raise SandboxPluginError(
            "PLUGIN_MISSING", f"Install {distribution_name} for {name} verification."
        )
    if len(entries) != 1:
        raise SandboxPluginError(
            "PLUGIN_DUPLICATE", f"Multiple packages advertise the {name} backend."
        )
    (entry,) = entries
    distribution = entry.dist
    try:
        installed_name = distribution.metadata["Name"] if distribution is not None else None
    except KeyError:
        installed_name = None
    if (
        distribution is None
        or not installed_name
        or canonicalize_name(installed_name) != distribution_name
        or entry.value != target
    ):
        raise SandboxPluginError(
            "PLUGIN_UNTRUSTED", f"{name} backend has an unexpected distribution or entry point."
        )
    if distribution.version != __version__:
        raise SandboxPluginError(
            "PLUGIN_INCOMPATIBLE", f"{name} backend requires ROSClaw {distribution.version}."
        )
    return entry


def load_packaged_plugin(name: str, target: str) -> object:
    entry = find_packaged_plugin(name, target)
    try:
        return entry.load()
    except Exception as exc:
        raise SandboxPluginError(
            "PLUGIN_LOAD_FAILED", f"{name} backend could not load: {exc}"
        ) from exc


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
