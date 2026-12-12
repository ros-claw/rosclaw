"""Public imports. Leave control-plane implementations unloaded in client processes."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from rosclaw.core.event_bus import Event, EventBus, EventPriority
from rosclaw.core.lifecycle import LifecycleMixin, LifecycleState

if TYPE_CHECKING:
    from rosclaw.core.runtime import Runtime, RuntimeConfig


def __getattr__(name: str) -> Any:
    if name in ("Runtime", "RuntimeConfig"):
        return getattr(import_module(".runtime", __name__), name)
    raise AttributeError(name)


__all__ = [
    "EventBus",
    "Event",
    "EventPriority",
    "Runtime",
    "RuntimeConfig",
    "LifecycleState",
    "LifecycleMixin",
]
