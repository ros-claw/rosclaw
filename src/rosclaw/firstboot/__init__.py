"""Keep workspace path resolution independent of the interactive wizard."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .wizard import run_firstboot

__all__ = ["run_firstboot"]


def __getattr__(name: str) -> Any:
    if name == "run_firstboot":
        from .wizard import run_firstboot

        return run_firstboot
    raise AttributeError(name)
