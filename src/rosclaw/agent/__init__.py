"""Project onboarding for external hosts. Keep the plugin builder stdlib-only."""

from importlib import import_module
from typing import Any

_HANDLERS = {
    "cmd_agent_init_claude_code": "init_claude_code",
    "cmd_agent_install": "install",
    "cmd_agent_doctor_claude_code": "doctor",
    "cmd_agent_test_claude_code": "test_claude_code",
}
__all__ = list(_HANDLERS)


def __getattr__(name: str) -> Any:
    if name not in _HANDLERS:
        raise AttributeError(name)
    return getattr(import_module(f"{__name__}.{_HANDLERS[name]}"), name)
