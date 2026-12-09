"""Digital Twin Firewall module for ROSClaw."""

from typing import TYPE_CHECKING

from rosclaw.firewall.validator import (
    FirewallValidator,
    SafetyEnvelope,
    ValidationLayer,
    ValidationRequest,
    ValidationResponse,
    ViolationDetail,
)

if TYPE_CHECKING:
    from rosclaw.firewall.decorator import (
        DigitalTwinFirewall,
        SafetyLevel,
        SafetyViolationError,
        mujoco_firewall,
    )


def __getattr__(name: str):
    if name in {"DigitalTwinFirewall", "SafetyLevel", "SafetyViolationError", "mujoco_firewall"}:
        from rosclaw.firewall import decorator

        return getattr(decorator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "DigitalTwinFirewall",
    "SafetyLevel",
    "SafetyViolationError",
    "mujoco_firewall",
    "FirewallValidator",
    "SafetyEnvelope",
    "ValidationRequest",
    "ValidationResponse",
    "ValidationLayer",
    "ViolationDetail",
]
