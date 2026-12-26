"""Runtime receipt enums without database, SDK or plugin dependencies."""

from enum import StrEnum


class AcknowledgementStage(StrEnum):
    """Strongest acknowledgement that can be truthfully claimed."""

    REQUEST_ACCEPTED = "REQUEST_ACCEPTED"
    COMMAND_DISPATCHED = "COMMAND_DISPATCHED"
    PROTOCOL_ACKNOWLEDGED = "PROTOCOL_ACKNOWLEDGED"
    DELIVERY_INFERRED = "DELIVERY_INFERRED"
    EFFECT_OBSERVED = "EFFECT_OBSERVED"
    TASK_VERIFIED = "TASK_VERIFIED"


class ActionState(StrEnum):
    """Observable states in the physical action lifecycle."""

    PROPOSED = "PROPOSED"
    GROUNDED = "GROUNDED"
    POLICY_VALIDATED = "POLICY_VALIDATED"
    SIMULATION_VALIDATED = "SIMULATION_VALIDATED"
    AUTHORIZATION_REQUIRED = "AUTHORIZATION_REQUIRED"
    AUTHORIZED = "AUTHORIZED"
    WAITING_RESOURCE = "WAITING_RESOURCE"
    SCHEDULED = "SCHEDULED"
    REQUEST_ACCEPTED = "REQUEST_ACCEPTED"
    COMMAND_DISPATCHED = "COMMAND_DISPATCHED"
    PROTOCOL_ACKNOWLEDGED = "PROTOCOL_ACKNOWLEDGED"
    DELIVERY_INFERRED = "DELIVERY_INFERRED"
    EFFECT_OBSERVED = "EFFECT_OBSERVED"
    # Kept for parsing v1 receipts. New receipts use the precise states above.
    DISPATCHED = "DISPATCHED"
    DRIVER_ACKNOWLEDGED = "DRIVER_ACKNOWLEDGED"
    PHYSICALLY_OBSERVED = "PHYSICALLY_OBSERVED"
    TASK_VERIFIED = "TASK_VERIFIED"
    COMPLETED = "COMPLETED"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"
    ORPHANED = "ORPHANED"
    DEGRADED = "DEGRADED"


TERMINAL_ACTION_STATES = frozenset(
    {
        ActionState.COMPLETED,
        ActionState.BLOCKED,
        ActionState.FAILED,
        ActionState.CANCELLED,
        ActionState.TIMED_OUT,
        ActionState.ORPHANED,
        ActionState.DEGRADED,
    }
)


class EvidenceDomain(StrEnum):
    """Where execution evidence was produced.

    Evidence strength and evidence provenance are deliberately orthogonal.  A
    task can be verified inside a simulator without becoming hardware
    evidence.
    """

    FIXTURE = "FIXTURE"
    SIMULATION = "SIMULATION"
    REPLAY = "REPLAY"
    SHADOW = "SHADOW"
    HARDWARE = "HARDWARE"
