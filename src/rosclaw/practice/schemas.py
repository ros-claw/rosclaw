"""Practice data schemas for the Physical Data Flywheel Runtime.

This module defines the canonical event envelope and payload models used by
`rosclaw-practice`. All JSONL/MCAP/SeekDB events share the same envelope so
that downstream tools can query, replay, and export practices without
source-specific parsing.
"""

from __future__ import annotations

import base64
from datetime import UTC, datetime
from time import time_ns
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from rosclaw.contracts.common import fact_time_key
from rosclaw.contracts.perception import RecordedProposal, VisualEmbedding
from rosclaw.practice.ids import generate_event_id

SCHEMA_VERSION = "practice.event.v1"
CaptureId = Annotated[str, Field(min_length=1, max_length=160)]
CaptureInteger = Annotated[int, Field(strict=True, ge=0, lt=2**64)]


def utc_from_ns(timestamp_ns: int) -> str:
    seconds, fraction = divmod(timestamp_ns, 1_000_000_000)
    try:
        instant = datetime.fromtimestamp(seconds, UTC)
    except (OSError, OverflowError) as exc:
        raise ValueError("Practice timestamp out of range") from exc
    return f"{instant:%Y-%m-%dT%H:%M:%S}.{fraction:09d}Z"


def datetime_to_ns(instant: datetime) -> int:
    """Practice treats naive datetimes as UTC. Never convert through float seconds."""
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=UTC)
    delta = instant - datetime(1970, 1, 1, tzinfo=UTC)
    return ((delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds) * 1000


def utc_to_ns(value: str) -> int:
    """Normalize a recorded UTC instant without rounding away nanoseconds."""
    stamp, fraction = fact_time_key(value).split(".")
    return datetime_to_ns(datetime.fromisoformat(stamp)) + int(fraction)


class PracticeCaptureMetadata(BaseModel):
    """Optional producer evidence. Null fields have no recorded value.

    Source time and sequence belong to a stream in a named clock and epoch.
    The envelope timestamp and its recorder-assigned sequence are separate.
    Receive and persist timestamps are UTC nanoseconds when explicitly recorded.
    """

    source_timestamp_ns: Annotated[int, Field(strict=True, ge=-(2**63), lt=2**64)] | None = None
    received_timestamp_ns: CaptureInteger | None = None
    persisted_timestamp_ns: CaptureInteger | None = None
    source_sequence: CaptureInteger | None = None
    stream_id: CaptureId | None = None
    clock_id: CaptureId | None = None
    clock_epoch: CaptureInteger | None = None
    sync_error_ns: CaptureInteger | None = None
    frame_id: str | None = None
    tf_revision: CaptureId | None = None
    calibration_revision: CaptureId | None = None
    map_revision: CaptureId | None = None


class PracticeEventEnvelope(PracticeCaptureMetadata):
    """Unified envelope for every event captured by rosclaw-practice.

    Large or binary payloads should be written to files and referenced via
    ``payload_ref``; only small serializable metadata belongs in ``payload``.

    The optional ``body_id`` and ``episode_id`` fields let a single practice
    session track multiple bodies and/or episodes (e.g. RH56 left/right hand
    or repeated skill trials). ``policy_id`` links candidate/promotion events
    to a specific policy version.
    """

    schema_version: str = SCHEMA_VERSION

    practice_id: str
    session_id: str | None = None
    episode_id: str | None = None
    robot_id: str
    body_id: str | None = None

    source: Literal[
        "dds",
        "ros2",
        "camera",
        "agent",
        "provider",
        "sandbox",
        "runtime",
        "human",
        "system",
    ]
    event_type: str

    timestamp_ns: CaptureInteger = Field(default_factory=time_ns)
    timestamp_utc: str = ""
    sequence_id: int | None = None

    trace_id: str | None = None
    parent_event_id: str | None = None
    event_id: str = Field(default_factory=generate_event_id)

    task_id: str | None = None
    skill_id: str | None = None
    action_id: str | None = None
    policy_id: str | None = None
    tenant_id: str | None = Field(default=None, strict=True)
    project_id: str | None = Field(default=None, strict=True)
    site_id: str | None = Field(default=None, strict=True)

    payload: dict[str, Any] = Field(default_factory=dict)
    payload_ref: dict[str, str] = Field(default_factory=dict)

    quality: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _wire_fields(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # Existing v1 manifests and MCAP readers compare exact frame fields.
        fields = handler(self)
        for key in ("tenant_id", "project_id", "site_id"):
            if fields.get(key) is None:
                fields.pop(key, None)
        return fields

    def model_post_init(self, __context: Any) -> None:
        # Recovery requires both fields to be explicit in the original wire data.
        # Keep model_fields_set intact, including when only one time was provided.
        if "timestamp_utc" not in self.model_fields_set:
            object.__setattr__(self, "timestamp_utc", utc_from_ns(self.timestamp_ns))
        elif "timestamp_ns" not in self.model_fields_set:
            object.__setattr__(self, "timestamp_ns", self.utc_nanoseconds())

    def utc_nanoseconds(self) -> int:
        """Read the envelope UTC clock without rounding to microseconds."""
        return utc_to_ns(self.timestamp_utc)


# ---------------------------------------------------------------------------
# Payload models for individual sources (P0 mock + forward-compatible)
# ---------------------------------------------------------------------------


class JointStatePayload(BaseModel):
    model_config = ConfigDict(strict=True)

    joint_names: list[str]
    position: list[FiniteFloat | None]
    velocity: list[FiniteFloat | None] | None = None
    effort: list[FiniteFloat | None] | None = None
    temperature: list[FiniteFloat | None] | None = None
    control_mode: list[str] | None = None


class AngularVelocityPayload(BaseModel):
    model_config = ConfigDict(strict=True)

    angular_velocity_xyz: list[FiniteFloat] = Field(min_length=3, max_length=3)


class IMUPayload(AngularVelocityPayload):
    orientation_xyzw: list[float] | None = None
    linear_acceleration_xyz: list[FiniteFloat] = Field(min_length=3, max_length=3)
    covariance: dict[str, list[float]] | None = None


class FootContactPayload(BaseModel):
    model_config = ConfigDict(strict=True)

    left_contact: bool | None = None
    right_contact: bool | None = None
    left_confidence: FiniteFloat | None = Field(default=None, ge=0, le=1)
    right_confidence: FiniteFloat | None = Field(default=None, ge=0, le=1)
    left_force_n: float | None = None
    right_force_n: float | None = None
    contact_confidence: float | None = None


class OdometryPayload(BaseModel):
    frame_id: str
    child_frame_id: str
    position_xyz: list[float]
    orientation_xyzw: list[float]
    linear_velocity_xyz: list[float] | None = None
    angular_velocity_xyz: list[float] | None = None


def _decode_plane(encoded: Any, size: int) -> bytes:
    if not isinstance(encoded, str) or not encoded or len(encoded) != 4 * ((size + 2) // 3):
        raise ValueError("incorrect plane length")
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) != size:
        raise ValueError("incorrect decoded plane length")
    return raw


def decode_rgb_plane(payload: dict[str, Any]) -> bytes:
    """Read tightly packed RGB8. Never follow external references."""
    if payload.get("rgb_encoding", "rgb8") != "rgb8":
        raise ValueError("unexpected inline encoding")
    return _decode_plane(payload.get("rgb8"), payload["width"] * payload["height"] * 3)


def decode_rgbd_planes(payload: dict[str, Any]) -> tuple[bytes, bytes]:
    """A color plane alone cannot stand in for an aligned RGB-D pair."""
    if payload.get("depth_encoding", "16UC1") != "16UC1":
        raise ValueError("unexpected inline encoding")
    return decode_rgb_plane(payload), _decode_plane(
        payload.get("depth_16uc1_le"), payload["width"] * payload["height"] * 2
    )


class RGBDFramePayload(BaseModel):
    """Reference assets or carry aligned raw planes inline for sealed MCAP sampling.

    Inline RGB8 and little-endian uint16 depth use base64 in row-major order.
    Set rectified only for aligned pinhole data with [fx, fy, cx, cy] intrinsics.
    """

    camera_id: str
    width: int
    height: int
    rgb_encoding: str
    depth_encoding: str
    rgb_ref: str | None = None
    depth_ref: str | None = None
    rgb8: str | None = None
    depth_16uc1_le: str | None = None
    depth_unit_m: float | None = Field(default=None, strict=True, gt=0, allow_inf_nan=False)
    rectified: bool = Field(default=False, strict=True)
    body_revision: str | None = None
    world_revision: str | None = None
    proposal: RecordedProposal | None = None
    visual_embedding: VisualEmbedding | None = None
    camera_info_ref: str | None = None
    intrinsics: list[Annotated[float, Field(strict=True, allow_inf_nan=False)]] | None = None
    extrinsics_ref: str | None = None
    dropped_frame_count: int | None = None

    @model_validator(mode="after")
    def validate_planes(self) -> RGBDFramePayload:
        if self.rgb8 is not None or self.depth_16uc1_le is not None:
            if not (0 < self.width <= 65535 and 0 < self.height <= 65535):
                raise ValueError("invalid inline dimensions")
            decode_rgbd_planes(self.model_dump())
        elif not self.rgb_ref:
            raise ValueError("an RGB reference or inline RGB-D pair is required")
        return self


class AgentPlanPayload(BaseModel):
    task: str
    plan_id: str
    planner: str
    plan_steps: list[dict[str, Any]]
    constraints: list[str] = Field(default_factory=list)
    referenced_memory_ids: list[str] = Field(default_factory=list)
    referenced_taskcards: list[str] = Field(default_factory=list)
    decision_summary: str | None = None


class ToolCallPayload(BaseModel):
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]
    result_summary: dict[str, Any] | None = None
    status: Literal["started", "success", "failed"]
    latency_ms: float | None = None
    error: str | None = None


class ProviderOutputPayload(BaseModel):
    provider_id: str
    provider_type: str
    model: str | None = None
    route_reason: str | None = None
    input_summary: dict[str, Any] | None = None
    output_summary: dict[str, Any] | None = None
    latency_ms: float
    token_usage: dict[str, int] | None = None
    confidence: float | None = None
    status: Literal["success", "failed", "fallback"]


class SandboxDecisionPayload(BaseModel):
    decision_id: str
    action_id: str
    requested_action: dict[str, Any]
    decision: Literal["ALLOW", "MODIFY", "BLOCK"]
    modified_action: dict[str, Any] | None = None
    risk_score: float
    rules_triggered: list[str]
    simulation_ref: str | None = None
    reason: str
    policy_version: str
    latency_ms: float


class ExecutedActionPayload(BaseModel):
    action_id: str
    action_type: str
    command: dict[str, Any]
    controller: str
    start_time_ns: int
    end_time_ns: int | None = None
    status: Literal["started", "completed", "failed", "blocked"]
    pre_state_ref: str | None = None
    post_state_ref: str | None = None
    reward: float | None = None
    error_code: str | None = None
    error_message: str | None = None


class FailureLabelPayload(BaseModel):
    failure_id: str
    failure_type: str
    severity: Literal["low", "medium", "high", "critical"]
    source: Literal["auto", "human", "sandbox", "runtime", "critic"]
    related_action_id: str | None = None
    related_event_ids: list[str] = Field(default_factory=list)
    description: str
    evidence_refs: list[str] = Field(default_factory=list)
    suggested_fix: dict[str, Any] | None = None


class HumanFeedbackPayload(BaseModel):
    feedback_id: str
    feedback_type: Literal[
        "thumbs_up",
        "thumbs_down",
        "correction",
        "label",
        "takeover",
        "success_confirm",
        "safety_concern",
    ]
    rating: int | None = None
    text: str | None = None
    related_event_ids: list[str] = Field(default_factory=list)
    related_action_id: str | None = None
    operator_id: str | None = None


# ---------------------------------------------------------------------------
# Body-agnostic physical feedback / contact / failure / intervention payloads
# ---------------------------------------------------------------------------


class PhysicalFeedbackPayload(BaseModel):
    """Payload for ``physical_feedback_event``.

    Mirrors the generic ``PhysicalFeedbackFrame`` but is expressed as a Pydantic
    model so it can be validated and serialized inside a Practice event envelope.
    """

    frame_id: str
    body_id: str
    timestamp: float

    target: dict[str, float | None] = Field(default_factory=dict)
    actual: dict[str, float | None] = Field(default_factory=dict)
    position_error: dict[str, float | None] = Field(default_factory=dict)

    force_raw: dict[str, float | None] = Field(default_factory=dict)
    force_baseline: dict[str, float | None] = Field(default_factory=dict)
    force_net: dict[str, float | None] = Field(default_factory=dict)
    force_delta: dict[str, float | None] = Field(default_factory=dict)
    force_derivative: dict[str, float | None] = Field(default_factory=dict)

    current: dict[str, float | None] = Field(default_factory=dict)
    status: dict[str, Any] = Field(default_factory=dict)
    error: dict[str, Any] = Field(default_factory=dict)
    temperature: dict[str, float | None] = Field(default_factory=dict)

    primary_event: str = "unknown"
    secondary_tags: list[str] = Field(default_factory=list)
    serial_timeout: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class ContactEventPayload(BaseModel):
    """Payload for ``contact_event``.

    Represents a single inferred contact event produced by a body-specific
    detector and mapped to the generic ``ContactEvent`` semantics.
    """

    contact_id: str
    event_type: str
    confidence: float = 1.0
    dofs: list[str] = Field(default_factory=list)
    timestamp: float
    force_net: dict[str, float | None] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class FailureEventPayload(BaseModel):
    """Payload for ``failure_event``.

    A structured failure observation that can be distilled into SeekDB
    ``failures`` and linked to ``how_intervention`` records.
    """

    failure_id: str
    failure_type: str
    severity: Literal["low", "medium", "high", "critical"]
    source: Literal["auto", "human", "sandbox", "runtime", "critic"]
    description: str
    related_action_id: str | None = None
    related_event_ids: list[str] = Field(default_factory=list)
    related_contact_id: str | None = None
    evidence_refs: list[str] = Field(default_factory=list)
    suggested_fix: dict[str, Any] | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class HowInterventionPayload(BaseModel):
    """Payload for ``how_intervention_event``.

    Captures the compensating action taken in response to a failure, e.g.
    increasing force setpoint, backing off, or switching pose.
    """

    intervention_id: str
    failure_id: str
    episode_id: str | None = None
    description: str
    action_taken: dict[str, Any]
    outcome: Literal["pending", "resolved", "partial", "failed"] = "pending"
    before_state_ref: str | None = None
    after_state_ref: str | None = None
    evidence_refs: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CandidatePolicyPayload(BaseModel):
    """Payload for ``candidate_policy_event``.

    Records a candidate policy discovered during practice (e.g. an OK-contact
    pose found by asymmetric search) along with the evidence that supports it.
    """

    candidate_id: str
    policy_id: str | None = None
    skill_id: str | None = None
    policy_type: str
    policy_params: dict[str, Any] = Field(default_factory=dict)
    evidence_refs: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    promoted: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PromotionResultPayload(BaseModel):
    """Payload for ``promotion_result_event``.

    Records the outcome of a promotion gate evaluation. ``passed`` indicates
    whether the candidate policy can be promoted to the active policy set.
    """

    promotion_id: str
    candidate_id: str
    policy_id: str
    passed: bool
    gate_name: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    failures: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    promoted_policy_ref: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EpisodeSummaryPayload(BaseModel):
    """Payload for ``episode_summary_event``.

    Aggregates an episode into a compact summary that can be written to the
    catalog and distilled into SeekDB without re-parsing the full JSONL.
    """

    episode_id: str
    session_id: str | None = None
    body_id: str | None = None
    skill_id: str | None = None
    policy_id: str | None = None
    outcome: Literal["success", "failure", "partial", "unknown"] = "unknown"
    success: bool | None = None
    failure_labels: list[str] = Field(default_factory=list)
    event_count: int = 0
    contact_event_distribution: dict[str, int] = Field(default_factory=dict)
    primary_event_distribution: dict[str, int] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    artifact_refs: dict[str, str] = Field(default_factory=dict)


class BodyCognitionPayload(BaseModel):
    """Payload for ``body_cognition_event``.

    Distilled body knowledge such as force-model updates, thermal limits, or
    sim2real deltas. Can be written both as an artifact and as a Practice event.
    """

    body_id: str
    cognition_id: str
    cognition_type: str
    data: dict[str, Any] = Field(default_factory=dict)
    source_event_ids: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Sim2RealDeltaPayload(BaseModel):
    """Payload for ``sim2real_delta_event``.

    Captures a measured delta between simulation expectation and real-body
    observation for one or more DOFs.
    """

    delta_id: str
    body_id: str
    dofs: list[str] = Field(default_factory=list)
    sim_value: dict[str, float | None] = Field(default_factory=dict)
    real_value: dict[str, float | None] = Field(default_factory=dict)
    delta: dict[str, float | None] = Field(default_factory=dict)
    unit: str = ""
    source_event_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class HardwareTransportErrorPayload(BaseModel):
    """Payload for ``hardware_transport_error``.

    Records a low-level transport failure (USB/serial/CH340 drop, EIO,
    re-enumeration, lock conflict, etc.) so the Practice flywheel can
    distinguish hardware-link failures from policy failures.
    """

    transport: str
    port: str | None = None
    health_state: str = "UNKNOWN"
    errno: int | None = None
    errno_name: str | None = None
    description: str
    action: str = "stop_motion_and_require_manual_ack"
    dmesg_excerpt: str | None = None
    related_action_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
