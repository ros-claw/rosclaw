"""Wire contract for scoped physical evidence queries, independent of storage."""

from __future__ import annotations

from typing import Annotated, Literal, get_args

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    model_validator,
)
from pydantic_core import PydanticCustomError

from rosclaw.contracts.common import RECORDING_DOMAINS, fact_time_key
from rosclaw.contracts.perception import Fraction, RegionLabel
from rosclaw.contracts.receipt_fault import ReceiptFault
from rosclaw.practice.schemas import CaptureInteger

Identifier = Annotated[str, StringConstraints(min_length=1, max_length=160, pattern=r"^\S+$")]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
PracticeId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:@-]{0,127}$")]
Domain = Literal["FIXTURE", "SIMULATION", "REPLAY", "SHADOW", "HARDWARE", "UNKNOWN"]
Point = Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]
Pixel = Annotated[list[Annotated[int, Field(ge=0, lt=65535)]], Field(min_length=2, max_length=2)]


def _nanoseconds(value: object) -> object:
    # JSON consumers with binary64 numbers cannot round-trip Unix nanoseconds.
    if isinstance(value, str) and 1 <= len(value) <= 20 and value.isascii() and value.isdecimal():
        return int(value)
    return value


LogTime = Annotated[
    CaptureInteger,
    BeforeValidator(
        _nanoseconds,
        json_schema_input_type=CaptureInteger
        | Annotated[str, StringConstraints(pattern=r"^[0-9]{1,20}$")],
    ),
]


class RecordingStreams(BaseModel):
    """Discover exact observation windows in one recording, newest page first."""

    model_config = ConfigDict(strict=True, extra="forbid")
    end_ns: LogTime | None = None


class VisualReference(BaseModel):
    """One sealed event in the same sensor context as the search window."""

    model_config = ConfigDict(strict=True, extra="forbid")
    recording_id: Digest | None = None
    expected_recording_fact_sha256: Digest | None = Field(
        default=None, description="Pin the reference hit's evidence.digest_sha256, not the asset hash."
    )
    practice_id: PracticeId | None = None
    event_id: Identifier
    log_time_ns: LogTime
    max_cosine_distance: float = Field(ge=0, le=2)
    depth_uv: Pixel | None = None
    max_depth_delta_m: FiniteFloat | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def depth_constraint(self) -> VisualReference:
        if (self.recording_id is None) == (self.practice_id is None):
            raise ValueError("choose the reference recording_id or practice_id")
        if (self.depth_uv is None) != (self.max_depth_delta_m is None):
            raise ValueError("a depth constraint needs both a pixel and a tolerance in meters")
        return self


class RecordingSearch(BaseModel):
    """Select one observation expert within an exact recording context."""

    model_config = ConfigDict(strict=True, extra="forbid")

    modality: Literal["spatial", "visual", "motion-contact"]
    near_xyz_m: Point | None = Field(
        default=None, description="Required for spatial only. Center [x, y, z] in meters in the window frame."
    )
    radius_m: Annotated[FiniteFloat, Field(gt=0)] | None = Field(
        default=None, description="Required for spatial only. Positive radius in meters around near_xyz_m."
    )
    event_id: Identifier | None = Field(
        default=None, description="Local to one recording_id or practice_id. Omit during recent_recordings discovery."
    )
    log_time_ns: LogTime | None = Field(
        default=None,
        description="Raw pixels only. Pair this decimal MCAP log time with event_id and pixels_uv in one exact recording. Omit recording_window.",
    )
    similar_to: VisualReference | None = None
    object_label: RegionLabel | None = Field(
        default=None, description="Exact, case-sensitive label from a historical visual proposal."
    )
    model_sha256: Digest | None = None
    min_confidence: Fraction | None = None
    pixels_uv: list[Pixel] | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Omit for recent_recordings. After selecting a recording and visual event_id, sample zero-based [column, row] locations.",
    )

    @model_validator(mode="after")
    def check_selector(self) -> RecordingSearch:
        spatial = self.modality == "spatial"
        if any((value is not None) != spatial for value in (self.near_xyz_m, self.radius_m)):
            raise ValueError("spatial search requires a center and radius together")
        if self.pixels_uv is not None and (self.modality != "visual" or self.event_id is None):
            raise ValueError("pixel sampling requires a visual event ID")
        if self.log_time_ns is not None and (
            self.pixels_uv is None or self.object_label is not None or self.similar_to is not None
        ):
            raise ValueError("exact MCAP log time is only for raw visual pixel sampling")
        if self.object_label is not None and self.modality != "visual":
            raise ValueError("region labels require the visual modality")
        if self.similar_to is not None and (
            self.modality != "visual" or self.object_label is not None or self.event_id is not None
        ):
            raise ValueError("search by visual reference separately from labels and event readback")
        if self.object_label is None and (
            self.model_sha256 is not None or self.min_confidence is not None
        ):
            raise ValueError("model and confidence filters require an object label")
        return self


class RecordingWindow(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    start_ns: LogTime
    end_ns: LogTime
    stream_id: Identifier
    clock_id: Identifier
    clock_epoch: CaptureInteger
    frame_id: Identifier
    tf_revision: Identifier
    calibration_revision: Identifier
    map_revision: Identifier | None = Field(
        default=None, description="Required for spatial. Use the original map revision."
    )

    @model_validator(mode="after")
    def check_window(self) -> RecordingWindow:
        if self.start_ns > self.end_ns:
            raise ValueError("recording window is inverted")
        return self


class ProcedureSelector(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    skill_id: Identifier
    body_snapshot_hash: Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]


class EpisodeSearch(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    capability_id: Identifier | None = None
    fault_code: ReceiptFault | None = Field(
        default=None,
        description="Exact public primary fault, independent of final_state. Older facts may omit it.",
    )
    final_state: (
        Literal["COMPLETED", "BLOCKED", "FAILED", "CANCELLED", "TIMED_OUT", "ORPHANED", "DEGRADED"]
        | None
    ) = Field(
        default=None,
        description=(
            "Filter only when the user explicitly requires this terminal state. "
            "Omit for a fault search across outcomes. To report a state, read it from the hit."
        ),
    )
    not_before: str | None = Field(default=None, description="Inclusive ISO time with UTC offset")
    before: str | None = Field(default=None, description="Exclusive ISO time with UTC offset")
    candidate_limit: int = Field(default=20, ge=1, le=100)

    @model_validator(mode="after")
    def check_timestamp(self) -> EpisodeSearch:
        bounds = [fact_time_key(v) for v in (self.not_before, self.before) if v is not None]
        if len(bounds) == 2 and bounds[0] >= bounds[1]:
            raise ValueError("episode search requires not_before < before")
        return self


class PhysicalMemoryQuery(BaseModel):
    """Supply a body, evidence domains and at least one selector.

    Use episode_search with one execution domain to find past actions.
    The summary provides IDs, public fault_code and final_state. Read the original
    receipt only for additional detail explicitly requested.
    action_id retrieves a stored fact only. Scope comes from the operator.
    Discover recording IDs with UNKNOWN for unlabeled captures, FIXTURE for mocks.
    For a known window, omit recording_streams. Use recording_search with an exact
    recording_window on one recording_id or across recent_recordings.
    An event_id is local to one recording.
    Historical evidence cannot authorize action."""

    model_config = ConfigDict(strict=True, extra="forbid")

    body_id: Identifier
    allowed_domains: list[Domain] = Field(min_length=1, max_length=len(get_args(Domain)))
    purpose: Literal["DIAGNOSIS", "HISTORY", "PLAN"] = "DIAGNOSIS"
    action_id: Identifier | None = None
    expected_fact_sha256: Digest | None = Field(
        default=None,
        description="With action_id only, select the exact indexed fact using the hit's evidence.digest_sha256.",
    )
    include_powercontext: bool | Literal["required"] = Field(
        default=False,
        description=(
            "true checks the first action and retains independent facts. "
            "'required' returns one action only with a verified PowerContext artifact and "
            "original Source. Use action_id or episode_search with top_k=1, alone."
        ),
    )
    episode_search: EpisodeSearch | None = None
    compare_current_body: bool = False
    recent_recordings: bool = False
    practice_id: PracticeId | None = Field(
        default=None, description="Exact capture batch name within this body and scope. Use UNKNOWN or FIXTURE."
    )
    recording_id: Digest | None = None
    expected_recording_fact_sha256: Digest | None = Field(
        default=None,
        description="With recording_id or practice_id, pin this hit's evidence.digest_sha256 for readback.",
    )
    recording_streams: RecordingStreams | None = Field(
        default=None,
        description="Only to list streams in one practice_id or recording_id. Omit for recording_window, recording_search or recent_recordings.",
    )
    recording_window: RecordingWindow | None = Field(
        default=None,
        description="Omit recording_streams. To search multiple batches set recent_recordings=true and recording_search.",
    )
    recording_search: RecordingSearch | None = None
    procedure: ProcedureSelector | None = None
    max_experts: int = Field(default=3, ge=1, le=3)
    top_k: int = Field(
        default=5, ge=1, le=100, description="Use 1 for the newest episode_search match."
    )
    max_bytes: int = Field(default=16000, ge=1024, le=262144)
    timeout_ms: int = Field(default=1500, ge=1, le=5000)

    @property
    def recording_domains(self) -> tuple[str, ...]:
        return tuple(d for d in RECORDING_DOMAINS if d in self.allowed_domains)

    @model_validator(mode="after")
    def check_selectors(self) -> PhysicalMemoryQuery:
        if len(set(self.allowed_domains)) != len(self.allowed_domains):
            raise ValueError("evidence domains must be unique")
        if self.expected_fact_sha256 is not None and self.action_id is None:
            raise ValueError("a receipt digest requires an exact action_id")
        if self.include_powercontext and self.action_id is None and self.episode_search is None:
            raise ValueError("PowerContext verification requires an action_id or episode_search")
        if self.include_powercontext == "required" and (
            self.compare_current_body
            or self.recent_recordings
            or self.practice_id is not None
            or self.recording_id is not None
            or self.procedure is not None
            or (self.episode_search is not None and self.top_k != 1)
        ):
            raise ValueError("required PowerContext verification covers one action only")
        if self.action_id is not None and self.episode_search is not None:
            raise ValueError("select an exact action or an episode search")
        if (self.action_id or self.episode_search) and len(
            set(self.allowed_domains) - {"UNKNOWN"}
        ) != 1:
            raise PydanticCustomError(
                "execution_domain_count",
                "an action or episode search requires one execution evidence domain",
            )
        if self.procedure is not None and (
            self.purpose != "PLAN" or "SIMULATION" not in self.allowed_domains
        ):
            raise ValueError("procedural release requires the PLAN purpose and SIMULATION domain")
        if not (
            self.action_id
            or self.episode_search
            or self.recent_recordings
            or self.practice_id
            or self.recording_id
            or self.compare_current_body
            or self.procedure
        ):
            raise ValueError("at least one physical selector is required")
        if self.practice_id and self.recording_id:
            raise ValueError("choose practice_id or recording_id")
        if self.practice_id and not self.recording_domains:
            raise ValueError("practice_id requires UNKNOWN or FIXTURE")
        exact = self.recording_id or self.practice_id
        if self.expected_recording_fact_sha256 is not None and not exact:
            raise ValueError("a recording digest requires one recording_id or practice_id")
        if self.recent_recordings and (exact or not self.recording_domains):
            raise ValueError("recent recordings require UNKNOWN or FIXTURE and exclude exact recording IDs")
        if self.recording_window is not None and not exact:
            if not self.recent_recordings or self.recording_search is None:
                raise ValueError("a window requires a recording ID or a modality search across recent recordings")
            if self.recording_search.event_id is not None:
                raise ValueError("an event ID requires one exact recording")
        if self.recording_streams is not None and (
            not exact
            or self.recording_window is not None
            or not self.recording_domains
        ):
            raise ValueError("stream discovery requires UNKNOWN or FIXTURE, an exact recording and no window")
        if self.recording_search is not None and self.recording_search.log_time_ns is not None:
            if (
                not exact
                or self.recording_streams
                or self.recording_window
                or not self.recording_domains
            ):
                raise ValueError(
                    "raw pixels require one recording, UNKNOWN or FIXTURE and no window"
                )
        elif self.recording_search is not None:
            if self.recording_window is None:
                raise ValueError("modality search requires an exact recording window")
            if (
                self.recording_search.modality == "spatial"
                and self.recording_window.map_revision is None
            ):
                raise ValueError("spatial search requires a map revision")
        return self
