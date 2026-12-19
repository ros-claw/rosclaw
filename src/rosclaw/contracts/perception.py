"""Shared wire types for the physical model provider and sealed camera observations."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

ModelName = Annotated[str, StringConstraints(min_length=1, max_length=160)]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
RegionLabel = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
Fraction = Annotated[float, Field(ge=0, le=1)]


class ModelContract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class ModelIdentity(ModelContract):
    id: ModelName
    version: ModelName
    artifact_sha256: Digest
    framework: ModelName
    device: ModelName


class ObservationScope(ModelContract):
    body_revision: ModelName
    calibration_revision: ModelName
    world_revision: ModelName
    frame_id: ModelName


class Region(ModelContract):
    label: RegionLabel
    box: list[Fraction] = Field(min_length=4, max_length=4)
    confidence: Fraction

    @field_validator("box")
    @classmethod
    def ordered_box(cls, box: list[float]) -> list[float]:
        left, top, right, bottom = box
        if left >= right or top >= bottom:
            raise ValueError("Region must have positive area")
        return box


class PixelIdentity(ModelContract):
    width: int = Field(gt=0, le=65535)
    height: int = Field(gt=0, le=65535)
    rgb8_sha256: Digest


class InputImage(PixelIdentity):
    sha256: Digest


class VisualEmbedding(PixelIdentity):
    """Features attached to one captured frame by an external model worker."""

    model: ModelIdentity
    preprocessing_sha256: Digest
    scope: ObservationScope
    source_timestamp_ns: int = Field(ge=-(2**63), lt=2**64)
    vector: list[float] = Field(min_length=1, max_length=4096)

    @field_validator("vector")
    @classmethod
    def check_norm(cls, vector: list[float]) -> list[float]:
        if not 0 < math.hypot(*vector) < math.inf:
            raise ValueError("expected finite nonzero visual features")
        return vector


class ProposalSource(ModelContract):
    image: InputImage
    provider_manifest_sha256: Digest
    model: ModelIdentity
    worker_revision: ModelName | None
    robot_pack: dict[str, str] | None
    response_sha256: Digest
    ood_status: Literal["unknown"]


class RecordedProposal(ModelContract):
    """Historical inference only. An observation label never establishes physical truth."""

    units: Literal["normalized_xyxy"]
    request_digest: Digest
    scope: ObservationScope
    capture_timestamp_ns: int = Field(gt=0)
    issued_at_ns: int
    valid_until_ns: int
    regions: list[Region] = Field(min_length=1, max_length=64)
    provenance: ProposalSource

    @model_validator(mode="after")
    def check_timeline(self) -> RecordedProposal:
        if not self.capture_timestamp_ns <= self.issued_at_ns < self.valid_until_ns:
            raise ValueError("inconsistent historical proposal timeline")
        return self
