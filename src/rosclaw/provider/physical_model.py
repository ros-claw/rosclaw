"""Evaluate frame-bound region proposals from a configured physical model."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
from time import monotonic_ns, time_ns
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator
from yaml import YAMLError

from rosclaw.contracts.common import canonical_json
from rosclaw.core.async_utils import run_sync
from rosclaw.provider.core.errors import ManifestValidationError, RuntimeAdapterError
from rosclaw.provider.core.manifest import ProviderManifest
from rosclaw.provider.runtimes.http_runtime import HTTPRuntime

_CAPABILITY = "perception.regions"
_MAX_IMAGE_CHARS = 4 * 1024 * 1024
_MAX_REQUEST_BYTES = _MAX_IMAGE_CHARS + 16 * 1024
_MAX_RESPONSE_BYTES = 64 * 1024
_Identifier = Annotated[str, StringConstraints(min_length=1, max_length=160)]
_Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
_Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
_Fraction = Annotated[float, Field(ge=0, le=1)]


class _Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class _ModelIdentity(_Contract):
    id: _Identifier
    version: _Identifier
    artifact_sha256: _Digest
    framework: _Identifier
    device: _Identifier


class _ObservationScope(_Contract):
    body_revision: _Identifier
    calibration_revision: _Identifier
    world_revision: _Identifier
    frame_id: _Identifier


class _ModelDescriptor(_Contract):
    model: _ModelIdentity
    scope: _ObservationScope
    timeout_ms: int = Field(ge=1, le=30000)
    max_age_ms: int = Field(ge=1, le=60000)
    min_confidence: _Fraction


class _ModelRequest(_Contract):
    schema_version: Literal["rosclaw.model-request.v1"]
    request_id: _Identifier
    captured_at_ns: int = Field(gt=0)
    scope: _ObservationScope
    image_base64: str = Field(min_length=1, max_length=_MAX_IMAGE_CHARS)
    labels: list[_Label] = Field(min_length=1, max_length=16)

    @field_validator("image_base64")
    @classmethod
    def valid_base64(cls, image: str) -> str:
        base64.b64decode(image, validate=True)
        return image


class _Region(_Contract):
    label: _Label
    box: list[_Fraction] = Field(min_length=4, max_length=4)
    confidence: _Fraction

    @field_validator("box")
    @classmethod
    def ordered_box(cls, box: list[float]) -> list[float]:
        left, top, right, bottom = box
        if left >= right or top >= bottom:
            raise ValueError("Region must have positive area")
        return box


class _ModelReply(_Contract):
    schema_version: Literal["rosclaw.model-response.v1"]
    request_digest: _Digest
    model: _ModelIdentity
    status: Literal["ok", "ood"]
    regions: list[_Region] = Field(max_length=64)


async def _evaluate(
    endpoint: str, descriptor: _ModelDescriptor, request: _ModelRequest, timeout_ms: int
) -> tuple[str | None, dict | None, dict | None]:
    expires_ns = request.captured_at_ns + descriptor.max_age_ms * 1_000_000
    if request.scope != descriptor.scope:
        return "MODEL_SCOPE_MISMATCH", None, None
    started_ns = monotonic_ns()
    now_ns = time_ns()
    if not request.captured_at_ns <= now_ns < expires_ns:
        return "MODEL_OBSERVATION_STALE", None, None
    freshness_deadline_ns = started_ns + (expires_ns - now_ns)

    payload = request.model_dump()
    digest = hashlib.sha256(canonical_json(payload).encode()).hexdigest()
    runtime = HTTPRuntime(
        name=descriptor.model.id,
        endpoint=endpoint,
        timeout_sec=timeout_ms / 1000,
        retries=0,
        allow_redirects=False,
        max_response_bytes=_MAX_RESPONSE_BYTES,
    )
    try:
        await runtime.start()
        raw = await runtime.invoke(payload)
    except RuntimeAdapterError as exc:
        code = {
            RuntimeAdapterError.KIND_TIMEOUT: "MODEL_TIMEOUT",
            RuntimeAdapterError.KIND_INVALID_RESPONSE: "MODEL_OUTPUT_INVALID",
        }.get(exc.kind, "MODEL_ENDPOINT_FAILED")
        return code, None, None
    except RuntimeError:
        return "MODEL_ENDPOINT_FAILED", None, None
    finally:
        await runtime.stop()

    try:
        reply = _ModelReply.model_validate(raw)
    except ValueError:
        bound = (
            raw.keys() == _ModelReply.model_fields.keys()
            and raw.get("schema_version") == "rosclaw.model-response.v1"
            and raw.get("request_digest") == digest
            and raw.get("model") == descriptor.model.model_dump()
        )
        return "MODEL_OUTPUT_INVALID", raw if bound else None, None
    if reply.request_digest != digest:
        return "MODEL_REQUEST_MISMATCH", None, None
    if reply.model != descriptor.model:
        return "MODEL_IDENTITY_MISMATCH", None, None
    if (
        monotonic_ns() >= freshness_deadline_ns
        or not request.captured_at_ns <= time_ns() < expires_ns
    ):
        return "MODEL_OBSERVATION_STALE", raw, None
    if reply.status == "ood":
        return "MODEL_OUT_OF_DISTRIBUTION", raw, None
    if any(region.label not in request.labels for region in reply.regions):
        return "MODEL_OUTPUT_INVALID", raw, None
    regions = [
        region.model_dump()
        for region in reply.regions
        if region.confidence >= descriptor.min_confidence
    ]
    if not regions:
        return "MODEL_CONFIDENCE_TOO_LOW", raw, None
    return (
        None,
        raw,
        {
            "units": "normalized_xyxy",
            "scope": request.scope.model_dump(),
            "capture_timestamp_ns": request.captured_at_ns,
            "valid_until_ns": expires_ns,
            "regions": regions,
        },
    )


def cmd_provider_infer_physical_model(args: argparse.Namespace) -> int:
    """Run the configured HTTP perception model with the manifest's proposal policy."""
    started = monotonic_ns()
    result: dict = {"capability": _CAPABILITY, "executable": False, "requires_guard": True}
    try:
        manifest = ProviderManifest.from_yaml(args.manifest)
        endpoint = urlsplit(manifest.runtime.endpoint)
        if (
            manifest.type != "physical_model"
            or not manifest.supports_capability(_CAPABILITY)
            or manifest.safety.executable is not False
            or manifest.safety.requires_guard is not True
            or manifest.runtime.backend != "http"
            or endpoint.scheme not in ("http", "https")
            or not endpoint.hostname
            or endpoint.username is not None
            or endpoint.fragment
            or args.timeout_sec <= 0
        ):
            raise ValueError("Expected a configured proposal-only HTTP endpoint")
        descriptor = _ModelDescriptor.model_validate(manifest.extra.get("physical_model"))
        if manifest.runtime.device != descriptor.model.device:
            raise ValueError("Model device must match the declared runtime device")
    except (AttributeError, OSError, TypeError, ValueError, YAMLError, ManifestValidationError):
        code, raw, proposal = "MODEL_DESCRIPTOR_INVALID", None, None
    else:
        timeout_ms = min(descriptor.timeout_ms, args.timeout_sec * 1000)
        result.update(
            provider=manifest.name, model=descriptor.model.model_dump(), timeout_ms=timeout_ms
        )
        source = Path(args.input)
        try:
            if not source.is_file():
                raise ValueError("Expected a regular file")
            with source.open("rb") as stream:
                content = stream.read(_MAX_REQUEST_BYTES + 1)
            if len(content) > _MAX_REQUEST_BYTES:
                raise ValueError("Model input exceeds byte budget")
            request = _ModelRequest.model_validate_json(content)
        except (OSError, ValueError):
            code, raw, proposal = "MODEL_INPUT_INVALID", None, None
        else:
            result["request_id"] = request.request_id
            if args.dry_run:
                code, raw, proposal = "MODEL_DRY_RUN", None, None
            else:
                code, raw, proposal = run_sync(
                    _evaluate(manifest.runtime.endpoint, descriptor, request, timeout_ms)
                )
    result.update(
        status="blocked" if code else "ok",
        error_code=code,
        latency_ms=(monotonic_ns() - started) // 1_000_000,
        raw=raw,
        proposal=proposal,
    )
    output = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(output + "\n", encoding="utf-8")
    print(output)
    return 1 if code else 0
