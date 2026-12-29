"""Evaluate frame-bound region proposals from a configured physical model."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
from time import monotonic_ns, time_ns
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator
from yaml import YAMLError, safe_load

from rosclaw.contracts.common import canonical_json
from rosclaw.contracts.perception import (
    Digest,
    Fraction,
    ModelContract,
    ModelIdentity,
    ModelName,
    ObservationScope,
    Region,
    RegionLabel,
)
from rosclaw.core.async_utils import run_sync
from rosclaw.provider.core.errors import ManifestValidationError, RuntimeAdapterError
from rosclaw.provider.core.manifest import ProviderManifest
from rosclaw.provider.runtimes.http_runtime import HTTPDependencyError, HTTPRuntime
from rosclaw.robot_pack.store import RobotPackStore, RobotPackStoreError

_CAPABILITY = "perception.regions"
_MAX_MANIFEST_BYTES = 64 * 1024
_MAX_IMAGE_CHARS = 4 * 1024 * 1024
_MAX_REQUEST_BYTES = _MAX_IMAGE_CHARS + 16 * 1024
_MAX_RESPONSE_BYTES = 64 * 1024


class _ModelDescriptor(ModelContract):
    model: ModelIdentity
    scope: ObservationScope
    worker_revision: ModelName | None = None
    timeout_ms: int = Field(ge=1, le=30000)
    max_age_ms: int = Field(ge=1, le=60000)
    output_validity_ms: int | None = Field(default=None, ge=1, le=60000)
    min_confidence: Fraction


class _ModelRequest(ModelContract):
    schema_version: Literal["rosclaw.model-request.v1"]
    request_id: ModelName
    captured_at_ns: int = Field(gt=0)
    scope: ObservationScope
    image_base64: str = Field(min_length=1, max_length=_MAX_IMAGE_CHARS)
    labels: list[RegionLabel] = Field(min_length=1, max_length=16)

    @field_validator("image_base64")
    @classmethod
    def valid_base64(cls, image: str) -> str:
        base64.b64decode(image, validate=True)
        return image


class _ModelReply(ModelContract):
    schema_version: Literal["rosclaw.model-response.v1"]
    request_digest: Digest
    model: ModelIdentity
    worker_revision: ModelName | None = None
    status: Literal["ok", "ood"]
    regions: list[Region] = Field(max_length=64)


async def _evaluate(
    endpoint: str,
    descriptor: _ModelDescriptor,
    request: _ModelRequest,
    request_digest: str,
    timeout_ms: int,
) -> tuple[str | None, dict | None, dict | None]:
    expires_ns = request.captured_at_ns + descriptor.max_age_ms * 1_000_000
    if request.scope != descriptor.scope:
        return "MODEL_SCOPE_MISMATCH", None, None
    started_ns = monotonic_ns()
    now_ns = time_ns()
    if not request.captured_at_ns <= now_ns < expires_ns:
        return "MODEL_OBSERVATION_STALE", None, None
    freshness_deadline_ns = started_ns + (expires_ns - now_ns)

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
        raw = await runtime.invoke(request.model_dump())
    except RuntimeAdapterError as exc:
        code = {
            RuntimeAdapterError.KIND_TIMEOUT: "MODEL_TIMEOUT",
            RuntimeAdapterError.KIND_INVALID_RESPONSE: "MODEL_OUTPUT_INVALID",
        }.get(exc.kind, "MODEL_ENDPOINT_FAILED")
        return code, None, None
    except HTTPDependencyError:
        return "MODEL_PROVIDER_UNAVAILABLE", None, None
    except RuntimeError:
        return "MODEL_ENDPOINT_FAILED", None, None
    finally:
        await runtime.stop()

    try:
        reply = _ModelReply.model_validate(raw)
    except ValueError:
        required = {name for name, field in _ModelReply.model_fields.items() if field.is_required()}
        bound = (
            required <= raw.keys() <= _ModelReply.model_fields.keys()
            and raw.get("schema_version") == "rosclaw.model-response.v1"
            and raw.get("request_digest") == request_digest
            and raw.get("model") == descriptor.model.model_dump()
            and (
                descriptor.worker_revision is None
                or raw.get("worker_revision") == descriptor.worker_revision
            )
        )
        return "MODEL_OUTPUT_INVALID", raw if bound else None, None
    if reply.request_digest != request_digest:
        return "MODEL_REQUEST_MISMATCH", None, None
    if reply.model != descriptor.model:
        return "MODEL_IDENTITY_MISMATCH", None, None
    if (
        descriptor.worker_revision is not None
        and reply.worker_revision != descriptor.worker_revision
    ):
        return "MODEL_WORKER_MISMATCH", None, None
    issued_at_ns = time_ns()
    finished_ns = monotonic_ns()
    if finished_ns >= freshness_deadline_ns or not now_ns <= issued_at_ns < expires_ns:
        return "MODEL_OBSERVATION_STALE", raw, None
    # A ready response can win the race with the HTTP timeout callback.
    if finished_ns - started_ns >= timeout_ms * 1_000_000:
        return "MODEL_TIMEOUT", None, None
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
    valid_until_ns = expires_ns
    if descriptor.output_validity_ms is not None:
        valid_until_ns = min(expires_ns, issued_at_ns + descriptor.output_validity_ms * 1_000_000)
    return (
        None,
        raw,
        {
            "units": "normalized_xyxy",
            "request_digest": request_digest,
            "scope": request.scope.model_dump(),
            "capture_timestamp_ns": request.captured_at_ns,
            "issued_at_ns": issued_at_ns,
            "valid_until_ns": valid_until_ns,
            "regions": regions,
        },
    )


def _rgb_binding(encoded: str) -> dict | None:
    """Identify lossless input pixels without changing the v1 endpoint payload."""
    from PIL import Image

    data = base64.b64decode(encoded, validate=True)
    # Pillow also exposes 16-bit truecolor PNG as RGB after dropping low bits.
    if not data.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR") or data[24:26] != b"\x08\x02":
        return None
    try:
        with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
            if (
                image.mode != "RGB"
                or image.is_animated
                or image.width * image.height > 4_194_304
                or max(image.size) > 65535
                or image.getexif().get(274, 1) != 1
            ):
                return None
            return {
                "sha256": hashlib.sha256(data).hexdigest(),
                "rgb8_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                "width": image.width,
                "height": image.height,
            }
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None


def _read_bounded_file(path: str, limit: int) -> bytes:
    source = Path(path)
    if not source.is_file():
        raise ValueError("Expected a regular file")
    with source.open("rb") as stream:
        content = stream.read(limit + 1)
    if len(content) > limit:
        raise ValueError("File exceeds byte budget")
    return content


def _infer_physical_model(
    args: argparse.Namespace, result: dict
) -> tuple[str | None, dict | None, dict | None]:
    policy = None
    if args.robot_pack is not None:
        try:
            pack, pack_manifest = RobotPackStore().resolve_installed(args.robot_pack)
        except (OSError, RobotPackStoreError, ValueError):
            return "MODEL_PACK_INVALID", None, None
        if pack.ref != args.robot_pack:
            return "MODEL_PACK_INVALID", None, None
        result["robot_pack"] = {"ref": pack.ref, "manifest_digest": pack.manifest_digest}
        policy = pack_manifest.physical_model_policy
        if policy is None:
            return "MODEL_PACK_POLICY_MISSING", None, None

    try:
        manifest_bytes = _read_bounded_file(args.manifest, _MAX_MANIFEST_BYTES)
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        result["provider_manifest_sha256"] = manifest_sha256
        if policy is not None and policy.provider_manifest_sha256 != manifest_sha256:
            return "MODEL_PACK_PROVIDER_MISMATCH", None, None
        manifest_data = safe_load(manifest_bytes.decode("utf-8"))
        if not isinstance(manifest_data, dict):
            raise ValueError("Expected a provider manifest mapping")
        manifest = ProviderManifest.from_dict(manifest_data)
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
        return "MODEL_DESCRIPTOR_INVALID", None, None

    if policy is not None:
        descriptor = descriptor.model_copy(
            update={
                "timeout_ms": min(descriptor.timeout_ms, policy.timeout_ms),
                "max_age_ms": min(descriptor.max_age_ms, policy.max_age_ms),
                "min_confidence": max(descriptor.min_confidence, policy.min_confidence),
            }
        )
    timeout_ms = min(descriptor.timeout_ms, args.timeout_sec * 1000)
    result.update(
        provider=manifest.name,
        model=descriptor.model.model_dump(),
        timeout_ms=timeout_ms,
        max_age_ms=descriptor.max_age_ms,
        min_confidence=descriptor.min_confidence,
    )
    try:
        content = _read_bounded_file(args.input, _MAX_REQUEST_BYTES)
        request = _ModelRequest.model_validate_json(content)
    except (OSError, ValueError):
        return "MODEL_INPUT_INVALID", None, None
    request_digest = hashlib.sha256(canonical_json(request.model_dump()).encode()).hexdigest()
    result.update(request_id=request.request_id, request_digest=request_digest)
    if args.dry_run:
        return "MODEL_DRY_RUN", None, None
    image = _rgb_binding(request.image_base64)
    code, raw, proposal = run_sync(
        _evaluate(manifest.runtime.endpoint, descriptor, request, request_digest, timeout_ms)
    )
    if proposal is not None and raw is not None:
        proposal["provenance"] = {
            "provider_manifest_sha256": manifest_sha256,
            "robot_pack": result["robot_pack"],
            "model": result["model"],
            "worker_revision": descriptor.worker_revision,
            "response_sha256": hashlib.sha256(canonical_json(raw).encode()).hexdigest(),
            "ood_status": "unknown",
            **({"image": image} if image else {}),
        }
    return code, raw, proposal


def cmd_provider_infer_physical_model(args: argparse.Namespace) -> int:
    """Run the configured HTTP perception model under its proposal policy."""
    started = monotonic_ns()
    result: dict = {
        "capability": _CAPABILITY,
        "executable": False,
        "requires_guard": True,
        "robot_pack": None,
    }
    code, raw, proposal = _infer_physical_model(args, result)
    if code == "MODEL_PROVIDER_UNAVAILABLE":
        result["hint"] = (
            "Cannot import aiohttp. Install rosclaw[provider] for this ROSClaw version "
            "in the same Python environment."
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
