"""Verify one physical-memory Artifact against an already read SeekDB receipt."""

from __future__ import annotations

import asyncio
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any

from rosclaw.utils.files import parse_json_object
from rosclaw_receipts.physical import (
    FAMILY,
    SOURCE_TYPE,
    HistoricalReceipt,
    validate_powercontext_scope,
)


@dataclass(frozen=True)
class _VerifiedRevision:
    """Local viewer result after reading the Source and checking live governance."""

    item: dict[str, Any]


_LookupResult = dict[str, Any] | _VerifiedRevision
ArtifactLookup = Callable[[HistoricalReceipt, float], _LookupResult]
_MAX_BYTES = 64 * 1024


def configured_lookup() -> ArtifactLookup | None:
    """No endpoint, credential, or scope comes from the model or the stored receipt."""
    socket = os.environ.get("ROSCLAW_PC_SOCKET", "")
    scope = os.environ.get("ROSCLAW_PC_SCOPE", "")
    token = os.environ.get("ROSCLAW_PC_READ_TOKEN", "")
    if not socket or not scope or not token:
        return None

    def read(receipt: HistoricalReceipt, deadline: float) -> _LookupResult:
        validate_powercontext_scope(scope)
        if not Path(socket).is_absolute() or not re.fullmatch(r"[!-~]{1,4096}", token):
            raise ValueError("Invalid PowerContext viewer binding")
        return asyncio.run(_read_revision(socket, scope, token, receipt, deadline))

    return read


class _InvalidArtifactError(ValueError):
    """The optional link could not be verified."""

    def __init__(self, status: str = "ARTIFACT_MISMATCH") -> None:
        self.status = status
        super().__init__(status)


async def _read_revision(
    socket: str,
    scope: str,
    token: str,
    receipt: HistoricalReceipt,
    deadline: float,
) -> _LookupResult:
    import httpx2

    timeout = min(0.5, deadline - monotonic())
    if timeout <= 0:
        raise TimeoutError
    async with (
        asyncio.timeout(timeout),
        httpx2.AsyncClient(
            base_url="http://localhost",
            transport=httpx2.AsyncHTTPTransport(uds=socket, trust_env=False),
            headers={"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"},
            follow_redirects=False,
            trust_env=False,
            timeout=timeout,
        ) as client,
    ):
        # SeekDB has already identified one receipt. An action-text search can
        # select unrelated matches and requires a running search plugin host.
        path = f"/v1/scopes/{scope}/artifacts/{FAMILY}/{receipt.artifact_id}"
        async with client.stream("GET", path) as response:
            if response.status_code == 404:
                return {"results": []}
            item = await _viewer_json(response, scope)
        # ArtifactRevision returns direct references at the top level. Never
        # accept a second, contradictory lineage or infer an absent scope.
        if item.get("scope_id") != scope or "lineage" in item:
            raise _InvalidArtifactError
        item["lineage"] = {key: item.get(key) for key in ("sources", "artifacts")}
        if not _matches(item, receipt):
            raise _InvalidArtifactError
        # The artifact only names the Source. Resolve the original as this
        # viewer, then check governance last in case it changed during I/O.
        source_path = f"/v1/scopes/{scope}/sources/{SOURCE_TYPE}/{receipt.source_id}"
        async with client.stream("GET", source_path) as response:
            if response.status_code == 404:
                raise _InvalidArtifactError("SOURCE_NOT_FOUND")
            try:
                source = await _viewer_json(response, scope)
            except _InvalidArtifactError:
                raise _InvalidArtifactError("SOURCE_MISMATCH") from None
        try:
            receipt.source_position(source, scope, require_capture=True)
        except ValueError:
            raise _InvalidArtifactError("SOURCE_MISMATCH") from None

        async with client.stream("GET", f"{path}/governance") as response:
            if response.status_code == 404:
                return {"results": []}
            state = await _viewer_json(response, scope)
        ref = state.get("artifact")
        if (
            not isinstance(ref, dict)
            or type(ref.get("revision")) is not int
            or ref != {key: item[key] for key in ("family", "artifact_id", "revision")}
            or type(state.get("state_version")) is not int
            or state["state_version"] < 0
            or "merged_into_id" not in state
            or state["merged_into_id"] is not None
            or state.get("replacement_artifact_id") is not None
        ):
            raise _InvalidArtifactError
        if state.get("lifecycle_state") in ("retired", "deprecated"):
            raise _InvalidArtifactError("ARTIFACT_WITHDRAWN")
        if state.get("lifecycle_state") != "active":
            raise _InvalidArtifactError
        return _VerifiedRevision(item)


async def _viewer_json(response: Any, scope: str) -> dict[str, Any]:
    if response.status_code in (401, 403):
        raise PermissionError("PowerContext viewer access denied")
    if (
        response.status_code != 200
        or response.headers.get("content-encoding", "identity") != "identity"
    ):
        raise ValueError("PowerContext viewer response unavailable")
    content = bytearray()
    async for chunk in response.aiter_raw():
        if len(content) + len(chunk) > _MAX_BYTES:
            raise ValueError("PowerContext viewer response too large")
        content.extend(chunk)
    try:
        result = parse_json_object(bytes(content))
    except (ValueError, RecursionError):
        raise _InvalidArtifactError from None
    if result.get("scope_id", scope) != scope:
        raise _InvalidArtifactError
    return result


def _matches(item: Any, receipt: HistoricalReceipt) -> bool:
    return (
        isinstance(item, dict)
        and item.get("family") == FAMILY
        and item.get("artifact_id") == receipt.artifact_id
        and item.get("lifecycle_state", "active") == "active"
        and item.get("replacement_artifact_id") is None
        and item.get("merged_into_id") is None
        and type(item.get("revision")) is int
        and 1 <= item["revision"] < 2**63
        and item.get("lineage") == receipt.direct_lineage
        and isinstance(item.get("content"), dict)
        and item["content"].get("historical") is True
        and item["content"].get("usable_for_real_execution") is False
        and item["content"] == receipt.model_dump(mode="json")
    )


def verified_link(
    fact: dict[str, Any], lookup: ArtifactLookup, deadline: float, *, require_source: bool = False
) -> dict[str, Any]:
    """Reject mismatched, ambiguous or derived records. Never return generated text."""
    try:
        receipt = HistoricalReceipt.from_history(fact)
    except (KeyError, ValueError):
        return {"status": "UNSUPPORTED_RECEIPT"}
    try:
        response = lookup(receipt, deadline)
        matches = [response.item] if isinstance(response, _VerifiedRevision) else response.get("results")
    except _InvalidArtifactError as exc:
        return {"status": exc.status}
    except PermissionError:
        return {"status": "POWERCONTEXT_ACCESS_DENIED"}
    except TimeoutError:
        return {"status": "TIMEOUT"}
    if not isinstance(matches, list):
        return {"status": "ARTIFACT_MISMATCH"}
    if not matches:
        return {"status": "ARTIFACT_NOT_FOUND"}
    if len(matches) != 1:
        return {"status": "ARTIFACT_AMBIGUOUS"}
    item = matches[0]
    if not _matches(item, receipt):
        return {"status": "ARTIFACT_MISMATCH"}
    # A search payload can corroborate identity but cannot attest to those
    # two reads, even if the JSON itself claims to be verified.
    if require_source and not isinstance(response, _VerifiedRevision):
        return {"status": "SOURCE_UNVERIFIED"}
    return {
        "status": "FOUND",
        "link": {
            "family": FAMILY,
            "artifact_id": receipt.artifact_id,
            "revision": item["revision"],
            "source_id": receipt.source_id,
        },
    }
