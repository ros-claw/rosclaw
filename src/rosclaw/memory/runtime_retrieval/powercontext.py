"""Verify one physical-memory Artifact against an already read SeekDB receipt."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from time import monotonic
from typing import Any

from rosclaw.memory.physical_receipt import (
    FAMILY,
    SOURCE_TYPE,
    HistoricalReceipt,
)

ArtifactLookup = Callable[[HistoricalReceipt, float], dict[str, Any]]
_MAX_BYTES = 64 * 1024


def configured_lookup() -> ArtifactLookup | None:
    """No endpoint, credential, or scope comes from the model or the stored receipt."""
    socket = os.environ.get("ROSCLAW_PC_SOCKET", "")
    scope = os.environ.get("ROSCLAW_PC_SCOPE", "")
    token = os.environ.get("ROSCLAW_PC_READ_TOKEN", "")
    if not socket or not scope or not token:
        return None

    def read(receipt: HistoricalReceipt, deadline: float) -> dict[str, Any]:
        if (
            not Path(socket).is_absolute()
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", scope)
            or not re.fullmatch(r"[!-~]{1,4096}", token)
        ):
            raise ValueError("Invalid PowerContext viewer binding")
        return asyncio.run(_search(socket, scope, token, receipt, deadline))

    return read


async def _search(
    socket: str,
    scope: str,
    token: str,
    receipt: HistoricalReceipt,
    deadline: float,
) -> dict[str, Any]:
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
        body = {
            "query": receipt.action_id,
            "filters": {"body_id": receipt.body_id, "evidence_domain": receipt.evidence_domain},
            "limit": 2,
        }
        async with client.stream(
            "POST", f"/v1/scopes/{scope}/artifacts/{FAMILY}/search", json=body
        ) as response:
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
            return dict(json.loads(content))


def verified_link(fact: dict[str, Any], lookup: ArtifactLookup, deadline: float) -> dict[str, Any]:
    """Reject mismatched, ambiguous or derived records. Never return generated text."""
    try:
        receipt = HistoricalReceipt.from_history(fact)
    except (KeyError, ValueError):
        return {"status": "UNSUPPORTED_RECEIPT"}
    try:
        matches = lookup(receipt, deadline).get("results")
    except TimeoutError:
        return {"status": "TIMEOUT"}
    if not isinstance(matches, list):
        return {"status": "ARTIFACT_MISMATCH"}
    if not matches:
        return {"status": "ARTIFACT_NOT_FOUND"}
    if len(matches) != 1:
        return {"status": "ARTIFACT_AMBIGUOUS"}
    item = matches[0]
    source_id = receipt.source_id
    # PowerContext 1.6 stable_id(family, evidence_id) used by our Artifact plugin.
    artifact_id = hashlib.sha256(f"{FAMILY}\0{receipt.evidence_id}\0".encode()).hexdigest()
    lineage = {
        "sources": [{"source_type": SOURCE_TYPE, "source_id": source_id}],
        "artifacts": [],
    }
    if (
        not isinstance(item, dict)
        or item.get("family") != FAMILY
        or item.get("artifact_id") != artifact_id
        or type(item.get("revision")) is not int
        or not 1 <= item["revision"] < 2**63
        or item.get("lineage") != lineage
        or not isinstance(item.get("content"), dict)
        or item["content"].get("historical") is not True
        or item["content"].get("usable_for_real_execution") is not False
        or item["content"] != receipt.model_dump(mode="json")
    ):
        return {"status": "ARTIFACT_MISMATCH"}
    return {
        "status": "FOUND",
        "link": {
            "family": FAMILY,
            "artifact_id": artifact_id,
            "revision": item["revision"],
            "source_id": source_id,
        },
    }
