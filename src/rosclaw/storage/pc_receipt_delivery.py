"""Deliver committed receipt references to the PowerContext 1.6 Source API."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

from rosclaw.memory.physical_receipt import SOURCE_TYPE, ReceiptLocator
from rosclaw.storage.fact_delivery import bind_destination

TARGET = "powercontext_receipt_sources"
_MAX_RESPONSE_BYTES = 64 * 1024
SourceRequest = Callable[[str, str, dict | None], tuple[int, Any]]


def bind_powercontext(outbox_path: Path, socket: Path, scope: str, local_scope: str) -> None:
    if not scope or len(scope) > 256 or scope != scope.strip() or not scope.isprintable():
        raise ValueError("PowerContext needs an explicit scope ID")
    bind_destination(outbox_path, f"{socket}\0{scope}\0{local_scope}", "PowerContext")


class PowerContextReceiptDelivery:
    def __init__(self, scope: str, request: SourceRequest) -> None:
        self._scope = scope
        self._request = request
        self._collection = f"/v1/scopes/{quote(scope, safe='')}/sources"

    def deliver(self, payload: dict) -> str:
        locator = ReceiptLocator.model_validate(
            {key: value for key, value in payload.items() if key != "idempotency_key"}
        )
        source_id = locator.source_id
        if payload.get("idempotency_key", source_id) != source_id:
            raise ValueError("PowerContext Source idempotency key differs from locator")
        content = locator.model_dump(mode="json")
        exact = f"{self._collection}/{SOURCE_TYPE}/{source_id}"
        status, record = self._request("GET", exact, None)
        if status == 404:
            status, record = self._request(
                "POST", self._collection, {"source_type": SOURCE_TYPE, "content": content}
            )
            if status == 409:
                status, record = self._request("GET", exact, None)
        if status not in {200, 201}:
            message = f"PowerContext receipt Source request returned HTTP {status}"
            if status in {408, 424, 429} or 500 <= status < 600:
                raise OSError(message)
            if status in {401, 403, 422}:
                raise ValueError(message)
            raise RuntimeError(message)
        expected = {
            "scope_id": self._scope,
            "source_type": SOURCE_TYPE,
            "source_id": source_id,
        }
        if not isinstance(record, dict) or any(record.get(k) != v for k, v in expected.items()):
            raise ValueError("PowerContext Source acknowledgement has a different identity")
        try:
            body = record["content"]
            observed = ReceiptLocator.model_validate(body["payload"]["locator"])
            projections = body.get("projections", [])
            if "projections" in body and projections != [
                {"key": {"name": SOURCE_TYPE, "version": "1"}, "value": content}
            ]:
                raise ValueError("Conflicting Source projection")
        except (KeyError, TypeError, ValueError):
            raise ValueError("Invalid PowerContext Source acknowledgement") from None
        if observed != locator or type(record.get("position")) is not int or record["position"] < 1:
            raise ValueError("PowerContext Source acknowledgement has a different locator")
        return str(record["position"])


@contextmanager
def open_powercontext(
    socket: Path, scope: str, token: str
) -> Iterator[PowerContextReceiptDelivery]:
    try:
        import httpx2
    except ImportError:
        raise RuntimeError("Install rosclaw[powercontext] for receipt Source delivery") from None
    with httpx2.Client(
        base_url="http://localhost",
        transport=httpx2.HTTPTransport(uds=str(socket)),
        headers={"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"},
        follow_redirects=False,
        trust_env=False,
        timeout=4,
    ) as client:

        def request(method: str, path: str, payload: dict | None) -> tuple[int, Any]:
            try:
                deadline = time.monotonic() + 4
                with client.stream(method, path, json=payload) as response:
                    if response.status_code not in {200, 201}:
                        return response.status_code, None
                    if response.headers.get("content-encoding", "identity") != "identity":
                        raise ValueError(
                            "PowerContext Source acknowledgement uses an unexpected encoding"
                        )
                    content = bytearray()
                    for chunk in response.iter_raw():
                        if time.monotonic() >= deadline:
                            raise TimeoutError("PowerContext Source acknowledgement timed out")
                        if len(content) + len(chunk) > _MAX_RESPONSE_BYTES:
                            raise ValueError(
                                "PowerContext Source acknowledgement exceeded its limit"
                            )
                        content.extend(chunk)
                    return response.status_code, json.loads(content)
            except httpx2.TransportError:
                raise OSError("PowerContext Source transport is unavailable") from None
            except (UnicodeError, json.JSONDecodeError):
                raise ValueError("Invalid PowerContext Source acknowledgement") from None

        yield PowerContextReceiptDelivery(scope, request)
