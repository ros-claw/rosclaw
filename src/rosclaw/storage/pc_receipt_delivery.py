"""Deliver committed receipt references to the PowerContext 1.6 Source API."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from rosclaw.storage.fact_delivery import bind_destination, destination_binding, private_queue
from rosclaw.storage.outbox import OutboxStore
from rosclaw.utils.files import parse_json_object
from rosclaw_receipts.physical import SOURCE_TYPE, ReceiptLocator, validate_powercontext_scope

TARGET = "powercontext_receipt_sources"
_MAX_RESPONSE_BYTES = 64 * 1024
SourceRequest = Callable[[str, str, dict | None], tuple[int, Any]]


def bind_powercontext(outbox_path: Path, socket: Path, scope: str, local_scope: str) -> None:
    validate_powercontext_scope(scope)
    bind_destination(outbox_path, f"{socket}\0{scope}\0{local_scope}", "PowerContext")


class ReceiptHandoff:
    """Keep the last durable Source enqueue in both spools under their delivery locks.

    A single SQL worker enqueues the locator, advances the Source spool first,
    then acknowledges the same checkpoint locally before marking SQL delivered.
    A crash can leave the Source spool exactly one checkpoint ahead.
    """

    def __init__(self, sql: OutboxStore, queue: OutboxStore, *, fresh: bool) -> None:
        self.sql = sql
        self.queue = queue
        self._identity = self._binding()
        self._resume(fresh=fresh)

    def _binding(self) -> str:
        pair = []
        for store in (self.sql, self.queue):
            info = private_queue(store.path, create=False).stat()
            path = private_queue(destination_binding(store.path), create=False)
            if path.stat().st_size != 64:
                raise ValueError("Invalid PowerContext handoff destination")
            pair.append((info.st_dev, info.st_ino, path.read_text(encoding="ascii")))
        return hashlib.sha256(json.dumps(pair).encode()).hexdigest()

    def _resume(self, *, fresh: bool = False) -> str:
        primary = self.sql.checkpoint(TARGET)
        source = self.queue.checkpoint(TARGET)
        error = "PowerContext handoff changed or incomplete. Replay the feed into a fresh queue"
        if source is None:
            if primary is not None or not fresh:
                raise ValueError(error)
            self.queue.advance_checkpoint(TARGET, self._identity, None)
            source = (self._identity, None)
        current, previous = source
        if previous is None:
            if current != self._identity:
                raise ValueError(error)
        elif not re.fullmatch(self._identity + r":[0-9a-f]{64}", current):
            raise ValueError(error)
        if primary != source:
            saved = primary[0] if primary is not None else None
            expected = hashlib.sha256(saved.encode()).hexdigest() if saved is not None else None
            if previous != expected:
                raise ValueError(error)
            self.sql.advance_checkpoint(TARGET, current, saved)
        return current

    def enqueue(
        self,
        target: str,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        entity_type: str,
        entity_id: str,
    ) -> str:
        if target != TARGET or self._identity != self._binding():
            raise ValueError("PowerContext handoff changed during delivery")
        previous = self._resume()
        record = self.queue.enqueue(
            target,
            payload,
            idempotency_key=idempotency_key,
            entity_type=entity_type,
            entity_id=entity_id,
        )
        current = self._identity + ":" + hashlib.sha256((previous + record).encode()).hexdigest()
        self.queue.advance_checkpoint(TARGET, current, previous)
        self.sql.advance_checkpoint(TARGET, current, previous)
        return record


class PowerContextReceiptDelivery:
    def __init__(self, scope: str, request: SourceRequest) -> None:
        validate_powercontext_scope(scope)
        self._scope = scope
        self._request = request
        self._collection = f"/v1/scopes/{scope}/sources"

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
        if status != 404:
            return str(self._position(locator, status, record))
        # A missing route or scope is also an HTTP 404. Only absence of
        # the exact Source permits creation, including after an uncertain POST.
        error = record.get("error") if isinstance(record, dict) else None
        if not isinstance(error, dict) or error.get("code") != "source_not_found":
            raise ValueError("PowerContext did not confirm Source absence")
        status, record = self._request(
            "POST", self._collection, {"source_type": SOURCE_TYPE, "content": content}
        )
        submitted = None
        if status != 409:
            try:
                return str(self._position(locator, status, record))
            except ValueError:
                if status not in {200, 201}:
                    raise
                # Only compact creation responses may omit capture metadata.
                # Check all supplied fields before reading the persisted Source.
                submitted = self._position(locator, status, record, require_capture=False)
        stored = self._position(locator, *self._request("GET", exact, None))
        if submitted is not None and stored != submitted:
            raise ValueError("PowerContext Source acknowledgement changed position")
        return str(stored)

    def _position(
        self, locator: ReceiptLocator, status: int, record: object, *, require_capture: bool = True
    ) -> int:
        if status not in {200, 201}:
            message = f"PowerContext receipt Source request returned HTTP {status}"
            if status in {408, 424, 429} or 500 <= status < 600:
                raise OSError(message)
            if status in {401, 403, 422}:
                raise ValueError(message)
            raise RuntimeError(message)
        try:
            return locator.source_position(record, self._scope, require_capture=require_capture)
        except ValueError:
            raise ValueError("Invalid PowerContext Source acknowledgement") from None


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
                    if response.status_code not in {200, 201, 404, 409}:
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
                    if response.status_code == 409:
                        # Conflicts never acknowledge a write. Reconcile via exact GET.
                        return response.status_code, None
                    return response.status_code, parse_json_object(bytes(content))
            except httpx2.TransportError:
                raise OSError("PowerContext Source transport is unavailable") from None
            except (ValueError, RecursionError):
                raise ValueError("Invalid PowerContext Source acknowledgement") from None

        yield PowerContextReceiptDelivery(scope, request)
