"""Shared transport for the optional Know and How clients."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from http.client import IncompleteRead
from typing import Any

from .feedback_adapter import FeedbackRejectedError, feedback_ack

# A reference conflict requires a fresh presentation. Retrying the original
# use is reserved for ambiguous delivery or temporary service failures.
REFERENCE_REJECTED = frozenset({401, 403, 404, 409, 410})


class ServiceUnavailableError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # Never forward service credentials or accept another endpoint's policy decision.
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


class ServiceClient:
    error: type[ServiceUnavailableError]

    def __init__(self, base_url: str, *, api_key: str = "", timeout: float = 15.0) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("Service URL must use http:// or https://")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._opener = urllib.request.build_opener(_NoRedirect())

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> bytes:
        headers = {"Accept": "application/json"}
        body = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload, ensure_ascii=False).encode()
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        request = urllib.request.Request(
            f"{self.base_url}{path}", data=body, headers=headers, method=method
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                raw = response.read(10_000_001)
                if len(raw) > 10_000_000 or response.length:
                    raise self.error("invalid service response size")
                return raw
        except urllib.error.HTTPError as exc:
            exc.close()
            raise self.error(f"{method} failed with HTTP {exc.code}", status=exc.code) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
            raise self.error(f"{method} failed: {type(exc).__name__}") from exc

    def _feedback(self, path: str, payload: dict[str, Any]) -> bool:
        try:
            raw = self._request("POST", path, payload)
        except ServiceUnavailableError as exc:
            if exc.status in REFERENCE_REJECTED:
                raise FeedbackRejectedError("feedback permission or source unavailable") from exc
            raise
        ack = json.loads(raw)
        return feedback_ack(ack.get("created") if isinstance(ack, dict) else None)
