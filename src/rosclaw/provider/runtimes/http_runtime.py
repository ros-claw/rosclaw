"""HTTP Runtime Adapter."""

import asyncio
import json
from typing import Any

from rosclaw.provider.core.errors import RuntimeAdapterError
from rosclaw.provider.runtimes.base import RuntimeAdapter


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


class HTTPDependencyError(RuntimeError):
    """The optional HTTP client could not be imported."""


class HTTPRuntime(RuntimeAdapter):
    """Async HTTP runtime adapter using aiohttp."""

    def __init__(
        self,
        name: str,
        endpoint: str,
        timeout_sec: float = 30.0,
        retries: int = 1,
        headers: dict[str, str] | None = None,
        *,
        allow_redirects: bool = True,
        max_response_bytes: int | None = None,
    ):
        super().__init__(name, config={"endpoint": endpoint, "timeout": timeout_sec})
        self.endpoint = endpoint.rstrip("/")
        self.timeout_sec = timeout_sec
        self.retries = retries
        self.headers = headers or {}
        self.allow_redirects = allow_redirects
        self.max_response_bytes = max_response_bytes
        self._session = None

    async def start(self) -> None:
        try:
            import aiohttp
        except ImportError as err:
            raise HTTPDependencyError("HTTPRuntime requires the ROSClaw provider extra.") from err
        self._session = aiohttp.ClientSession(
            headers=self.headers, auto_decompress=self.max_response_bytes is None
        )
        self._started = True

    async def stop(self) -> None:
        if self._session:
            await self._session.close()
            self._session = None
        self._started = False

    async def invoke(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.ensure_started()
        if self._session is None:
            raise RuntimeAdapterError("Session not initialized", provider=self.name)

        import aiohttp

        if self.max_response_bytes is None:
            timeout = aiohttp.ClientTimeout(total=self.timeout_sec)
        else:
            timeout = aiohttp.ClientTimeout(total=self.timeout_sec, ceil_threshold=float("inf"))
        last_error = None
        for attempt in range(self.retries + 1):
            try:
                async with self._session.post(
                    self.endpoint,
                    json=payload,
                    timeout=timeout,
                    allow_redirects=self.allow_redirects,
                ) as resp:
                    if self.max_response_bytes is not None:
                        return await self._read_bounded_json(resp)
                    body = await resp.json()
                    if resp.status >= 400:
                        raise RuntimeAdapterError(
                            f"HTTP {resp.status}: {body}",
                            provider=self.name,
                        )
                    return body
            except Exception as e:
                last_error = e
                if attempt < self.retries:
                    await asyncio.sleep(0.5 * (attempt + 1))

        raise RuntimeAdapterError(
            f"HTTP invoke failed after {self.retries + 1} attempts: {last_error}",
            provider=self.name,
            kind=RuntimeAdapterError.KIND_TIMEOUT
            if isinstance(last_error, TimeoutError)
            else getattr(last_error, "kind", ""),
        )

    async def _read_bounded_json(self, response: Any) -> dict[str, Any]:
        if not 200 <= response.status < 300:
            raise RuntimeAdapterError(
                f"HTTP {response.status}",
                provider=self.name,
                kind=RuntimeAdapterError.KIND_HTTP_ERROR,
            )
        limit = self.max_response_bytes
        assert limit is not None
        try:
            try:
                await response.content.readexactly(limit + 1)
            except asyncio.IncompleteReadError as end:
                body = json.loads(end.partial, object_pairs_hook=_unique_json_object)
                if isinstance(body, dict):
                    # Raw evidence must remain valid UTF-8 JSON when written to the receipt.
                    json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
                    return body
        except (ValueError, RecursionError):
            pass
        raise RuntimeAdapterError(
            "Invalid or oversized JSON response",
            provider=self.name,
            kind=RuntimeAdapterError.KIND_INVALID_RESPONSE,
        )
