"""Thin emergency adapter that can only call the rosclawd client."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from rosclaw.daemon.client import DaemonUnavailableError
from rosclaw.mcp._offload import SlotsBusyError, offload

_STOP_SLOTS = threading.BoundedSemaphore(4)


async def run_stop(
    call: Callable[..., dict[str, Any]], *args: Any, **kwargs: Any
) -> dict[str, Any]:
    """Start the RPC independently of ordinary work, without a waiting queue."""
    try:
        return await offload(_STOP_SLOTS, "mcp-stop", call, *args, **kwargs)
    except SlotsBusyError as exc:
        raise DaemonUnavailableError("STOP_BUSY", "Too many stops in flight") from exc


class SafetyClient:
    """Emergency client that never owns a Runtime or hardware driver."""

    def __init__(self, daemon: Any) -> None:
        self._daemon = daemon

    def emergency_stop(self, reason: str) -> dict[str, Any]:
        """Trigger an emergency stop and return its evidence receipt."""
        request = getattr(self._daemon, "emergency_stop", None)
        if not callable(request):
            raise RuntimeError("rosclawd client does not implement acknowledged emergency stop")
        receipt = request(
            reason,
            source="mcp.emergency_stop",
        )
        if isinstance(receipt, dict):
            return receipt
        if hasattr(receipt, "to_dict"):
            return receipt.to_dict()
        raise TypeError("rosclawd returned an invalid EmergencyStopReceipt")
