"""Run bounded work independently of the event loop's default pool."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from concurrent.futures import Future
from contextvars import copy_context
from typing import Any, TypeVar

T = TypeVar("T")


class SlotsBusyError(RuntimeError):
    """No work started."""


async def offload(
    slots: threading.BoundedSemaphore,
    name: str,
    call: Callable[..., T],
    /,
    *args: Any,
    **kwargs: Any,
) -> T:
    """Run an admitted operation even after a timeout or caller cancellation."""
    if not slots.acquire(blocking=False):
        raise SlotsBusyError("Work limit reached")
    result: Future[T] = Future()
    # Cancelling the awaiter must never cancel an admitted stop.
    result.set_running_or_notify_cancel()

    def dispatch() -> None:
        try:
            try:
                value = call(*args, **kwargs)
            finally:
                slots.release()
            result.set_result(value)
        except StopIteration as exc:
            result.set_exception(RuntimeError(str(exc)))
        except BaseException as exc:
            result.set_exception(exc)

    try:
        threading.Thread(
            target=copy_context().run, args=(dispatch,), name=name, daemon=True
        ).start()
    except BaseException:
        slots.release()
        raise
    return await asyncio.wrap_future(result)
