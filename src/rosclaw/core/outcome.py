"""Shared checks for local skill outcomes, critic events and their projections."""

from __future__ import annotations

import math
from typing import Any, TypeGuard


def finite_reward(value: object) -> TypeGuard[int | float]:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def success_consistent(result: object) -> bool:
    """A negative or incomplete observation cannot support a success judgment."""
    if not isinstance(result, dict):
        return False
    return (
        result.get("status", "success") in ("success", "ok", "SUCCESS")
        and not result.get("error")
        and all(result.get(key, True) is True for key in ("done", "ok", "success"))
    )


def valid_judgment(
    episode_id: object, status: object, reward: object, context: dict[str, Any]
) -> bool:
    if (
        not isinstance(episode_id, str)
        or not episode_id.strip()
        or episode_id.strip().lower() == "unknown"
        or status not in ("SUCCESS", "FAILED", "FAILURE", "BLOCKED", "DEGRADED")
        or not finite_reward(reward)
        or not isinstance(context, dict)
    ):
        return False
    if status == "SUCCESS":
        return all(
            success_consistent(context[field])
            for field in ("outcome", "result")
            if field in context
        )
    return True
