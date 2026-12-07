
"""Day 4: independent reliability result and retry policy."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Literal


Status = Literal[
    "ok",
    "tool_error",
    "timeout",
    "unavailable",
    "protocol_error",
]


@dataclass(frozen=True)
class Outcome:
    status: Status
    data: dict | None = None
    error_code: str | None = None
    attempts: int = 1


async def retry_safe_read(
    operation: Callable[[], Awaitable[Outcome]],
    *,
    safe_to_retry: bool,
    max_attempts: int = 2,
    backoff_seconds: float = 0.05,
) -> Outcome:
    """Only retry trusted, read-only operations on transient errors."""

    if not 1 <= max_attempts <= 3:
        raise ValueError("max_attempts 必须为 1～3")

    if backoff_seconds < 0:
        raise ValueError("backoff_seconds 必须非负")

    if not safe_to_retry and max_attempts > 1:
        raise ValueError(
            "非幂等操作不可使用本课程的自动重试策略"
        )

    for attempt in range(1, max_attempts + 1):
        outcome = await operation()

        if (
            outcome.status not in ("timeout", "unavailable")
            or attempt == max_attempts
        ):
            return replace(outcome, attempts=attempt)

        await asyncio.sleep(backoff_seconds * attempt)

    raise AssertionError("unreachable")
