
import asyncio

import pytest

from reliability_core import Outcome, retry_safe_read


@pytest.mark.asyncio
async def test_success_does_not_retry():
    calls = []

    async def once():
        calls.append(1)
        return Outcome("ok", data={"rows": []})

    outcome = await retry_safe_read(
        once,
        safe_to_retry=True,
        backoff_seconds=0,
    )

    assert outcome.attempts == 1
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_transient_failure_retried_once():
    statuses = iter(["timeout", "ok"])

    async def once():
        return Outcome(next(statuses))

    result = await retry_safe_read(
        once,
        safe_to_retry=True,
        backoff_seconds=0,
    )

    assert result.status == "ok"
    assert result.attempts == 2


@pytest.mark.asyncio
async def test_permission_or_tool_error_not_retried():
    calls = 0

    async def once():
        nonlocal calls
        calls += 1

        return Outcome(
            "tool_error",
            error_code="PERMISSION_DENIED",
        )

    result = await retry_safe_read(
        once,
        safe_to_retry=True,
        backoff_seconds=0,
    )

    assert result.status == "tool_error"
    assert calls == 1


@pytest.mark.asyncio
async def test_unavailable_retries_are_bounded():
    calls = 0

    async def once():
        nonlocal calls
        calls += 1
        return Outcome("unavailable")

    result = await retry_safe_read(
        once,
        safe_to_retry=True,
        backoff_seconds=0,
    )

    assert result.status == "unavailable"
    assert result.attempts == 2
    assert calls == 2


@pytest.mark.asyncio
async def test_unsafe_operation_rejects_automatic_retry():
    async def once():
        return Outcome("timeout")

    with pytest.raises(ValueError, match="非幂等"):
        await retry_safe_read(
            once,
            safe_to_retry=False,
            max_attempts=2,
        )


def test_invalid_retry_policy():
    async def once():
        return Outcome("ok")

    with pytest.raises(ValueError):
        asyncio.run(
            retry_safe_read(
                once,
                safe_to_retry=True,
                max_attempts=0,
            )
        )
