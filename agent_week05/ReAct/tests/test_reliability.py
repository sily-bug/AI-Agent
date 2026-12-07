import asyncio
import pytest

from react_agent.domain.errors import (
    TemporaryFailure,
    BusinessFailure,
    AgentError,
    BudgetExceeded,
)

from react_agent.domain.models import ToolCall

from react_agent.application.reliability import (
    ExecutionGuard,
    ReliabilityPolicy,
)


@pytest.mark.asyncio
async def test_transient_read_retries():

    guard = ExecutionGuard(
        ReliabilityPolicy(
            read_max_attempts=3,
            base_delay_s=0,
            jitter_ratio=0,
        )
    )

    attempts = 0

    async def job():
        nonlocal attempts

        attempts += 1

        if attempts < 3:
            raise TemporaryFailure("503")

        return "ok"

    result = await guard.tool(
        job,
        read_only=True,
    )

    assert result.ok
    assert attempts == 3
    assert guard.tool_attempts == 3


@pytest.mark.asyncio
async def test_known_business_error_not_retried():

    guard = ExecutionGuard(
        ReliabilityPolicy(
            read_max_attempts=3,
        )
    )

    async def job():
        raise BusinessFailure(
            "VENDOR_NOT_FOUND",
            "不存在",
        )

    result = await guard.tool(
        job,
        read_only=True,
    )

    assert result.recoverable
    assert result.code == "VENDOR_NOT_FOUND"
    assert guard.tool_attempts == 1


@pytest.mark.asyncio
async def test_transient_write_never_retried():

    guard = ExecutionGuard(
        ReliabilityPolicy()
    )

    count = 0

    async def job():
        nonlocal count

        count += 1

        raise TemporaryFailure(
            "lost response"
        )

    result = await guard.tool(
        job,
        read_only=False,
    )

    assert result.uncertain
    assert count == 1
    assert guard.tool_attempts == 1


@pytest.mark.asyncio
async def test_model_retry_and_budget():

    guard = ExecutionGuard(
        ReliabilityPolicy(
            model_max_attempts=2,
            base_delay_s=0,
            jitter_ratio=0,
        )
    )

    counter = 0

    async def job():
        nonlocal counter

        counter += 1

        if counter == 1:
            raise TemporaryFailure("429")

        return "done"

    assert await guard.model(job) == "done"
    assert guard.model_attempts == 2


@pytest.mark.asyncio
async def test_timeout_write_unknown():

    guard = ExecutionGuard(
        ReliabilityPolicy(
            tool_timeout_s=0.002,
            active_budget_s=1,
        )
    )

    async def slow():
        await asyncio.sleep(0.02)
        return "ok"

    result = await guard.tool(
        slow,
        read_only=False,
    )

    assert result.uncertain
    assert guard.tool_attempts == 1


def test_duplicate_call_and_request_budget():

    guard = ExecutionGuard(
        ReliabilityPolicy(
            duplicate_limit=1,
            max_tool_calls=3,
        )
    )

    guard.register_tool(
        ToolCall(
            "1",
            "quote",
            {"vendor": "A"},
        )
    )

    with pytest.raises(
        AgentError,
        match="DUPLICATE_TOOL_CALL",
    ):
        guard.register_tool(
            ToolCall(
                "2",
                "quote",
                {"vendor": "A"},
            )
        )

    with pytest.raises(
        AgentError,
        match="DUPLICATE_TOOL_CALL_ID",
    ):
        guard.register_tool(
            ToolCall(
                "1",
                "quote",
                {"vendor": "B"},
            )
        )


@pytest.mark.asyncio
async def test_retry_after_larger_than_budget():

    guard = ExecutionGuard(
        ReliabilityPolicy(
            active_budget_s=0.01,
            base_delay_s=0,
        )
    )

    async def job():
        raise TemporaryFailure(
            "429",
            retry_after_s=100,
        )

    with pytest.raises(BudgetExceeded):
        await guard.model(job)


@pytest.mark.asyncio
async def test_http_maps_retry_and_nonretry():

    import httpx

    from react_agent.infrastructure.http import (
        request_json,
    )

    def respond(request):

        if "/503" in str(request.url):
            return httpx.Response(
                503,
                headers={
                    "Retry-After": "2",
                },
                json={},
            )

        return httpx.Response(
            403,
            json={},
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond)
    ) as client:

        with pytest.raises(
            TemporaryFailure
        ) as info:

            await request_json(
                client,
                "GET",
                "https://example.test/503",
            )

        assert info.value.retry_after_s == 2.0

        with pytest.raises(
            AgentError,
            match="UPSTREAM_AUTH_DENIED",
        ):
            await request_json(
                client,
                "GET",
                "https://example.test/403",
            )