import asyncio
import json

import httpx
import pytest

from app.core.config import MAX_CONCURRENT_TOOLS

from app.schemas.execution import ToolExecutionRequest

from app.services import tool_executor

from app.services.tool_executor import execute_single_tool


# =========================
# 模拟异步 HTTP 传输
# =========================

class TrackingTransport(httpx.AsyncBaseTransport):

    def __init__(self, delay=0.03):

        self.active_requests = 0

        self.max_active_requests = 0

        self.delay = delay

    async def handle_async_request(self, request):

        self.active_requests += 1

        self.max_active_requests = max(
            self.max_active_requests,
            self.active_requests
        )

        try:

            await asyncio.sleep(self.delay)

            payload = json.loads(
                request.content.decode()
            )

            return httpx.Response(
                200,
                json={
                    "tool": "search",
                    "query": payload["query"],
                    "results": []
                },
                request=request
            )

        finally:

            self.active_requests -= 1

    async def aclose(self):
        pass


# =========================
# 1. 最大并发数量不能超过 3
# =========================

@pytest.mark.anyio
async def test_semaphore_limits_concurrency():

    transport = TrackingTransport()

    semaphore = asyncio.Semaphore(
        MAX_CONCURRENT_TOOLS
    )

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://provider"
    ) as client:

        tasks = [
            ToolExecutionRequest(
                tool_name="search",
                arguments={
                    "query": f"task-{i}",
                    "top_k": 1
                }
            )
            for i in range(10)
        ]

        results = await asyncio.gather(
            *[
                execute_single_tool(
                    client,
                    task,
                    semaphore
                )
                for task in tasks
            ]
        )

    assert len(results) == 10

    assert all(
        result.success
        for result in results
    )

    assert transport.max_active_requests <= MAX_CONCURRENT_TOOLS

    assert transport.max_active_requests == 3

    assert transport.active_requests == 0


# =========================
# 2. 重试等待期间释放 Semaphore
# =========================

class RetryWaitTransport(httpx.AsyncBaseTransport):

    def __init__(self):

        self.events = []

        self.retry_calls = 0

    async def handle_async_request(self, request):

        payload = json.loads(
            request.content.decode()
        )

        query = payload["query"]

        self.events.append(query)

        # retry 任务第一次请求时模拟连接失败
        if query == "retry" and self.retry_calls == 0:

            self.retry_calls += 1

            raise httpx.ConnectError(
                "Simulated connection failure",
                request=request
            )

        await asyncio.sleep(0.01)

        return httpx.Response(
            200,
            json={
                "tool": "search",
                "query": query
            },
            request=request
        )

    async def aclose(self):
        pass


@pytest.mark.anyio
async def test_semaphore_released_during_retry_wait(
    monkeypatch
):

    monkeypatch.setattr(
        tool_executor,
        "MAX_RETRIES",
        1
    )

    monkeypatch.setattr(
        tool_executor,
        "RETRY_BASE_DELAY_SECONDS",
        0.05
    )

    transport = RetryWaitTransport()

    semaphore = asyncio.Semaphore(1)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://provider"
    ) as client:

        retry_task = ToolExecutionRequest(
            tool_name="search",
            arguments={
                "query": "retry"
            }
        )

        normal_task = ToolExecutionRequest(
            tool_name="search",
            arguments={
                "query": "normal"
            }
        )

        results = await asyncio.gather(
            execute_single_tool(
                client,
                retry_task,
                semaphore
            ),
            execute_single_tool(
                client,
                normal_task,
                semaphore
            )
        )

    assert results[0].success is True

    assert results[0].attempts == 2

    assert results[1].success is True

    # 第一个请求失败后，normal 应能在 retry 再次请求前执行
    assert transport.events == [
        "retry",
        "normal",
        "retry"
    ]