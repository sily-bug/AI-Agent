
import asyncio

import httpx
import pytest

from app.schemas.execution import (
    BatchExecutionRequest,
    ToolExecutionRequest
)

from app.services import tool_executor
from app.api.routes import executions as execution_routes


# ==================================================
# 测试工具：按顺序返回指定 HTTP 响应或异常
# ==================================================

class SequenceTransport(httpx.AsyncBaseTransport):

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    async def handle_async_request(self, request):

        self.requests.append(request)

        outcome = self.outcomes.pop(0)

        if callable(outcome):
            outcome = outcome(request)

        if isinstance(outcome, BaseException):
            raise outcome

        status_code, payload = outcome

        return httpx.Response(
            status_code=status_code,
            json=payload,
            request=request
        )

    async def aclose(self):
        pass


# ==================================================
# 测试环境：缩短重试等待时间
# ==================================================

@pytest.fixture
def retry_test_environment(monkeypatch):

    delays = []

    async def fake_sleep(seconds):
        delays.append(seconds)

    monkeypatch.setattr(
        tool_executor,
        "MAX_RETRIES",
        2
    )

    monkeypatch.setattr(
        tool_executor,
        "RETRY_BASE_DELAY_SECONDS",
        0.1
    )

    monkeypatch.setattr(
        tool_executor.asyncio,
        "sleep",
        fake_sleep
    )

    return delays


# ==================================================
# 测试1：HTTP 429 应当触发重试
# ==================================================

@pytest.mark.anyio
async def test_http_429_retry_then_success(
    retry_test_environment
):

    delays = retry_test_environment

    transport = SequenceTransport([
        (429, {"detail": "Too Many Requests"}),
        (200, {"tool": "search", "success": True})
    ])

    task = ToolExecutionRequest(
        tool_name="search",
        arguments={
            "query": "retry-429",
            "top_k": 1
        }
    )

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://provider.test"
    ) as client:

        result = await tool_executor.execute_single_tool(
            client,
            task
        )

    assert result.success is True

    assert result.attempts == 2

    assert len(transport.requests) == 2

    assert delays == pytest.approx([0.1])


# ==================================================
# 测试2：HTTP 500 连续失败，最终停止重试
# ==================================================

@pytest.mark.anyio
async def test_http_500_retry_exhausted(
    retry_test_environment
):

    delays = retry_test_environment

    transport = SequenceTransport([
        (500, {"detail": "Internal Server Error"}),
        (500, {"detail": "Internal Server Error"}),
        (500, {"detail": "Internal Server Error"})
    ])

    task = ToolExecutionRequest(
        tool_name="search",
        arguments={
            "query": "retry-500",
            "top_k": 1
        }
    )

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://provider.test"
    ) as client:

        result = await tool_executor.execute_single_tool(
            client,
            task
        )

    assert result.success is False

    assert result.error_type == "ProviderHTTPError"

    assert result.attempts == 3

    assert len(transport.requests) == 3

    # 指数退避：0.1 秒、0.2 秒
    assert delays == pytest.approx([0.1, 0.2])


# ==================================================
# 测试3：连续超时，验证最终重试次数
# ==================================================

@pytest.mark.anyio
async def test_timeout_retry_exhausted(
    retry_test_environment
):

    delays = retry_test_environment

    transport = SequenceTransport([
        lambda request: httpx.ReadTimeout(
            "Simulated timeout",
            request=request
        ),
        lambda request: httpx.ReadTimeout(
            "Simulated timeout",
            request=request
        ),
        lambda request: httpx.ReadTimeout(
            "Simulated timeout",
            request=request
        )
    ])

    task = ToolExecutionRequest(
        tool_name="search",
        arguments={
            "query": "timeout-test",
            "top_k": 1
        }
    )

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://provider.test"
    ) as client:

        result = await tool_executor.execute_single_tool(
            client,
            task
        )

    assert result.success is False

    assert result.error_type == "TimeoutError"

    assert result.attempts == 3

    assert len(transport.requests) == 3

    assert delays == pytest.approx([0.1, 0.2])


# ==================================================
# 测试4：批量任务中，一个失败不影响另一个成功
# ==================================================

class MixedResultTransport(httpx.AsyncBaseTransport):

    async def handle_async_request(self, request):

        if request.url.path == "/tools/calculator":

            return httpx.Response(
                status_code=400,
                json={
                    "detail": "Division by zero"
                },
                request=request
            )

        return httpx.Response(
            status_code=200,
            json={
                "tool": "search",
                "query": "isolation-test"
            },
            request=request
        )

    async def aclose(self):
        pass


@pytest.mark.anyio
async def test_batch_task_failure_isolated():

    transport = MixedResultTransport()

    request = BatchExecutionRequest(
        tasks=[
            ToolExecutionRequest(
                tool_name="calculator",
                arguments={
                    "a": 100,
                    "b": 0,
                    "operation": "divide"
                }
            ),
            ToolExecutionRequest(
                tool_name="search",
                arguments={
                    "query": "isolation-test",
                    "top_k": 1
                }
            )
        ]
    )

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://provider.test"
    ) as client:

        batch_result = await execution_routes.execute_batch_concurrent(
            request=request,
            client=client,
            semaphore=asyncio.Semaphore(3)
        )

    assert len(batch_result.results) == 2

    # Calculator 失败
    assert batch_result.results[0].success is False

    assert batch_result.results[0].error_type == "ProviderHTTPError"

    assert batch_result.results[0].attempts == 1

    # Search 仍然成功
    assert batch_result.results[1].success is True

    assert batch_result.results[1].result["tool"] == "search"
