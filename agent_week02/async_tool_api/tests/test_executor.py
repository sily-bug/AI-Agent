import httpx
import pytest

from app.services import tool_executor

from app.schemas.execution import ToolExecutionRequest

from app.services.tool_executor import execute_single_tool


# =========================
# 1. Calculator 正常执行
# =========================

@pytest.mark.anyio
async def test_calculator_success(api_client):

    response = await api_client.post(
        "/internal/batch-concurrent",
        json={
            "tasks": [
                {
                    "tool_name": "calculator",
                    "arguments": {
                        "a": 100,
                        "b": 200,
                        "operation": "multiply"
                    }
                }
            ]
        }
    )

    assert response.status_code == 200

    result = response.json()["results"][0]

    assert result["success"] is True

    assert result["result"]["result"] == 20000

    assert result["attempts"] == 1


# =========================
# 2. Search 正常执行
# =========================

@pytest.mark.anyio
async def test_search_success(api_client):

    response = await api_client.post(
        "/internal/batch-concurrent",
        json={
            "tasks": [
                {
                    "tool_name": "search",
                    "arguments": {
                        "query": "asyncio",
                        "top_k": 2,
                        "delay_seconds": 0
                    }
                }
            ]
        }
    )

    assert response.status_code == 200

    result = response.json()["results"][0]

    assert result["success"] is True

    assert result["result"]["query"] == "asyncio"

    assert len(result["result"]["results"]) == 2

    assert result["attempts"] == 1


# =========================
# 3. 未知工具
# =========================

@pytest.mark.anyio
async def test_unknown_tool_execution(api_client):

    response = await api_client.post(
        "/internal/batch-concurrent",
        json={
            "tasks": [
                {
                    "tool_name": "unknown",
                    "arguments": {}
                }
            ]
        }
    )

    result = response.json()["results"][0]

    assert result["success"] is False

    assert result["error_type"] == "ToolNotFound"

    assert result["attempts"] == 0


# =========================
# 4. HTTP 400 不重试
# =========================

@pytest.mark.anyio
async def test_http_400_no_retry(api_client):

    response = await api_client.post(
        "/internal/batch-concurrent",
        json={
            "tasks": [
                {
                    "tool_name": "calculator",
                    "arguments": {
                        "a": 100,
                        "b": 0,
                        "operation": "divide"
                    }
                }
            ]
        }
    )

    result = response.json()["results"][0]

    assert result["success"] is False

    assert result["error_type"] == "ProviderHTTPError"

    assert result["attempts"] == 1


# =========================
# 5. HTTP 422 不重试
# =========================

@pytest.mark.anyio
async def test_http_422_no_retry(api_client):

    response = await api_client.post(
        "/internal/batch-concurrent",
        json={
            "tasks": [
                {
                    "tool_name": "calculator",
                    "arguments": {
                        "a": 100,
                        "b": 200,
                        "operation": "power"
                    }
                }
            ]
        }
    )

    result = response.json()["results"][0]

    assert result["success"] is False

    assert result["error_type"] == "ProviderHTTPError"

    assert result["attempts"] == 1


# =========================
# 6. 超时后重试两次
# =========================

@pytest.mark.anyio
async def test_timeout_retry(monkeypatch):

    monkeypatch.setattr(
        tool_executor,
        "MAX_RETRIES",
        2
    )

    monkeypatch.setattr(
        tool_executor,
        "RETRY_BASE_DELAY_SECONDS",
        0
    )

    call_count = 0

    def mock_handler(request):

        nonlocal call_count

        call_count += 1

        raise httpx.ReadTimeout(
            "Simulated timeout",
            request=request
        )

    transport = httpx.MockTransport(
        mock_handler
    )

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://provider"
    ) as client:

        task = ToolExecutionRequest(
            tool_name="search",
            arguments={
                "query": "timeout-test"
            }
        )

        result = await execute_single_tool(
            client,
            task
        )

    assert result.success is False

    assert result.error_type == "TimeoutError"

    assert result.attempts == 3

    assert call_count == 3


# =========================
# 7. HTTP 503 重试后成功
# =========================

@pytest.mark.anyio
async def test_http_503_retry_success(monkeypatch):

    monkeypatch.setattr(
        tool_executor,
        "MAX_RETRIES",
        2
    )

    monkeypatch.setattr(
        tool_executor,
        "RETRY_BASE_DELAY_SECONDS",
        0
    )

    call_count = 0

    def mock_handler(request):

        nonlocal call_count

        call_count += 1

        if call_count < 3:

            return httpx.Response(
                503,
                json={
                    "detail": "Service unavailable"
                },
                request=request
            )

        return httpx.Response(
            200,
            json={
                "tool": "search",
                "result": "success"
            },
            request=request
        )

    transport = httpx.MockTransport(
        mock_handler
    )

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://provider"
    ) as client:

        task = ToolExecutionRequest(
            tool_name="search",
            arguments={
                "query": "retry-test"
            }
        )

        result = await execute_single_tool(
            client,
            task
        )

    assert result.success is True

    assert result.result["result"] == "success"

    assert result.attempts == 3

    assert call_count == 3


# =========================
# 8. 网络连接异常重试
# =========================

@pytest.mark.anyio
async def test_connection_error_retry(monkeypatch):

    monkeypatch.setattr(
        tool_executor,
        "MAX_RETRIES",
        2
    )

    monkeypatch.setattr(
        tool_executor,
        "RETRY_BASE_DELAY_SECONDS",
        0
    )

    call_count = 0

    def mock_handler(request):

        nonlocal call_count

        call_count += 1

        raise httpx.ConnectError(
            "Simulated connection failure",
            request=request
        )

    transport = httpx.MockTransport(
        mock_handler
    )

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://provider"
    ) as client:

        task = ToolExecutionRequest(
            tool_name="search",
            arguments={
                "query": "connection-test"
            }
        )

        result = await execute_single_tool(
            client,
            task
        )

    assert result.success is False

    assert result.error_type == "ConnectError"

    assert result.attempts == 3

    assert call_count == 3


# =========================
# 9. 非法 JSON 不重试
# =========================

@pytest.mark.anyio
async def test_invalid_json_no_retry(monkeypatch):

    monkeypatch.setattr(
        tool_executor,
        "MAX_RETRIES",
        2
    )

    call_count = 0

    def mock_handler(request):

        nonlocal call_count

        call_count += 1

        return httpx.Response(
            200,
            content=b"invalid-json",
            headers={
                "Content-Type": "application/json"
            },
            request=request
        )

    transport = httpx.MockTransport(
        mock_handler
    )

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://provider"
    ) as client:

        task = ToolExecutionRequest(
            tool_name="search",
            arguments={
                "query": "invalid-json-test"
            }
        )

        result = await execute_single_tool(
            client,
            task
        )

    assert result.success is False

    assert result.error_type == "InvalidProviderResponse"

    assert result.attempts == 1

    assert call_count == 1