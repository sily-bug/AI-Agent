import asyncio

import httpx

from app.core.config import (
    HTTP_TIMEOUT_SECONDS,
    MAX_RETRIES,
    RETRY_BASE_DELAY_SECONDS
)

from app.schemas.execution import (
    ToolExecutionRequest,
    ToolExecutionResponse
)


# 工具名称与 Provider 接口的映射
TOOL_ENDPOINTS = {
    "calculator": "/tools/calculator",
    "search": "/tools/search"
}


async def execute_single_tool(
    client: httpx.AsyncClient,
    task: ToolExecutionRequest,
    semaphore: asyncio.Semaphore | None = None
) -> ToolExecutionResponse:
    # 1. 获取工具对应的接口地址
    endpoint = TOOL_ENDPOINTS.get(task.tool_name)

    if endpoint is None:

        return ToolExecutionResponse(
            tool_name=task.tool_name,
            success=False,
            error=f"Tool '{task.tool_name}' not found",
            error_type="ToolNotFound",
            attempts=0
        )

    # 2. 最多执行 MAX_RETRIES + 1 次
    for attempt in range(1, MAX_RETRIES + 2):

        try:

                        # 获取 Semaphore 名额后再发送 HTTP 请求
            if semaphore is None:

                response = await client.post(
                    endpoint,
                    json=task.arguments
                )

            else:

                async with semaphore:

                    response = await client.post(
                        endpoint,
                        json=task.arguments
                    )

            # 4. 检查 HTTP 状态码
            response.raise_for_status()

            # 5. 成功，返回结果
            return ToolExecutionResponse(
                tool_name=task.tool_name,
                success=True,
                result=response.json(),
                attempts=attempt
            )

        # =========================
        # 超时异常
        # =========================

        except httpx.TimeoutException:

            error_type = "TimeoutError"

            error = (
                f"Provider request timed out "
                f"after {HTTP_TIMEOUT_SECONDS} seconds"
            )

            retryable = True

        # =========================
        # HTTP 状态码异常
        # =========================

        except httpx.HTTPStatusError as exc:

            status_code = exc.response.status_code

            error_type = "ProviderHTTPError"

            error = (
                f"Provider returned HTTP {status_code}: "
                f"{exc.response.text}"
            )

            # 408、429、5xx 可以重试
            retryable = (
                status_code in (408, 429)
                or status_code >= 500
            )

            # 400、404、422 等客户端错误不重试
            if not retryable:

                return ToolExecutionResponse(
                    tool_name=task.tool_name,
                    success=False,
                    error=error,
                    error_type=error_type,
                    attempts=attempt
                )

        # =========================
        # 网络请求异常
        # =========================

        except httpx.RequestError as exc:

            error_type = type(exc).__name__

            error = f"Provider request failed: {exc}"

            retryable = True

        # =========================
        # JSON 响应解析异常
        # =========================

        except ValueError as exc:

            return ToolExecutionResponse(
                tool_name=task.tool_name,
                success=False,
                error=f"Invalid provider response: {exc}",
                error_type="InvalidProviderResponse",
                attempts=attempt
            )

        # =========================
        # 重试控制
        # =========================

        if attempt <= MAX_RETRIES and retryable:

            # 指数退避
            delay = (
                RETRY_BASE_DELAY_SECONDS
                * (2 ** (attempt - 1))
            )

            await asyncio.sleep(delay)

            continue

        # 达到最大重试次数
        return ToolExecutionResponse(
            tool_name=task.tool_name,
            success=False,
            error=error,
            error_type=error_type,
            attempts=attempt
        )