
import asyncio
import httpx

from time import perf_counter

from fastapi import (
    APIRouter,
    Depends,
    HTTPException
)

from app.schemas.execution import (
    BatchExecutionRequest,
    BatchExecutionResponse,
    BatchSummaryResponse,
    ToolExecutionRequest,
    ToolExecutionResponse
)

from app.services.http_client import get_http_client

from app.services.concurrency import get_tool_semaphore

from app.services.tool_executor import execute_single_tool


# ==================================================
# Router 注册
# ==================================================

router = APIRouter(
    prefix="/internal",
    tags=["internal"]
)


# ==================================================
# Provider 健康检查
# ==================================================

@router.get("/provider-health")
async def check_provider(
    client: httpx.AsyncClient = Depends(get_http_client)
):

    try:

        response = await client.get("/health")

        response.raise_for_status()

        return {
            "status": "ok",
            "provider": response.json()
        }

    except httpx.TimeoutException as exc:

        raise HTTPException(
            status_code=504,
            detail="Provider request timed out"
        ) from exc

    except httpx.HTTPStatusError as exc:

        raise HTTPException(
            status_code=502,
            detail=f"Provider returned HTTP {exc.response.status_code}"
        ) from exc

    except httpx.RequestError as exc:

        raise HTTPException(
            status_code=503,
            detail="Unable to connect to provider"
        ) from exc


# ==================================================
# 原有接口：串行批量工具执行
# ==================================================

@router.post(
    "/batch-sequential",
    response_model=BatchExecutionResponse
)
async def execute_batch_sequential(
    request: BatchExecutionRequest,
    client: httpx.AsyncClient = Depends(get_http_client),
    semaphore: asyncio.Semaphore = Depends(get_tool_semaphore)
):

    start_time = perf_counter()

    results = []

    for task in request.tasks:

        result = await execute_single_tool(
            client,
            task,
            semaphore
        )

        results.append(result)

    duration_ms = (
        perf_counter() - start_time
    ) * 1000

    return BatchExecutionResponse(
        mode="sequential",
        duration_ms=round(duration_ms, 2),
        results=results
    )


# ==================================================
# 原有接口：并发批量工具执行
# ==================================================

@router.post(
    "/batch-concurrent",
    response_model=BatchExecutionResponse
)
async def execute_batch_concurrent(
    request: BatchExecutionRequest,
    client: httpx.AsyncClient = Depends(get_http_client),
    semaphore: asyncio.Semaphore = Depends(get_tool_semaphore)
):

    start_time = perf_counter()

    results = await asyncio.gather(
        *[
            execute_single_tool(
                client,
                task,
                semaphore
            )
            for task in request.tasks
        ]
    )

    duration_ms = (
        perf_counter() - start_time
    ) * 1000

    return BatchExecutionResponse(
        mode="concurrent",
        duration_ms=round(duration_ms, 2),
        results=results
    )


# ==================================================
# Day7 新接口：并发工具执行与结果摘要
# ==================================================

@router.post(
    "/batch-summary",
    response_model=BatchSummaryResponse
)
async def execute_batch_summary(
    request: BatchExecutionRequest,
    client: httpx.AsyncClient = Depends(get_http_client),
    semaphore: asyncio.Semaphore = Depends(get_tool_semaphore)
):

    # --------------------------------------------------
    # 1. 记录开始时间
    # --------------------------------------------------

    start_time = perf_counter()

    # --------------------------------------------------
    # 2. 定义单任务安全执行函数
    #
    # 正常 HTTP 错误、超时和重试由 execute_single_tool 处理。
    # 此处额外捕获非预期异常，避免单任务意外错误
    # 导致整个批次直接中断。
    # --------------------------------------------------

    async def run_single_task(
        task: ToolExecutionRequest
    ) -> ToolExecutionResponse:

        try:

            return await execute_single_tool(
                client,
                task,
                semaphore
            )

        except Exception as exc:

            return ToolExecutionResponse(
                tool_name=task.tool_name,
                success=False,
                error=str(exc),
                error_type=type(exc).__name__,
                attempts=0
            )

    # --------------------------------------------------
    # 3. 并发执行所有工具任务
    #
    # asyncio.gather 会等待所有任务完成，
    # 并按照请求任务的原始顺序返回结果。
    # --------------------------------------------------

    results = await asyncio.gather(
        *[
            run_single_task(task)
            for task in request.tasks
        ]
    )

    # --------------------------------------------------
    # 4. 统计任务总数
    # --------------------------------------------------

    total_tasks = len(request.tasks)

    # --------------------------------------------------
    # 5. 统计成功任务数量
    # --------------------------------------------------

    success_count = sum(
        1
        for result in results
        if result.success
    )

    # --------------------------------------------------
    # 6. 统计失败任务数量
    # --------------------------------------------------

    failed_count = total_tasks - success_count

    # --------------------------------------------------
    # 7. 计算成功率
    #
    # BatchExecutionRequest 保证至少存在一个任务。
    # --------------------------------------------------

    success_rate = round(
        success_count / total_tasks,
        4
    )

    # --------------------------------------------------
    # 8. 计算总执行时间
    # --------------------------------------------------

    duration_ms = round(
        (perf_counter() - start_time) * 1000,
        2
    )

    # --------------------------------------------------
    # 9. 返回摘要响应
    # --------------------------------------------------

    return BatchSummaryResponse(
        total_tasks=total_tasks,
        success_count=success_count,
        failed_count=failed_count,
        success_rate=success_rate,
        duration_ms=duration_ms,
        results=results
    )
