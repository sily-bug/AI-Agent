import asyncio
import json

from time import perf_counter
from app.services.concurrency import get_tool_semaphore
import httpx

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.schemas.execution import (
    BatchExecutionRequest,
    ToolExecutionResponse
)

from app.services.http_client import get_http_client

from app.services.tool_executor import execute_single_tool


router = APIRouter(
    prefix="/internal",
    tags=["stream"]
)


# =========================
# SSE 数据格式化
# =========================

def format_sse(event: str, data: dict) -> str:

    return (
        f"event: {event}\n"
        f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    )


# =========================
# SSE 批量工具执行接口
# =========================

@router.post("/batch-stream")
async def stream_batch_execution(
    request: BatchExecutionRequest,
    client: httpx.AsyncClient = Depends(get_http_client),
    semaphore: asyncio.Semaphore = Depends(get_tool_semaphore)
):

    async def event_generator():

        start_time = perf_counter()

        tasks = []

        try:

            # 1. 通知客户端：批量任务开始

            yield format_sse(
                "batch_started",
                {
                    "total_tasks": len(request.tasks)
                }
            )

            # =========================
            # 执行单个任务
            # =========================

            async def run_single_task(index, task):

                try:

                    result = await execute_single_tool(
                        client,
                        task,
                        semaphore
                    )

                except Exception as exc:

                    # 捕获意外异常，避免单个任务
                    # 导致整个 SSE 流中断

                    result = ToolExecutionResponse(
                        tool_name=task.tool_name,
                        success=False,
                        error=str(exc),
                        error_type=type(exc).__name__,
                        attempts=0
                    )

                return index, result

            # =========================
            # 创建并发任务
            # =========================

            for index, task in enumerate(request.tasks):

                tasks.append(
                    asyncio.create_task(
                        run_single_task(index, task)
                    )
                )

                # 通知客户端：单个任务开始

                yield format_sse(
                    "task_started",
                    {
                        "task_index": index,
                        "tool_name": task.tool_name
                    }
                )

            # =========================
            # 按照完成顺序获取结果
            # =========================

            success_count = 0
            failed_count = 0

            for completed_task in asyncio.as_completed(tasks):

                index, result = await completed_task

                if result.success:

                    success_count += 1

                    event_name = "task_completed"

                else:

                    failed_count += 1

                    event_name = "task_failed"

                # 将 Pydantic 模型转换为字典

                result_data = result.model_dump(
                    mode="json"
                )

                result_data["task_index"] = index

                # 立即向客户端推送当前工具的结果

                yield format_sse(
                    event_name,
                    result_data
                )

            # =========================
            # 所有任务完成
            # =========================

            duration_ms = (
                perf_counter() - start_time
            ) * 1000

            yield format_sse(
                "batch_completed",
                {
                    "total_tasks": len(request.tasks),
                    "success_count": success_count,
                    "failed_count": failed_count,
                    "duration_ms": round(duration_ms, 2)
                }
            )

        finally:

            # 如果客户端断开连接，取消尚未完成的任务

            for task in tasks:

                if not task.done():

                    task.cancel()

            if tasks:

                await asyncio.gather(
                    *tasks,
                    return_exceptions=True
                )


    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )