
import asyncio
import json

import httpx
import pytest

from app.core.config import MAX_CONCURRENT_TOOLS

from app.schemas.execution import (
    BatchExecutionRequest,
    ToolExecutionRequest,
    ToolExecutionResponse
)

from app.services import tool_executor

from app.services.tool_executor import execute_single_tool

from app.api.routes import stream as stream_route


# ==================================================
# 测试工具：记录实际 HTTP 并发数量
# ==================================================

class TrackingTransport(httpx.AsyncBaseTransport):

    def __init__(self, delay=0.02):

        self.delay = delay

        self.active = 0

        self.max_active = 0

        self.request_count = 0

    async def handle_async_request(self, request):

        self.request_count += 1

        self.active += 1

        self.max_active = max(
            self.max_active,
            self.active
        )

        try:

            # 模拟 Provider 的 I/O 等待
            await asyncio.sleep(self.delay)

            return httpx.Response(
                status_code=200,
                json={
                    "success": True,
                    "path": request.url.path
                },
                request=request
            )

        finally:

            self.active -= 1

    async def aclose(self):
        pass


# ==================================================
# 测试1：20个任务的并发压力测试
# ==================================================

@pytest.mark.anyio
async def test_20_tasks_respect_semaphore_limit(
    monkeypatch
):

    # 本测试只关注并发控制，不关注重试
    monkeypatch.setattr(
        tool_executor,
        "MAX_RETRIES",
        0
    )

    semaphore = asyncio.Semaphore(
        MAX_CONCURRENT_TOOLS
    )

    transport = TrackingTransport(
        delay=0.02
    )

    tasks = [
        ToolExecutionRequest(
            tool_name="search",
            arguments={
                "query": f"task-{i}",
                "top_k": 1
            }
        )
        for i in range(20)
    ]

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://provider.test"
    ) as client:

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

    # 1. 所有任务都成功
    assert len(results) == 20

    assert all(result.success for result in results)

    # 2. 实际发送20次HTTP请求
    assert transport.request_count == 20

    # 3. 最大并发数不能超过配置
    assert transport.max_active <= MAX_CONCURRENT_TOOLS

    # 4. 确认确实达到了配置的并发上限
    assert transport.max_active == MAX_CONCURRENT_TOOLS

    # 5. 检查所有 Semaphore 名额均已释放
    acquired = 0

    try:

        for _ in range(MAX_CONCURRENT_TOOLS):

            await asyncio.wait_for(
                semaphore.acquire(),
                timeout=0.2
            )

            acquired += 1

    finally:

        for _ in range(acquired):
            semaphore.release()

    assert acquired == MAX_CONCURRENT_TOOLS


# ==================================================
# SSE 测试辅助函数：解析事件
# ==================================================

def parse_sse_events(raw):

    events = []

    blocks = raw.strip().split("\n\n")

    for block in blocks:

        event_name = None

        data_text = None

        for line in block.splitlines():

            if line.startswith("event:"):

                event_name = line[len("event:"):].strip()

            elif line.startswith("data:"):

                data_text = line[len("data:"):].strip()

        if event_name and data_text:

            events.append({
                "event": event_name,
                "data": json.loads(data_text)
            })

    return events


# ==================================================
# 测试2：SSE 多任务流式稳定性
# ==================================================

@pytest.mark.anyio
async def test_sse_stability_with_multiple_tasks(
    monkeypatch
):

    active = 0

    peak_active = 0

    completion_order = []

    # 模拟不同任务的执行时间
    async def fake_execute_single_tool(
        client,
        task,
        semaphore
    ):

        nonlocal active, peak_active

        query = task.arguments["query"]

        async with semaphore:

            active += 1

            peak_active = max(
                peak_active,
                active
            )

            try:

                await asyncio.sleep(
                    task.arguments["delay"]
                )

                # 记录任务真正完成的顺序
                completion_order.append(query)

                # 模拟一个工具执行失败
                if task.arguments.get("should_fail", False):

                    return ToolExecutionResponse(
                        tool_name=task.tool_name,
                        success=False,
                        error=f"simulated failure: {query}",
                        error_type="SimulatedError",
                        attempts=1
                    )

                return ToolExecutionResponse(
                    tool_name=task.tool_name,
                    success=True,
                    result={
                        "query": query
                    },
                    attempts=1
                )

            finally:

                active -= 1

    # 替换 SSE 路由调用的执行函数
    monkeypatch.setattr(
        stream_route,
        "execute_single_tool",
        fake_execute_single_tool
    )

    request = BatchExecutionRequest(
        tasks=[
            ToolExecutionRequest(
                tool_name="search",
                arguments={
                    "query": "slow",
                    "delay": 0.06
                }
            ),
            ToolExecutionRequest(
                tool_name="search",
                arguments={
                    "query": "fast",
                    "delay": 0.01
                }
            ),
            ToolExecutionRequest(
                tool_name="search",
                arguments={
                    "query": "failure",
                    "delay": 0.025,
                    "should_fail": True
                }
            ),
            ToolExecutionRequest(
                tool_name="search",
                arguments={
                    "query": "queued",
                    "delay": 0.01
                }
            )
        ]
    )

    semaphore = asyncio.Semaphore(
        MAX_CONCURRENT_TOOLS
    )

    # 直接调用 SSE 路由处理函数
    response = await stream_route.stream_batch_execution(
        request=request,
        client=None,
        semaphore=semaphore
    )

    assert response.media_type == "text/event-stream"

    # 消费异步生成器产生的全部 SSE 数据
    raw = ""

    async for chunk in response.body_iterator:

        if isinstance(chunk, bytes):
            chunk = chunk.decode("utf-8")

        raw += chunk

    events = parse_sse_events(raw)

    event_names = [
        item["event"]
        for item in events
    ]

    # 1. 第一个事件必须是批次开始
    assert event_names[0] == "batch_started"

    # 2. 四个任务都必须收到 task_started
    assert event_names.count("task_started") == 4

    # 3. 必须有三个成功事件和一个失败事件
    assert event_names.count("task_completed") == 3

    assert event_names.count("task_failed") == 1

    # 4. 提取 SSE 实际返回的完成顺序
    actual_completion_order = []

    for item in events:

        if item["event"] == "task_completed":

            query = item["data"]["result"]["query"]

            actual_completion_order.append(query)

        elif item["event"] == "task_failed":

            query = item["data"]["error"].split(":", 1)[1].strip()

            actual_completion_order.append(query)

    # 验证 SSE 输出顺序与任务实际完成顺序一致
    assert actual_completion_order == completion_order

    # 5. 并发数量不能超过 Semaphore 限制
    assert peak_active <= MAX_CONCURRENT_TOOLS

    assert peak_active == MAX_CONCURRENT_TOOLS

    # 6. 最后一个事件必须是批次完成
    assert event_names[-1] == "batch_completed"

    batch_result = events[-1]["data"]

    assert batch_result["total_tasks"] == 4

    assert batch_result["success_count"] == 3

    assert batch_result["failed_count"] == 1
