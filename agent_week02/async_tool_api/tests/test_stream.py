import json

import pytest

from app.api.routes import stream as stream_routes

from app.schemas.execution import ToolExecutionResponse

from app.api.routes.stream import format_sse


# =========================
# SSE 解析辅助函数
# =========================

def parse_sse_events(content):

    events = []

    blocks = content.strip().split("\n\n")

    for block in blocks:

        if not block.strip():
            continue

        lines = block.splitlines()

        event_name = next(
            line[7:]
            for line in lines
            if line.startswith("event: ")
        )

        data_text = next(
            line[6:]
            for line in lines
            if line.startswith("data: ")
        )

        events.append(
            (
                event_name,
                json.loads(data_text)
            )
        )

    return events


# =========================
# 1. SSE 格式化
# =========================

def test_format_sse():

    result = format_sse(
        "test_event",
        {
            "message": "测试成功"
        }
    )

    assert result == (
        'event: test_event\n'
        'data: {"message": "测试成功"}\n\n'
    )


# =========================
# 2. 正常 SSE 批量执行
# =========================

@pytest.mark.anyio
async def test_sse_batch_success(api_client):

    response = await api_client.post(
        "/internal/batch-stream",
        json={
            "tasks": [
                {
                    "tool_name": "search",
                    "arguments": {
                        "query": "stream-1",
                        "top_k": 1,
                        "delay_seconds": 0
                    }
                },
                {
                    "tool_name": "search",
                    "arguments": {
                        "query": "stream-2",
                        "top_k": 1,
                        "delay_seconds": 0
                    }
                }
            ]
        }
    )

    assert response.status_code == 200

    assert response.headers["content-type"].startswith(
        "text/event-stream"
    )

    assert response.headers["cache-control"] == "no-cache"

    events = parse_sse_events(response.text)

    event_names = [
        name
        for name, data in events
    ]

    assert event_names[0] == "batch_started"

    assert event_names.count("task_started") == 2

    assert event_names.count("task_completed") == 2

    assert event_names[-1] == "batch_completed"

    final_data = events[-1][1]

    assert final_data["total_tasks"] == 2

    assert final_data["success_count"] == 2

    assert final_data["failed_count"] == 0


# =========================
# 3. SSE 按照完成顺序返回
# =========================

@pytest.mark.anyio
async def test_sse_completion_order(api_client):

    response = await api_client.post(
        "/internal/batch-stream",
        json={
            "tasks": [
                {
                    "tool_name": "search",
                    "arguments": {
                        "query": "slow",
                        "top_k": 1,
                        "delay_seconds": 0.15
                    }
                },
                {
                    "tool_name": "search",
                    "arguments": {
                        "query": "fast",
                        "top_k": 1,
                        "delay_seconds": 0
                    }
                }
            ]
        }
    )

    assert response.status_code == 200

    events = parse_sse_events(response.text)

    completed = [
        data
        for name, data in events
        if name == "task_completed"
    ]

    assert len(completed) == 2

    assert completed[0]["task_index"] == 1

    assert completed[1]["task_index"] == 0


# =========================
# 4. 一个工具失败不影响其他工具
# =========================

@pytest.mark.anyio
async def test_sse_partial_failure(api_client):

    response = await api_client.post(
        "/internal/batch-stream",
        json={
            "tasks": [
                {
                    "tool_name": "calculator",
                    "arguments": {
                        "a": 100,
                        "b": 0,
                        "operation": "divide"
                    }
                },
                {
                    "tool_name": "search",
                    "arguments": {
                        "query": "asyncio",
                        "top_k": 1,
                        "delay_seconds": 0.01
                    }
                }
            ]
        }
    )

    assert response.status_code == 200

    events = parse_sse_events(response.text)

    event_names = [
        name
        for name, data in events
    ]

    assert "task_failed" in event_names

    assert "task_completed" in event_names

    final_data = events[-1][1]

    assert final_data["total_tasks"] == 2

    assert final_data["success_count"] == 1

    assert final_data["failed_count"] == 1


# =========================
# 5. 意外异常不会中断整个 SSE 流
# =========================

@pytest.mark.anyio
async def test_sse_unexpected_exception_isolated(
    api_client,
    monkeypatch
):

    async def mock_execute(
        client,
        task,
        semaphore
    ):

        if task.tool_name == "explode":

            raise RuntimeError(
                "Simulated unexpected error"
            )

        return ToolExecutionResponse(
            tool_name=task.tool_name,
            success=True,
            result={
                "message": "success"
            },
            attempts=1
        )

    monkeypatch.setattr(
        stream_routes,
        "execute_single_tool",
        mock_execute
    )

    response = await api_client.post(
        "/internal/batch-stream",
        json={
            "tasks": [
                {
                    "tool_name": "explode",
                    "arguments": {}
                },
                {
                    "tool_name": "normal",
                    "arguments": {}
                }
            ]
        }
    )

    assert response.status_code == 200

    events = parse_sse_events(response.text)

    failed_events = [
        data
        for name, data in events
        if name == "task_failed"
    ]

    completed_events = [
        data
        for name, data in events
        if name == "task_completed"
    ]

    assert len(failed_events) == 1

    assert failed_events[0]["error_type"] == "RuntimeError"

    assert len(completed_events) == 1

    final_data = events[-1][1]

    assert final_data["success_count"] == 1

    assert final_data["failed_count"] == 1