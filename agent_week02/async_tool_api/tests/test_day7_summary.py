
import asyncio

import pytest

from app.api.routes import executions

from app.schemas.execution import ToolExecutionResponse


pytestmark = pytest.mark.anyio


# ==================================================
# 辅助函数：创建测试任务
# ==================================================

def make_task(query="test"):

    return {
        "tool_name": "search",
        "arguments": {
            "query": query,
            "top_k": 1
        }
    }


# ==================================================
# 测试1：全部任务成功
# ==================================================

async def test_summary_all_success(api_client, monkeypatch):

    async def fake_executor(client, task, semaphore):

        return ToolExecutionResponse(
            tool_name=task.tool_name,
            success=True,
            result={"query": task.arguments["query"]},
            attempts=1
        )

    monkeypatch.setattr(
        executions,
        "execute_single_tool",
        fake_executor
    )

    response = await api_client.post(
        "/internal/batch-summary",
        json={
            "tasks": [
                make_task("A"),
                make_task("B")
            ]
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_tasks"] == 2
    assert data["success_count"] == 2
    assert data["failed_count"] == 0
    assert data["success_rate"] == 1.0
    assert data["duration_ms"] >= 0

    assert len(data["results"]) == 2
    assert all(item["success"] for item in data["results"])


# ==================================================
# 测试2：部分任务失败
# ==================================================

async def test_summary_partial_failure(api_client, monkeypatch):

    async def fake_executor(client, task, semaphore):

        if task.tool_name == "unknown":

            return ToolExecutionResponse(
                tool_name="unknown",
                success=False,
                error="Tool 'unknown' not found",
                error_type="ToolNotFound",
                attempts=0
            )

        return ToolExecutionResponse(
            tool_name=task.tool_name,
            success=True,
            result={"ok": True},
            attempts=1
        )

    monkeypatch.setattr(
        executions,
        "execute_single_tool",
        fake_executor
    )

    response = await api_client.post(
        "/internal/batch-summary",
        json={
            "tasks": [
                make_task("A"),
                make_task("B"),
                {
                    "tool_name": "unknown",
                    "arguments": {}
                }
            ]
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_tasks"] == 3
    assert data["success_count"] == 2
    assert data["failed_count"] == 1
    assert data["success_rate"] == 0.6667

    assert data["results"][2]["success"] is False
    assert data["results"][2]["error_type"] == "ToolNotFound"
    assert data["results"][2]["attempts"] == 0


# ==================================================
# 测试3：全部任务失败
# ==================================================

async def test_summary_all_failure(api_client, monkeypatch):

    async def fake_executor(client, task, semaphore):

        return ToolExecutionResponse(
            tool_name=task.tool_name,
            success=False,
            error="Simulated provider failure",
            error_type="ProviderHTTPError",
            attempts=3
        )

    monkeypatch.setattr(
        executions,
        "execute_single_tool",
        fake_executor
    )

    response = await api_client.post(
        "/internal/batch-summary",
        json={
            "tasks": [
                make_task("A"),
                make_task("B")
            ]
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_tasks"] == 2
    assert data["success_count"] == 0
    assert data["failed_count"] == 2
    assert data["success_rate"] == 0.0

    assert all(
        item["attempts"] == 3
        for item in data["results"]
    )


# ==================================================
# 测试4：空任务列表返回 422
# ==================================================

async def test_summary_empty_tasks(api_client):

    response = await api_client.post(
        "/internal/batch-summary",
        json={"tasks": []}
    )

    assert response.status_code == 422


# ==================================================
# 测试5：超过10个任务返回422
# ==================================================

async def test_summary_too_many_tasks(api_client):

    response = await api_client.post(
        "/internal/batch-summary",
        json={
            "tasks": [
                make_task(str(i))
                for i in range(11)
            ]
        }
    )

    assert response.status_code == 422


# ==================================================
# 测试6：验证最大并发限制为3
# ==================================================

async def test_summary_respects_semaphore(
    api_client,
    monkeypatch
):

    active = 0
    peak_active = 0

    async def fake_executor(client, task, semaphore):

        nonlocal active, peak_active

        async with semaphore:

            active += 1

            peak_active = max(
                peak_active,
                active
            )

            try:

                await asyncio.sleep(0.02)

                return ToolExecutionResponse(
                    tool_name=task.tool_name,
                    success=True,
                    result={"ok": True},
                    attempts=1
                )

            finally:

                active -= 1

    monkeypatch.setattr(
        executions,
        "execute_single_tool",
        fake_executor
    )

    response = await api_client.post(
        "/internal/batch-summary",
        json={
            "tasks": [
                make_task(str(i))
                for i in range(10)
            ]
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_tasks"] == 10
    assert data["success_count"] == 10

    # 所有任务都已经释放名额
    assert active == 0

    # 本项目配置 MAX_CONCURRENT_TOOLS=3
    assert peak_active == 3


# ==================================================
# 测试7：结果顺序与提交顺序一致
# ==================================================

async def test_summary_preserves_result_order(
    api_client,
    monkeypatch
):

    completion_order = []

    delays = {
        "slow": 0.05,
        "fast": 0.005,
        "middle": 0.02
    }

    async def fake_executor(client, task, semaphore):

        query = task.arguments["query"]

        await asyncio.sleep(delays[query])

        completion_order.append(query)

        return ToolExecutionResponse(
            tool_name=task.tool_name,
            success=True,
            result={"query": query},
            attempts=1
        )

    monkeypatch.setattr(
        executions,
        "execute_single_tool",
        fake_executor
    )

    response = await api_client.post(
        "/internal/batch-summary",
        json={
            "tasks": [
                make_task("slow"),
                make_task("fast"),
                make_task("middle")
            ]
        }
    )

    assert response.status_code == 200

    data = response.json()

    returned_order = [
        item["result"]["query"]
        for item in data["results"]
    ]

    # 工具完成顺序
    assert completion_order == [
        "fast",
        "middle",
        "slow"
    ]

    # gather 返回结果保持提交顺序
    assert returned_order == [
        "slow",
        "fast",
        "middle"
    ]


# ==================================================
# 测试8：意外异常不会导致整个批次失败
# ==================================================

async def test_summary_unexpected_exception_isolated(
    api_client,
    monkeypatch
):

    async def fake_executor(client, task, semaphore):

        if task.arguments["query"] == "boom":

            raise RuntimeError("Simulated unexpected error")

        return ToolExecutionResponse(
            tool_name=task.tool_name,
            success=True,
            result={"ok": True},
            attempts=1
        )

    monkeypatch.setattr(
        executions,
        "execute_single_tool",
        fake_executor
    )

    response = await api_client.post(
        "/internal/batch-summary",
        json={
            "tasks": [
                make_task("normal"),
                make_task("boom")
            ]
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_tasks"] == 2
    assert data["success_count"] == 1
    assert data["failed_count"] == 1
    assert data["success_rate"] == 0.5

    failed = data["results"][1]

    assert failed["success"] is False
    assert failed["error_type"] == "RuntimeError"
    assert failed["attempts"] == 0
