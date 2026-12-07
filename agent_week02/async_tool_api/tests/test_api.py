import pytest


# =========================
# 1. 健康检查
# =========================

@pytest.mark.anyio
async def test_health_check(api_client):

    response = await api_client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
        "service": "async_tool_api"
    }


# =========================
# 2. 获取工具列表
# =========================

@pytest.mark.anyio
async def test_get_tools(api_client):

    response = await api_client.get("/tools")

    assert response.status_code == 200

    data = response.json()

    assert len(data["tools"]) == 2

    tool_names = [
        tool["name"]
        for tool in data["tools"]
    ]

    assert "calculator" in tool_names
    assert "search" in tool_names


# =========================
# 3. 获取指定工具
# =========================

@pytest.mark.anyio
async def test_get_calculator(api_client):

    response = await api_client.get(
        "/tools/calculator"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["name"] == "calculator"

    assert data["endpoint"] == "/tools/calculator"


# =========================
# 4. 未知工具
# =========================

@pytest.mark.anyio
async def test_unknown_tool(api_client):

    response = await api_client.get(
        "/tools/unknown"
    )

    assert response.status_code == 404


# =========================
# 5. Provider 健康检查
# =========================

@pytest.mark.anyio
async def test_provider_health(api_client):

    response = await api_client.get(
        "/internal/provider-health"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"

    assert data["provider"]["service"] == "tool_provider"


# =========================
# 6. 空任务列表
# =========================

@pytest.mark.anyio
async def test_empty_batch_tasks(api_client):

    response = await api_client.post(
        "/internal/batch-concurrent",
        json={
            "tasks": []
        }
    )

    assert response.status_code == 422


# =========================
# 7. 超过最大任务数量
# =========================

@pytest.mark.anyio
async def test_too_many_batch_tasks(api_client):

    response = await api_client.post(
        "/internal/batch-concurrent",
        json={
            "tasks": [
                {
                    "tool_name": "unknown",
                    "arguments": {}
                }
                for _ in range(11)
            ]
        }
    )

    assert response.status_code == 422


# =========================
# 8. 串行批量执行
# =========================

@pytest.mark.anyio
async def test_batch_sequential(api_client):

    response = await api_client.post(
        "/internal/batch-sequential",
        json={
            "tasks": [
                {
                    "tool_name": "search",
                    "arguments": {
                        "query": "sequential-test",
                        "top_k": 1,
                        "delay_seconds": 0
                    }
                }
            ]
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["mode"] == "sequential"

    assert len(data["results"]) == 1

    assert data["results"][0]["success"] is True


# =========================
# 9. 并发批量执行
# =========================

@pytest.mark.anyio
async def test_batch_concurrent(api_client):

    response = await api_client.post(
        "/internal/batch-concurrent",
        json={
            "tasks": [
                {
                    "tool_name": "search",
                    "arguments": {
                        "query": "task-1",
                        "top_k": 1,
                        "delay_seconds": 0
                    }
                },
                {
                    "tool_name": "search",
                    "arguments": {
                        "query": "task-2",
                        "top_k": 1,
                        "delay_seconds": 0
                    }
                }
            ]
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["mode"] == "concurrent"

    assert len(data["results"]) == 2

    assert all(
        result["success"]
        for result in data["results"]
    )