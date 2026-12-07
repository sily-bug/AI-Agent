
import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from langchain_agent.models import (
    ask_async,
    ask_sync,
    summarize_response,
)


def test_sync_success():
    model = Mock()
    model.invoke.return_value = AIMessage(
        content="测试成功"
    )

    history = []

    result = ask_sync(model, "你好", history)

    assert result.content == "测试成功"
    assert len(history) == 2
    model.invoke.assert_called_once()


def test_sync_failure_keeps_history():
    model = Mock()
    model.invoke.side_effect = TimeoutError(
        "模拟模型超时"
    )

    history = []

    with pytest.raises(TimeoutError):
        ask_sync(model, "你好", history)

    assert history == []


def test_async_success():
    model = Mock()
    model.ainvoke = AsyncMock(
        return_value=AIMessage(
            content="异步成功"
        )
    )

    history = []

    result = asyncio.run(
        ask_async(model, "你好", history)
    )

    assert result.content == "异步成功"
    assert len(history) == 2
    model.ainvoke.assert_awaited_once()


def test_async_failure_keeps_history():
    model = Mock()
    model.ainvoke = AsyncMock(
        side_effect=TimeoutError("模拟超时")
    )

    history = []

    with pytest.raises(TimeoutError):
        asyncio.run(
            ask_async(model, "你好", history)
        )

    assert history == []


def test_invalid_model_response():
    model = Mock()
    model.invoke.return_value = "不是 AIMessage"

    history = []

    with pytest.raises(TypeError):
        ask_sync(model, "你好", history)

    assert history == []


def test_tool_call_not_executed():
    model = Mock()

    model.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "update_issue",
                "args": {
                    "issue_id": "BUG-102"
                },
                "id": "call_001",
                "type": "tool_call",
            }
        ],
    )

    result = ask_sync(model, "修改工单")

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["name"] == "update_issue"

    # 模型调用层只返回请求，不会执行工具。
    assert result.content == ""


def test_multi_turn_messages():
    model = Mock()

    model.invoke.side_effect = [
        AIMessage(content="第一轮回答"),
        AIMessage(content="第二轮回答"),
    ]

    history = []

    ask_sync(model, "第一轮问题", history)
    ask_sync(model, "第二轮问题", history)

    second_messages = model.invoke.call_args.args[0]

    assert len(second_messages) == 4
    assert isinstance(second_messages[0], SystemMessage)
    assert isinstance(second_messages[1], HumanMessage)
    assert isinstance(second_messages[2], AIMessage)
    assert isinstance(second_messages[3], HumanMessage)

    assert len(history) == 4


def test_missing_token_usage():
    response = AIMessage(
        content="正常回答",
        usage_metadata=None,
    )

    info = summarize_response(response)

    assert info["content"] == "正常回答"
    assert info["usage_metadata"] is None
    assert info["finish_reason"] is None
