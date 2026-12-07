
import asyncio
import json
from copy import deepcopy

import pytest

from agent.loop import (
    InvalidModelResponse,
    MaxRoundsExceeded,
    agent_run,
)
from tools.registry import build_registry


class ScriptedLLM:
    """依次返回预置响应，不访问真实 LLM。"""

    def __init__(self, responses):
        self.responses = deepcopy(responses)
        self.received = []

    async def acomplete(self, *, messages, tools):
        self.received.append({
            "messages": deepcopy(messages),
            "tools": deepcopy(tools),
        })

        if not self.responses:
            raise AssertionError("预置模型响应数量不足")

        return self.responses.pop(0)


def tool_call(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(
                arguments,
                ensure_ascii=False,
            ),
        },
    }


def tool_response(*calls):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": list(calls),
    }


def base_messages():
    return [
        {
            "role": "system",
            "content": "你是库存查询助手",
        },
        {
            "role": "user",
            "content": "查询 A 商品库存并计算两倍",
        },
    ]


def run_agent(
    llm,
    *,
    allowed_tools,
    max_rounds=8,
    registry=None,
):
    return asyncio.run(
        agent_run(
            llm=llm,
            registry=registry or build_registry(),
            messages=base_messages(),
            allowed_tools=allowed_tools,
            max_rounds=max_rounds,
        )
    )


# =====================================================
# 1. 连续执行两轮工具调用
# =====================================================

def test_two_sequential_tool_calls():
    llm = ScriptedLLM([
        tool_response(
            tool_call(
                "call_search",
                "search_mock",
                {"query": "a商品"},
            )
        ),
        tool_response(
            tool_call(
                "call_calculate",
                "calculator",
                {
                    "a": 120,
                    "b": 2,
                    "operation": "multiply",
                },
            )
        ),
        {
            "role": "assistant",
            "content": "A 商品库存 120 件，两倍为 240 件。",
        },
    ])

    original = base_messages()

    result = asyncio.run(
        agent_run(
            llm=llm,
            registry=build_registry(),
            messages=original,
            allowed_tools={"search_mock", "calculator"},
        )
    )

    assert result.model_calls == 3
    assert result.tool_requests == 2

    assert result.answer == (
        "A 商品库存 120 件，两倍为 240 件。"
    )

    assert len(result.messages) == 7

    assert [m["role"] for m in result.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]

    # 不修改外部消息
    assert original == base_messages()

    # 验证每次请求时的消息数量
    assert [
        len(r["messages"])
        for r in llm.received
    ] == [2, 4, 6]

    # 第一次工具调用结果
    assert result.messages[3]["tool_call_id"] == "call_search"

    assert (
        json.loads(
            result.messages[3]["content"]
        )["data"]["items"][0]["stock"]
        == 120
    )

    # 第二次工具调用结果
    assert (
        result.messages[5]["tool_call_id"]
        == "call_calculate"
    )

    assert (
        json.loads(
            result.messages[5]["content"]
        )["data"]["result"]
        == 240
    )


# =====================================================
# 2. 模型直接回答
# =====================================================

def test_direct_final_answer():
    llm = ScriptedLLM([
        {
            "role": "assistant",
            "content": "你好",
        }
    ])

    result = run_agent(
        llm,
        allowed_tools=set(),
    )

    assert result.model_calls == 1
    assert result.tool_requests == 0
    assert len(result.messages) == 3

    assert llm.received[0]["tools"] == []


# =====================================================
# 3. 工具执行失败后把异常结果反馈给 LLM
# =====================================================

def test_tool_error_is_returned_to_llm():
    llm = ScriptedLLM([
        tool_response(
            tool_call(
                "call_error",
                "calculator",
                {
                    "a": 10,
                    "b": 0,
                    "operation": "divide",
                },
            )
        ),
        {
            "role": "assistant",
            "content": "不能除以零",
        },
    ])

    result = run_agent(
        llm,
        allowed_tools={"calculator"},
    )

    assert result.model_calls == 2

    assert (
        result.messages[3]["tool_call_id"]
        == "call_error"
    )

    assert (
        json.loads(
            result.messages[3]["content"]
        )["error"]["type"]
        == "DivisionByZero"
    )

    # 确认第二次 LLM 请求包含对应的 Tool 结果
    assert (
        llm.received[1]["messages"][-1]["tool_call_id"]
        == "call_error"
    )


# =====================================================
# 4. 空授权集合不能被绕过
# =====================================================

def test_empty_allowlist_is_not_overridden():
    llm = ScriptedLLM([
        tool_response(
            tool_call(
                "c1",
                "calculator",
                {
                    "a": 1,
                    "b": 2,
                    "operation": "add",
                },
            )
        ),
        {
            "role": "assistant",
            "content": "无权执行",
        },
    ])

    result = run_agent(
        llm,
        allowed_tools=set(),
    )

    assert llm.received[0]["tools"] == []

    assert (
        json.loads(
            result.messages[3]["content"]
        )["error"]["type"]
        == "ToolNotAllowed"
    )


# =====================================================
# 5. 达到最大轮数时，不再执行末轮工具
# =====================================================

def test_max_rounds_exceeded_without_last_round_tool_execution(
    monkeypatch,
):
    llm = ScriptedLLM([
        tool_response(
            tool_call(
                "c1",
                "calculator",
                {
                    "a": 10,
                    "b": 20,
                    "operation": "add",
                },
            )
        ),
    ])

    registry = build_registry()

    async def must_not_execute(
        *,
        name,
        arguments_json,
        allowed_tools,
    ):
        raise AssertionError("最后一轮不应执行工具")

    monkeypatch.setattr(
        registry,
        "execute",
        must_not_execute,
    )

    with pytest.raises(
        MaxRoundsExceeded,
        match="末轮工具调用未执行",
    ):
        run_agent(
            llm,
            allowed_tools={"calculator"},
            max_rounds=1,
            registry=registry,
        )

    assert len(llm.received) == 1


# =====================================================
# 6. 模型空响应应被拒绝
# =====================================================

def test_empty_response_is_invalid():
    llm = ScriptedLLM([
        {
            "role": "assistant",
            "content": "",
        }
    ])

    with pytest.raises(InvalidModelResponse):
        run_agent(
            llm,
            allowed_tools={"calculator"},
        )


# =====================================================
# 7. 一次模型响应包含两个工具调用
# =====================================================

def test_multiple_calls_in_one_model_response():

    # 刻意让 call_002 排在 call_001 前面
    # 验证程序不会按 ID 字符排序错误配对

    llm = ScriptedLLM([
        tool_response(
            tool_call(
                "call_002",
                "search_mock",
                {"query": "b商品"},
            ),
            tool_call(
                "call_001",
                "search_mock",
                {"query": "a商品"},
            ),
        ),
        {
            "role": "assistant",
            "content": "两种库存已查询",
        },
    ])

    result = run_agent(
        llm,
        allowed_tools={"search_mock"},
    )

    assert result.model_calls == 2
    assert result.tool_requests == 2
    assert len(result.messages) == 6

    first_result = result.messages[3]
    second_result = result.messages[4]

    # call_002 对应 B 商品
    assert first_result["tool_call_id"] == "call_002"

    assert (
        json.loads(
            first_result["content"]
        )["data"]["items"][0]["stock"]
        == 80
    )

    # call_001 对应 A 商品
    assert second_result["tool_call_id"] == "call_001"

    assert (
        json.loads(
            second_result["content"]
        )["data"]["items"][0]["stock"]
        == 120
    )

    # 第二轮 LLM 收到两个正确关联的工具结果
    assert [
        m["tool_call_id"]
        for m in llm.received[1]["messages"][-2:]
    ] == ["call_002", "call_001"]


# =====================================================
# 8. 非法工具调用结构应被拒绝
# =====================================================

def test_malformed_tool_call_is_rejected():
    llm = ScriptedLLM([
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": {"a": 10},
                    },
                }
            ],
        }
    ])

    with pytest.raises(InvalidModelResponse):
        run_agent(
            llm,
            allowed_tools={"calculator"},
        )


# =====================================================
# 9. 新增：一个工具失败时不能影响另一个结果配对
# =====================================================

def test_failed_tool_does_not_shift_next_tool_result():
    llm = ScriptedLLM([
        tool_response(
            tool_call(
                "err_id",
                "calculator",
                {
                    "a": 10,
                    "b": 0,
                    "operation": "divide",
                },
            ),
            tool_call(
                "ok_id",
                "calculator",
                {
                    "a": 1,
                    "b": 2,
                    "operation": "add",
                },
            ),
        ),
        {
            "role": "assistant",
            "content": "第二次计算为 3",
        },
    ])

    result = run_agent(
        llm,
        allowed_tools={"calculator"},
    )

    # 第一个 ID 必须关联失败结果
    assert result.messages[3]["tool_call_id"] == "err_id"

    assert (
        json.loads(
            result.messages[3]["content"]
        )["error"]["type"]
        == "DivisionByZero"
    )

    # 第二个 ID 必须关联成功结果
    assert result.messages[4]["tool_call_id"] == "ok_id"

    assert (
        json.loads(
            result.messages[4]["content"]
        )["data"]["result"]
        == 3
    )


# =====================================================
# 10. 新增：跨轮次重复使用调用 ID 应被拒绝
# =====================================================

def test_duplicate_call_id_across_rounds_is_rejected():
    llm = ScriptedLLM([
        tool_response(
            tool_call(
                "same_id",
                "calculator",
                {
                    "a": 1,
                    "b": 2,
                    "operation": "add",
                },
            )
        ),
        tool_response(
            tool_call(
                "same_id",
                "calculator",
                {
                    "a": 3,
                    "b": 4,
                    "operation": "add",
                },
            )
        ),
    ])

    with pytest.raises(
        InvalidModelResponse,
        match="工具调用 ID 重复",
    ):
        run_agent(
            llm,
            allowed_tools={"calculator"},
            max_rounds=3,
        )
