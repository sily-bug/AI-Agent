
import asyncio
import json
from types import SimpleNamespace

import pytest

from agent.loop import agent_run
from llm.client import (
    LLMAdapterError,
    Week3ToolCallingAdapter,
)
from tools.registry import build_registry


# ============================================
# 1. 模拟 OpenAI 兼容 SDK 响应
# ============================================

def make_tool_call(call_id, name, arguments):

    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(
            name=name,
            arguments=json.dumps(
                arguments,
                ensure_ascii=False,
            ),
        ),
    )


def make_completion(
    content=None,
    tool_calls=None,
    finish_reason="stop",
):

    message = SimpleNamespace(
        role="assistant",
        content=content,
        tool_calls=tool_calls,
    )

    choice = SimpleNamespace(
        message=message,
        finish_reason=finish_reason,
    )

    return SimpleNamespace(
        choices=[choice]
    )


# ============================================
# 2. 模拟第三周 SDK 客户端
# ============================================

class FakeCompletions:

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    async def create(self, **kwargs):
        self.requests.append(kwargs)

        if not self.responses:
            raise AssertionError("没有剩余的模拟响应")

        return self.responses.pop(0)


def build_fake_adapter(responses):

    completions = FakeCompletions(responses)

    fake_client = SimpleNamespace(
        config=SimpleNamespace(
            model="deepseek-flash",
            temperature=0.2,
        ),
        async_client=SimpleNamespace(
            chat=SimpleNamespace(
                completions=completions,
            )
        ),
    )

    adapter = Week3ToolCallingAdapter(
        fake_client,
        max_tokens=512,
    )

    return adapter, completions


def base_messages():
    return [
        {
            "role": "system",
            "content": "你是一个工具调用助手",
        },
        {
            "role": "user",
            "content": "查询a商品库存并计算两倍",
        },
    ]


# ============================================
# 3. 测试 SDK 工具调用响应的转换
# ============================================

def test_adapter_normalizes_tool_calls():

    completion = make_completion(
        content=None,
        tool_calls=[
            make_tool_call(
                "call_001",
                "search_mock",
                {"query": "a商品"},
            )
        ],
        finish_reason="tool_calls",
    )

    adapter, endpoint = build_fake_adapter(
        [completion]
    )

    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_mock",
                "description": "模拟库存查询",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"}
                    },
                    "required": ["query"],
                },
            },
        },
    ]

    result = asyncio.run(
        adapter.acomplete(
            messages=base_messages(),
            tools=tools,
        )
    )

    assert result["role"] == "assistant"
    assert result["content"] is None

    call = result["tool_calls"][0]

    assert call["id"] == "call_001"
    assert call["function"]["name"] == "search_mock"

    assert json.loads(
        call["function"]["arguments"]
    ) == {"query": "a商品"}

    # 验证请求确实包含工具描述
    request = endpoint.requests[0]

    assert request["model"] == "deepseek-flash"
    assert request["tools"] == tools
    assert request["tool_choice"] == "auto"


# ============================================
# 4. 测试适配器与 Agent Loop 完整集成
# ============================================

def test_adapter_agent_loop_two_tool_rounds():

    responses = [
        # 第一次 LLM 返回查询工具调用
        make_completion(
            tool_calls=[
                make_tool_call(
                    "call_search",
                    "search_mock",
                    {"query": "a商品"},
                )
            ],
            finish_reason="tool_calls",
        ),

        # 第二次 LLM 返回计算器调用
        make_completion(
            tool_calls=[
                make_tool_call(
                    "call_calculator",
                    "calculator",
                    {
                        "a": 120,
                        "b": 2,
                        "operation": "multiply",
                    },
                )
            ],
            finish_reason="tool_calls",
        ),

        # 第三次 LLM 返回最终答案
        make_completion(
            content="A商品库存120件，两倍为240件。",
        ),
    ]

    adapter, endpoint = build_fake_adapter(
        responses
    )

    result = asyncio.run(
        agent_run(
            llm=adapter,
            registry=build_registry(),
            messages=base_messages(),
            allowed_tools={
                "search_mock",
                "calculator",
            },
            max_rounds=5,
        )
    )

    assert result.model_calls == 3
    assert result.tool_requests == 2
    assert len(result.messages) == 7

    assert result.answer == (
        "A商品库存120件，两倍为240件。"
    )

    # 第一次工具结果应当对应搜索请求
    search_result = result.messages[3]

    assert (
        search_result["tool_call_id"]
        == "call_search"
    )

    assert (
        json.loads(
            search_result["content"]
        )["data"]["items"][0]["stock"]
        == 120
    )

    # 第二次工具结果应当对应计算请求
    calculate_result = result.messages[5]

    assert (
        calculate_result["tool_call_id"]
        == "call_calculator"
    )

    assert (
        json.loads(
            calculate_result["content"]
        )["data"]["result"]
        == 240
    )

    # 确认确实进行了三次 SDK 请求
    assert len(endpoint.requests) == 3

    # 第二次请求应包含第一次工具结果
    second_messages = endpoint.requests[1]["messages"]

    assert second_messages[-1]["role"] == "tool"
    assert (
        second_messages[-1]["tool_call_id"]
        == "call_search"
    )

    # 第三次请求应包含第二次工具结果
    third_messages = endpoint.requests[2]["messages"]

    assert third_messages[-1]["role"] == "tool"
    assert (
        third_messages[-1]["tool_call_id"]
        == "call_calculator"
    )


# ============================================
# 5. 测试没有可用工具时的正常回答
# ============================================

def test_adapter_without_tools():

    completion = make_completion(
        content="你好",
    )

    adapter, endpoint = build_fake_adapter(
        [completion]
    )

    result = asyncio.run(
        adapter.acomplete(
            messages=base_messages(),
            tools=[],
        )
    )

    assert result["role"] == "assistant"
    assert result["content"] == "你好"

    request = endpoint.requests[0]

    assert "tools" not in request
    assert "tool_choice" not in request


# ============================================
# 6. 测试模型输出被截断
# ============================================

def test_truncated_llm_response_rejected():

    completion = make_completion(
        content="未完成的回答",
        finish_reason="length",
    )

    adapter, _ = build_fake_adapter(
        [completion]
    )

    with pytest.raises(
        LLMAdapterError,
        match="Token 上限",
    ):
        asyncio.run(
            adapter.acomplete(
                messages=base_messages(),
                tools=[],
            )
        )
