
import asyncio

import pytest

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from langchain_agent.chains import (
    build_message_chain,
    build_text_chain,
)


@pytest.fixture
def sample_input():
    return {
        "issue_id": "BUG-102",
        "facts": "模拟记录：已经修复。",
        "question": "工单状态是什么？",
    }


def test_message_chain_returns_ai_message(sample_input):
    model = RunnableLambda(
        lambda x: AIMessage(content="已经修复")
    )

    result = build_message_chain(model).invoke(
        sample_input
    )

    assert isinstance(result, AIMessage)
    assert result.content == "已经修复"


def test_text_chain_returns_string(sample_input):
    model = RunnableLambda(
        lambda x: AIMessage(content="已经修复")
    )

    result = build_text_chain(model).invoke(
        sample_input
    )

    assert isinstance(result, str)
    assert result == "已经修复"


def test_model_receives_formatted_prompt(sample_input):
    received = {}

    def capture_model(prompt_value):
        received["messages"] = prompt_value.to_messages()
        return AIMessage(content="正常")

    model = RunnableLambda(capture_model)

    build_message_chain(model).invoke(sample_input)

    messages = received["messages"]

    assert len(messages) == 2
    assert "BUG-102" in messages[-1].content


def test_raw_chain_preserves_tool_calls(sample_input):
    response = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "query_issue",
                "args": {"issue_id": "BUG-102"},
                "id": "call_001",
                "type": "tool_call",
            }
        ],
    )

    model = RunnableLambda(lambda x: response)

    result = build_message_chain(model).invoke(
        sample_input
    )

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["name"] == "query_issue"


def test_text_parser_loses_tool_call_structure(sample_input):
    response = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "query_issue",
                "args": {"issue_id": "BUG-102"},
                "id": "call_001",
                "type": "tool_call",
            }
        ],
    )

    model = RunnableLambda(lambda x: response)

    result = build_text_chain(model).invoke(
        sample_input
    )

    assert result == ""


def test_model_failure_propagates(sample_input):
    def failing_model(prompt_value):
        raise RuntimeError("模拟模型故障")

    model = RunnableLambda(failing_model)

    chain = build_text_chain(model)

    with pytest.raises(
        RuntimeError,
        match="模拟模型故障",
    ):
        chain.invoke(sample_input)


def test_async_chain(sample_input):
    model = RunnableLambda(
        lambda x: AIMessage(content="异步正常")
    )

    chain = build_text_chain(model)

    result = asyncio.run(
        chain.ainvoke(sample_input)
    )

    assert result == "异步正常"


def test_chain_does_not_create_agent_loop(sample_input):
    calls = {"count": 0}

    def model_call(prompt_value):
        calls["count"] += 1
        return AIMessage(content="正常")

    model = RunnableLambda(model_call)

    chain = build_text_chain(model)

    result = chain.invoke(sample_input)

    assert result == "正常"
    assert calls["count"] == 1
