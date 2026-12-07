
import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from langchain_agent.messages import (
    append_successful_turn,
    build_messages,
)


def test_build_messages():
    messages = build_messages("你好")

    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)


def test_build_with_history():
    history = [
        HumanMessage(content="第一轮问题"),
        AIMessage(content="第一轮回答"),
    ]

    messages = build_messages("第二轮问题", history)

    assert len(messages) == 4
    assert messages[1].content == "第一轮问题"
    assert messages[2].content == "第一轮回答"
    assert messages[3].content == "第二轮问题"


def test_reject_empty_question():
    with pytest.raises(ValueError):
        build_messages("   ")


def test_append_successful_turn():
    history = []

    append_successful_turn(
        history,
        "你好",
        AIMessage(content="你好"),
    )

    assert len(history) == 2
    assert isinstance(history[0], HumanMessage)
    assert isinstance(history[1], AIMessage)
