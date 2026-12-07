
import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from langchain_agent.prompts import (
    create_issue_prompt,
)


@pytest.fixture
def sample_input():
    return {
        "issue_id": "BUG-102",
        "facts": "模拟数据：工单已经修复。",
        "question": "是否修复？",
    }


def test_prompt_message_structure(sample_input):
    prompt = create_issue_prompt()

    messages = prompt.invoke(
        sample_input
    ).to_messages()

    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)


def test_prompt_variable_rendering(sample_input):
    prompt = create_issue_prompt()

    messages = prompt.invoke(
        sample_input
    ).to_messages()

    assert "BUG-102" in messages[1].content
    assert "工单已经修复" in messages[1].content
    assert "是否修复" in messages[1].content


def test_partial_variable(sample_input):
    prompt = create_issue_prompt()

    messages = prompt.invoke(
        sample_input
    ).to_messages()

    assert "研发工单" in messages[0].content

    # department 已固定，不是必需的运行时变量
    assert "department" not in prompt.input_variables


def test_optional_history(sample_input):
    prompt = create_issue_prompt()

    messages = prompt.invoke(
        sample_input
    ).to_messages()

    assert len(messages) == 2


def test_history_in_correct_position(sample_input):
    prompt = create_issue_prompt()

    history = [
        HumanMessage(content="上一轮问题"),
        AIMessage(content="上一轮回答"),
    ]

    data = {
        **sample_input,
        "history": history,
    }

    messages = prompt.invoke(data).to_messages()

    assert len(messages) == 4
    assert isinstance(messages[0], SystemMessage)
    assert messages[1].content == "上一轮问题"
    assert messages[2].content == "上一轮回答"
    assert isinstance(messages[3], HumanMessage)


def test_missing_required_variable(sample_input):
    prompt = create_issue_prompt()

    data = dict(sample_input)
    del data["question"]

    with pytest.raises(KeyError):
        prompt.invoke(data)


def test_braces_in_variable_are_literal(sample_input):
    prompt = create_issue_prompt()

    data = {
        **sample_input,
        "facts": '模拟数据：{"status": "fixed"}',
    }

    messages = prompt.invoke(data).to_messages()

    assert '{"status": "fixed"}' in messages[-1].content


def test_template_does_not_store_history(sample_input):
    prompt = create_issue_prompt()

    prompt.invoke({
        **sample_input,
        "history": [
            HumanMessage(content="临时历史消息"),
        ],
    })

    second = prompt.invoke(
        sample_input
    ).to_messages()

    assert len(second) == 2
    assert all(
        "临时历史消息" not in str(m.content)
        for m in second
    )
