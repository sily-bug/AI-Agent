import pytest

from react_agent.application.context import (
    ContextManager,
    estimate_tokens,
)

from react_agent.infrastructure.stores import (
    JsonMemoryStore,
)

from react_agent.domain.errors import AgentError


def test_isolated_long_term_memory(tmp_path):

    memory = JsonMemoryStore(
        tmp_path / "mem.json"
    )

    memory.put(
        "alice",
        "favorite",
        "A",
    )

    assert memory.get("alice") == {
        "favorite": "A",
    }

    assert memory.get("bob") == {}

    context = ContextManager(
        system_prompt="system",
        memory=memory,
    )

    alice_messages = context.build(
        user_id="alice",
        user_input="hello",
        history=[],
        summary="",
    )

    bob_messages = context.build(
        user_id="bob",
        user_input="hello",
        history=[],
        summary="",
    )

    assert any(
        "favorite" in item["content"]
        for item in alice_messages
    )

    assert not any(
        "favorite" in item["content"]
        for item in bob_messages
    )


def test_window_budget_and_summary():

    context = ContextManager(
        system_prompt="system",
        recent_turns=1,
        max_input_tokens=150,
    )

    history = [
        {
            "role": "user",
            "content": "old " * 100,
        },
        {
            "role": "assistant",
            "content": "ok " * 90,
        },
        {
            "role": "user",
            "content": "latest",
        },
        {
            "role": "assistant",
            "content": "recent",
        },
    ]

    messages = context.build(
        user_id="alice",
        user_input="current",
        history=history,
        summary="a big summary" * 30,
    )

    assert messages[-1]["content"] == "current"

    assert (
        estimate_tokens(messages)
        <= 150
    )

    assert not any(
        "old old" in item["content"]
        for item in messages
    )


def test_system_current_over_budget():

    context = ContextManager(
        system_prompt="system",
        max_input_tokens=10,
    )

    with pytest.raises(
        AgentError,
        match="CONTEXT_BUDGET_EXCEEDED",
    ):
        context.build(
            user_id="x",
            user_input="X" * 500,
            history=[],
            summary="",
        )


def test_explicit_memory_only():

    context = ContextManager(
        system_prompt="x"
    )

    assert context.memory_request(
        "记住: preferred_vendor=A"
    ) == (
        "preferred_vendor",
        "A",
    )

    assert (
        context.memory_request(
            "我喜欢A"
        )
        is None
    )