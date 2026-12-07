
import pytest

from agent.lifecycle import (
    LifecycleAgent,
    ModelDecision,
    RunStatus,
    ToolCall,
)
from agent.session import SessionStore


class ScriptedLLM:
    """按预设顺序返回模型决策。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.inputs = []

    async def generate(self, messages):
        self.inputs.append(list(messages))
        value = self.responses.pop(0)

        if isinstance(value, Exception):
            raise value

        return value


def call(call_id="c1", name="search_quote"):
    return ModelDecision(
        tool_call=ToolCall(
            call_id,
            name,
            {"vendor": "A"},
        )
    )


async def good_tool(request):
    return "A:100"


@pytest.mark.asyncio
async def test_immediate_success_persists_only_finished_turn():
    store = SessionStore()

    runner = LifecycleAgent(
        llm=ScriptedLLM(["采购建议：A"]),
        store=store,
        tool_executor=good_tool,
        max_model_calls=2,
    )

    result = await runner.run(
        "s1", "帮我比较报价"
    )

    assert result.status == RunStatus.COMPLETED
    assert (result.model_calls, result.tool_calls) == (1, 0)
    assert [
        m["role"] for m in store.get("s1").messages
    ] == ["user", "assistant"]


@pytest.mark.asyncio
async def test_tool_then_final_and_call_id_pairing():
    store = SessionStore()
    llm = ScriptedLLM([
        call("t17"),
        "A 的报价较低",
    ])

    runner = LifecycleAgent(
        llm=llm,
        store=store,
        tool_executor=good_tool,
        max_model_calls=2,
    )

    result = await runner.run("s1", "请查询 A")

    assert result.status == RunStatus.COMPLETED
    assert (result.model_calls, result.tool_calls) == (2, 1)

    history = llm.inputs[1]

    assert history[-2]["tool_calls"][0]["id"] == "t17"
    assert history[-1]["tool_call_id"] == "t17"
    assert history[-1]["content"] == "A:100"

    assert len(store.get("s1").messages) == 2


@pytest.mark.asyncio
async def test_last_round_tool_is_blocked_before_execution():
    count = 0

    async def tool(_):
        nonlocal count
        count += 1
        return "ok"

    store = SessionStore()

    runner = LifecycleAgent(
        llm=ScriptedLLM([call()]),
        store=store,
        tool_executor=tool,
        max_model_calls=1,
    )

    result = await runner.run("s", "查询")

    assert result.status == RunStatus.MAX_ROUNDS_EXCEEDED
    assert (
        result.model_calls,
        result.tool_calls,
        count,
    ) == (1, 0, 0)

    assert store.get("s").messages == []


@pytest.mark.asyncio
async def test_second_tool_blocked_after_first_tool():
    count = 0

    async def tool(_):
        nonlocal count
        count += 1
        return "ok"

    store = SessionStore()

    runner = LifecycleAgent(
        llm=ScriptedLLM([
            call("c1"),
            call("c2"),
        ]),
        store=store,
        tool_executor=tool,
        max_model_calls=2,
    )

    result = await runner.run("s", "查询")

    assert result.status == RunStatus.MAX_ROUNDS_EXCEEDED
    assert (
        result.model_calls,
        result.tool_calls,
        count,
    ) == (2, 1, 1)

    assert store.get("s").messages == []


@pytest.mark.asyncio
async def test_llm_exception_does_not_commit_failed_turn():
    store = SessionStore()

    original = [
        {"role": "user", "content": "旧问题"},
        {"role": "assistant", "content": "旧答案"},
    ]
    store.get("s").messages.extend(original)

    runner = LifecycleAgent(
        llm=ScriptedLLM([
            RuntimeError("down")
        ]),
        store=store,
        tool_executor=good_tool,
    )

    result = await runner.run("s", "新问题")

    assert result.status == RunStatus.FAILED
    assert result.error_type == "RuntimeError"
    assert store.get("s").messages == original


@pytest.mark.asyncio
async def test_invalid_model_response_is_failure():
    store = SessionStore()

    runner = LifecycleAgent(
        llm=ScriptedLLM([ModelDecision()]),
        store=store,
        tool_executor=good_tool,
    )

    result = await runner.run("s", "查询")

    assert result.status == RunStatus.FAILED
    assert result.error_type == "InvalidModelResponse"
    assert store.get("s").messages == []


@pytest.mark.asyncio
async def test_tool_exception_fails_and_is_not_committed():
    async def broken_tool(_):
        raise OSError("tool unavailable")

    store = SessionStore()

    runner = LifecycleAgent(
        llm=ScriptedLLM([call()]),
        store=store,
        tool_executor=broken_tool,
    )

    result = await runner.run("s", "查询")

    assert result.status == RunStatus.FAILED
    assert result.tool_calls == 1
    assert result.error_type == "OSError"
    assert store.get("s").messages == []


@pytest.mark.asyncio
async def test_working_context_does_not_duplicate_user_input():
    class ContextSpy:
        def __init__(self):
            self.called = []

        def build(
            self, *, history, user_input, user_id=None
        ):
            self.called.append((user_id, user_input))
            return [
                {
                    "role": "system",
                    "content": "历史摘要",
                },
                {
                    "role": "user",
                    "content": user_input,
                },
            ]

    cm = ContextSpy()
    llm = ScriptedLLM(["完成"])

    runner = LifecycleAgent(
        llm=llm,
        store=SessionStore(),
        tool_executor=good_tool,
        context_manager=cm,
    )

    result = await runner.run(
        "s", "新问题", user_id="u1"
    )

    assert result.status == RunStatus.COMPLETED
    assert cm.called == [("u1", "新问题")]

    assert sum(
        m["role"] == "user"
        for m in llm.inputs[0]
    ) == 1


def test_invalid_max_model_calls_is_rejected():
    with pytest.raises(ValueError):
        LifecycleAgent(
            llm=ScriptedLLM([]),
            store=SessionStore(),
            tool_executor=good_tool,
            max_model_calls=0,
        )


@pytest.mark.asyncio
async def test_failure_after_tool_cannot_undo_tool_side_effect():
    recorded = []

    async def side_effect_tool(request):
        recorded.append(request.name)
        return "done"

    store = SessionStore()

    runner = LifecycleAgent(
        llm=ScriptedLLM([
            call(),
            RuntimeError("failed"),
        ]),
        store=store,
        tool_executor=side_effect_tool,
        max_model_calls=2,
    )

    result = await runner.run("s", "请求")

    assert result.status == RunStatus.FAILED
    assert store.get("s").messages == []
    assert recorded == ["search_quote"]
