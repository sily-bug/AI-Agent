
import asyncio

import pytest

from agent.loop import Agent
from agent.session import SessionStore
from agent.memory import JsonMemoryStore
from agent.context_manager import (
    ContextManager,
    ContextBudgetExceeded,
    estimate_tokens,
)


class RecordingLLM:
    def __init__(self):
        self.calls = []

    async def generate(self, messages):
        self.calls.append([
            message.copy() for message in messages
        ])
        return "OK"


# 测试 1：裁剪模型输入，但不删除完整历史
def test_recent_window_preserves_full_history():
    model = RecordingLLM()
    store = SessionStore()

    context = ContextManager(
        recent_turns=1,
        max_input_tokens=1000,
        use_summary=False,
    )

    agent = Agent(model, store, context)

    async def scenario():
        await agent.run("A", "第一轮")
        await agent.run("A", "第二轮")
        await agent.run("A", "第三轮")

    asyncio.run(scenario())

    # 第三次模型调用：上一轮 2 条 + 当前 User 1 条
    assert len(model.calls[-1]) == 3
    assert model.calls[-1][0]["content"] == "第二轮"

    # SessionStore 仍保存全部三轮对话
    assert len(store.get("A").messages) == 6


# 测试 2：旧历史的重要工单可进入摘要
def test_summary_preserves_old_ticket():
    model = RecordingLLM()
    store = SessionStore()

    context = ContextManager(
        recent_turns=1,
        max_input_tokens=1000,
        use_summary=True,
    )

    agent = Agent(model, store, context)

    async def scenario():
        await agent.run("A", "查询工单 T1008")
        await agent.run("A", "讨论处理流程")
        await agent.run("A", "之前是什么工单？")

    asyncio.run(scenario())

    third_call = model.calls[-1]

    assert any(
        message["role"] == "system"
        and "T1008" in message["content"]
        for message in third_call
    )


# 测试 3：模型输入满足估算预算
def test_context_budget():
    model = RecordingLLM()
    store = SessionStore()

    context = ContextManager(
        recent_turns=3,
        max_input_tokens=50,
        use_summary=False,
    )

    agent = Agent(model, store, context)

    async def scenario():
        await agent.run("A", "第一轮：" + "字" * 20)
        await agent.run("A", "第二轮：" + "字" * 20)
        await agent.run("A", "继续")

    asyncio.run(scenario())

    assert estimate_tokens(model.calls[-1]) <= 50
    assert model.calls[-1][-1]["content"] == "继续"
    assert len(store.get("A").messages) == 6


# 测试 4：长期记忆持久化及用户隔离
def test_long_term_memory(tmp_path):
    path = tmp_path / "memory.json"

    memory = JsonMemoryStore(str(path))
    memory.remember("U1", "工单编号", "T1008")

    # 重新创建对象，模拟重新读取磁盘文件
    memory = JsonMemoryStore(str(path))

    assert memory.recall(
        "U1", "我的工单编号是什么"
    ) == {"工单编号": "T1008"}

    assert memory.recall(
        "U2", "我的工单编号是什么"
    ) == {}

    model = RecordingLLM()
    store = SessionStore()

    context = ContextManager(
        memory=memory,
        use_summary=False,
    )

    agent = Agent(model, store, context)

    async def scenario():
        # 两个不同会话，属于同一用户
        await agent.run(
            "A", "我的工单编号是什么？", user_id="U1"
        )
        await agent.run(
            "B", "我的工单编号是什么？", user_id="U1"
        )

        # 第三个会话属于另一用户
        await agent.run(
            "C", "我的工单编号是什么？", user_id="U2"
        )

    asyncio.run(scenario())

    assert "T1008" in str(model.calls[0])
    assert "T1008" in str(model.calls[1])
    assert "T1008" not in str(model.calls[2])


# 测试 5：当前问题超预算时明确报错
def test_oversized_input_does_not_commit():
    model = RecordingLLM()
    store = SessionStore()

    context = ContextManager(
        recent_turns=1,
        max_input_tokens=10,
        use_summary=False,
    )

    agent = Agent(model, store, context)

    async def scenario():
        with pytest.raises(ContextBudgetExceeded):
            await agent.run(
                "A",
                "这是一个非常长的用户问题" * 20
            )

    asyncio.run(scenario())

    # 未调用模型，也没有提交用户消息
    assert model.calls == []
    assert len(store.get("A").messages) == 0
