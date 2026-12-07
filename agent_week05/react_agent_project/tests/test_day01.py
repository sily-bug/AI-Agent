
import asyncio

import pytest

from agent.loop import Agent
from agent.session import SessionStore
from llm.client import MockLLM


# ============================================================
# 测试 1：同一会话可以记住历史
# ============================================================

def test_same_session_memory():

    store = SessionStore()
    agent = Agent(MockLLM(), store)

    async def scenario():
        await agent.run("A", "查询工单 T1008")

        result = await agent.run(
            "A",
            "我上一轮查询的工单是什么？"
        )

        return result

    result = asyncio.run(scenario())

    assert "T1008" in result
    assert len(store.get("A").messages) == 4


# ============================================================
# 测试 2：不同会话之间的历史隔离
# ============================================================

def test_session_isolation():

    store = SessionStore()
    agent = Agent(MockLLM(), store)

    async def scenario():

        await agent.run("A", "查询工单 T1008")
        await agent.run("B", "查询工单 T2005")

        result_a = await agent.run(
            "A",
            "我上一轮查询的工单是什么？"
        )

        result_b = await agent.run(
            "B",
            "我上一轮查询的工单是什么？"
        )

        return result_a, result_b

    result_a, result_b = asyncio.run(scenario())

    assert "T1008" in result_a
    assert "T2005" not in result_a

    assert "T2005" in result_b
    assert "T1008" not in result_b

    assert len(store.get("A").messages) == 4
    assert len(store.get("B").messages) == 4


# ============================================================
# 测试 3：模型异常时，不修改原有历史
# ============================================================

def test_model_failure_preserves_history():

    class FailingLLM:
        async def generate(self, messages):
            raise TimeoutError("模拟模型请求超时")

    store = SessionStore()

    success_agent = Agent(MockLLM(), store)
    failing_agent = Agent(FailingLLM(), store)

    async def scenario():

        await success_agent.run("A", "查询工单 T1008")

        with pytest.raises(TimeoutError):
            await failing_agent.run(
                "A",
                "继续查询工单"
            )

    asyncio.run(scenario())

    state = store.get("A")

    # 第一轮成功产生两条消息
    # 第二轮失败不应增加消息
    assert len(state.messages) == 2

    assert state.messages[0]["role"] == "user"
    assert state.messages[1]["role"] == "assistant"


# ============================================================
# 测试 4：同一个会话的并发请求必须顺序处理
# ============================================================

def test_same_session_concurrent_requests():

    class BlockingLLM:
        def __init__(self):
            self.calls = []
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def generate(self, messages):

            self.calls.append([
                message.copy() for message in messages
            ])

            # 第一次模型调用被人为阻塞
            if len(self.calls) == 1:
                self.started.set()
                await self.release.wait()

            return "模型执行成功"

    async def scenario():

        model = BlockingLLM()
        store = SessionStore()
        agent = Agent(model, store)

        # 同一会话的第一个请求
        task1 = asyncio.create_task(
            agent.run("A", "第一个请求")
        )

        # 等待第一个请求进入模型
        await model.started.wait()

        # 同一会话的第二个请求
        task2 = asyncio.create_task(
            agent.run("A", "第二个请求")
        )

        await asyncio.sleep(0)

        # 第一个请求未结束，
        # 第二个请求不能进入模型
        assert len(model.calls) == 1

        # 允许第一个请求完成
        model.release.set()

        await asyncio.gather(task1, task2)

        # 两次模型调用都已完成
        assert len(model.calls) == 2

        # 第二次调用必须看到第一轮的两条历史
        # 再加上第二轮当前用户消息，共 3 条
        assert len(model.calls[1]) == 3

        assert len(store.get("A").messages) == 4

    asyncio.run(scenario())


# ============================================================
# 测试 5：不同会话的请求可以并发执行
# ============================================================

def test_different_sessions_can_run_concurrently():

    class BlockingLLM:
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def generate(self, messages):

            current = messages[-1]["content"]

            if current == "A慢请求":
                self.started.set()
                await self.release.wait()

            return f"回复：{current}"

    async def scenario():

        model = BlockingLLM()
        store = SessionStore()
        agent = Agent(model, store)

        # 会话 A 的模型调用被阻塞
        task_a = asyncio.create_task(
            agent.run("A", "A慢请求")
        )

        await model.started.wait()

        # B 应该不受 A 的会话锁影响
        result_b = await asyncio.wait_for(
            agent.run("B", "B正常请求"),
            timeout=2
        )

        assert result_b == "回复：B正常请求"

        # B 已完成，A 尚未完成
        assert len(store.get("B").messages) == 2
        assert len(store.get("A").messages) == 0

        model.release.set()
        await task_a

        assert len(store.get("A").messages) == 2

    asyncio.run(scenario())


# ============================================================
# 测试 6：非法输入被正确拒绝
# ============================================================

def test_invalid_input():

    store = SessionStore()
    agent = Agent(MockLLM(), store)

    async def scenario():

        with pytest.raises(ValueError):
            await agent.run("", "你好")

        with pytest.raises(ValueError):
            await agent.run("A", "")

        with pytest.raises(ValueError):
            await agent.run("A", "   ")

    asyncio.run(scenario())

    # 非法输入不应创建新会话
    assert len(store.sessions) == 0
