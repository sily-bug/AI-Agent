import asyncio

import pytest

from react_agent.domain.models import (
    ModelDecision,
    RunStatus,
)

from react_agent.application.reliability import (
    ReliabilityPolicy,
)


class SlowLLM:
    """
    模拟响应非常慢的模型。

    不调用真实模型 API，
    也不会消耗实际 API 额度。
    """

    def __init__(self):
        self.calls = 0

    async def generate(self, messages):

        self.calls += 1

        # 模拟模型长时间没有返回
        await asyncio.sleep(0.25)

        return ModelDecision(
            final_text="模型调用成功"
        )


@pytest.mark.asyncio
async def test_model_timeout_terminates_without_committing_history(
    setup_agent,
):

    # ---------------------------------
    # 1. 设置可靠性策略
    # ---------------------------------

    policy = ReliabilityPolicy(
        model_timeout_s=0.02,
        active_budget_s=2.0,
        model_max_attempts=1,
        max_model_rounds=4,
        base_delay_s=0,
        jitter_ratio=0,
    )

    # ---------------------------------
    # 2. 创建完整 Agent
    # ---------------------------------

    agent, sid, service, _ = setup_agent(
        policy=policy
    )

    # 替换测试中的模拟模型
    slow_llm = SlowLLM()

    agent.llm = slow_llm

    # ---------------------------------
    # 3. 发起用户请求
    # ---------------------------------

    result = await agent.run(
        sid,
        "请检查服务状态",
        credential="alice",
    )

    # ---------------------------------
    # 4. 验证最终执行状态
    # ---------------------------------

    assert result.status == RunStatus.TIMEOUT

    # 只执行了一轮模型决策
    assert result.model_rounds == 1

    # 模型最多尝试一次
    assert result.model_attempts == 1

    assert slow_llm.calls == 1

    # 模型未返回有效 ToolCall
    # 因此不会执行任何工具
    assert result.tool_requests == 0
    assert result.tool_attempts == 0

    # ---------------------------------
    # 5. 验证会话状态
    # ---------------------------------

    principal = agent.auth.authenticate(
        "alice"
    )

    state = agent.sessions.get(
        sid,
        principal,
    )

    # 超时任务不应被视为成功对话
    assert state.history == []

    # 没有进入等待审批状态
    assert state.pending is None

    # 没有产生任何采购订单
    assert service.orders == {}