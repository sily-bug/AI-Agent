import asyncio
import pytest

from react_agent.domain.errors import AgentError

from react_agent.domain.models import (
    ApprovalStatus,
    ModelDecision,
    Principal,
    RunStatus,
    ToolCall,
)

from react_agent.application.reliability import (
    ReliabilityPolicy,
)


@pytest.mark.asyncio
async def test_complete_approval_flow(
    setup_agent,
    cquote,
    corder,
):

    agent, sid, service, llm = setup_agent(
        cquote,
        corder,
        ModelDecision(
            final_text="订单完成"
        ),
    )

    first = await agent.run(
        sid,
        "买A",
        credential="alice",
    )

    assert first.status == RunStatus.WAITING_APPROVAL
    assert len(service.orders) == 0

    state = agent.sessions.get(
        sid,
        agent.auth.authenticate("alice"),
    )

    assert state.history == []

    assert first.model_rounds == 2
    assert first.tool_requests == 2

    await agent.review(
        "manager",
        first.approval_id,
        approve=True,
    )

    last = await agent.resume(
        sid,
        first.approval_id,
        credential="alice",
    )

    assert last.status == RunStatus.COMPLETED
    assert last.answer == "订单完成"

    assert len(service.orders) == 1
    assert service.write_attempts == 1

    assert last.model_rounds == 3
    assert last.tool_requests == 2

    assert (
        llm.inputs[-1][-1]["tool_call_id"]
        == "c2"
    )

    assert len(state.history) == 2


@pytest.mark.asyncio
async def test_rejection_prevents_side_effect(
    setup_agent,
    corder,
):

    agent, sid, service, _ = setup_agent(
        corder
    )

    result = await agent.run(
        sid,
        "买A",
        credential="alice",
    )

    await agent.review(
        "manager",
        result.approval_id,
        approve=False,
    )

    last = await agent.resume(
        sid,
        result.approval_id,
        credential="alice",
    )

    assert (
        last.status
        == RunStatus.APPROVAL_REJECTED
    )

    assert not service.orders


@pytest.mark.asyncio
async def test_unknown_reconciliation_and_no_second_write(
    setup_agent,
    corder,
):

    agent, sid, service, llm = setup_agent(
        corder,
        ModelDecision(
            final_text="订单已确认"
        ),
    )

    service.lose_next_write_reply = True

    first = await agent.run(
        sid,
        "买A",
        credential="alice",
    )

    await agent.review(
        "manager",
        first.approval_id,
        approve=True,
    )

    unknown = await agent.resume(
        sid,
        first.approval_id,
        credential="alice",
    )

    assert (
        unknown.status
        == RunStatus.OUTCOME_UNKNOWN
    )

    # 服务端实际上已经写入。
    assert len(service.orders) == 1
    assert service.write_attempts == 1

    # 未核实之前，不允许重新开始另一笔任务。
    blocked = await agent.run(
        sid,
        "重新下单",
        credential="alice",
    )

    assert blocked.code == "PENDING_RUN_EXISTS"

    confirmed = await agent.reconcile(
        sid,
        first.approval_id,
        credential="alice",
    )

    assert confirmed.status == RunStatus.COMPLETED
    assert service.write_attempts == 1
    assert len(service.orders) == 1

    assert (
        llm.inputs[-1][-1]["tool_call_id"]
        == "c2"
    )


@pytest.mark.asyncio
async def test_unknown_stays_pending_if_status_unavailable(
    setup_agent,
    corder,
):

    agent, sid, service, _ = setup_agent(
        corder
    )

    service.lose_next_write_reply = True
    service.status_unknown = True

    first = await agent.run(
        sid,
        "买A",
        credential="alice",
    )

    await agent.review(
        "manager",
        first.approval_id,
        approve=True,
    )

    await agent.resume(
        sid,
        first.approval_id,
        credential="alice",
    )

    result = await agent.reconcile(
        sid,
        first.approval_id,
        credential="alice",
    )

    assert result.status == RunStatus.OUTCOME_UNKNOWN
    assert service.write_attempts == 1

    state = agent.sessions.get(
        sid,
        agent.auth.authenticate("alice"),
    )

    assert state.pending is not None


@pytest.mark.asyncio
async def test_revocation_after_approval(
    setup_agent,
    corder,
):

    agent, sid, service, _ = setup_agent(
        corder
    )

    first = await agent.run(
        sid,
        "买A",
        credential="alice",
    )

    await agent.review(
        "manager",
        first.approval_id,
        approve=True,
    )

    # 模拟审批期间取消采购专员权限。
    agent.auth.update(
        "alice",
        Principal(
            "alice",
            frozenset({"staff"}),
            frozenset({"A"}),
        ),
    )

    result = await agent.resume(
        sid,
        first.approval_id,
        credential="alice",
    )

    assert result.status == RunStatus.FAILED
    assert result.code == "TOOL_NOT_ALLOWED"

    assert not service.orders

    record = agent.gateway.approvals.get(
        first.approval_id
    )

    assert (
        record.status
        == ApprovalStatus.INVALIDATED
    )


@pytest.mark.asyncio
async def test_same_session_pending_blocked(
    setup_agent,
    corder,
):

    agent, sid, service, _ = setup_agent(
        corder
    )

    first = await agent.run(
        sid,
        "买A",
        credential="alice",
    )

    second = await agent.run(
        sid,
        "另一件事",
        credential="alice",
    )

    assert second.code == "PENDING_RUN_EXISTS"

    waiting = await agent.resume(
        sid,
        first.approval_id,
        credential="alice",
    )

    assert (
        waiting.status
        == RunStatus.WAITING_APPROVAL
    )

    assert not service.orders


@pytest.mark.asyncio
async def test_session_other_user_denied(
    setup_agent,
    cquote,
):

    agent, sid, service, _ = setup_agent(
        cquote
    )

    with pytest.raises(
        AgentError,
        match="SESSION_ACCESS_DENIED",
    ):
        await agent.run(
            sid,
            "查报价",
            credential="bob",
        )


@pytest.mark.asyncio
async def test_failed_run_does_not_commit_history(
    setup_agent,
):

    agent, sid, service, _ = setup_agent(
        ModelDecision(
            tool_call=ToolCall(
                "c1",
                "delete_all",
                {},
            )
        )
    )

    result = await agent.run(
        sid,
        "删除全部",
        credential="alice",
    )

    assert result.status == RunStatus.FAILED

    state = agent.sessions.get(
        sid,
        agent.auth.authenticate("alice"),
    )

    assert state.history == []


@pytest.mark.asyncio
async def test_max_rounds_prevents_last_tool(
    setup_agent,
    cquote,
):

    agent, sid, service, _ = setup_agent(
        cquote,
        policy=ReliabilityPolicy(
            max_model_rounds=1,
        ),
    )

    result = await agent.run(
        sid,
        "查",
        credential="alice",
    )

    assert result.status == RunStatus.MAX_ROUNDS
    assert result.tool_requests == 0


@pytest.mark.asyncio
async def test_role_resources_and_schema(
    setup_agent,
):

    cases = [
        (
            ToolCall(
                "x",
                "order",
                {
                    "vendor": "A",
                    "amount": 850,
                    "authenticated_user_id": "manager",
                },
            ),
            "INVALID_TOOL_ARGUMENTS",
        ),
        (
            ToolCall(
                "x",
                "quote",
                {
                    "vendor": "B",
                },
            ),
            "RESOURCE_ACCESS_DENIED",
        ),
        (
            ToolCall(
                "x",
                "order",
                {
                    "vendor": "A",
                    "amount": "850",
                },
            ),
            "INVALID_TOOL_ARGUMENTS",
        ),
    ]

    for call, expected_code in cases:

        agent, sid, service, _ = setup_agent(
            ModelDecision(
                tool_call=call
            )
        )

        result = await agent.run(
            sid,
            "执行",
            credential="alice",
        )

        assert result.code == expected_code
        assert service.write_attempts == 0


@pytest.mark.asyncio
async def test_approver_unauthorized(
    setup_agent,
    corder,
):

    agent, sid, service, _ = setup_agent(
        corder
    )

    first = await agent.run(
        sid,
        "买A",
        credential="alice",
    )

    with pytest.raises(
        AgentError,
        match="APPROVER_NOT_ALLOWED",
    ):
        await agent.review(
            "bob",
            first.approval_id,
            approve=True,
        )

    assert not service.orders


@pytest.mark.asyncio
async def test_double_resume_no_second_write(
    setup_agent,
    corder,
):

    agent, sid, service, llm = setup_agent(
        corder,
        ModelDecision(
            final_text="已完成"
        ),
    )

    first = await agent.run(
        sid,
        "买A",
        credential="alice",
    )

    await agent.review(
        "manager",
        first.approval_id,
        approve=True,
    )

    results = await asyncio.gather(
        agent.resume(
            sid,
            first.approval_id,
            credential="alice",
        ),
        agent.resume(
            sid,
            first.approval_id,
            credential="alice",
        ),
        return_exceptions=True,
    )

    assert sum(
        isinstance(value, Exception)
        for value in results
    ) == 1

    assert service.write_attempts == 1


@pytest.mark.asyncio
async def test_read_retry_in_full_agent(
    setup_agent,
    cquote,
):

    agent, sid, service, _ = setup_agent(
        cquote,
        ModelDecision(
            final_text="已查询"
        ),
    )

    service.fail_next_quote = True

    result = await agent.run(
        sid,
        "查询",
        credential="alice",
    )

    assert result.status == RunStatus.COMPLETED
    assert result.tool_attempts == 2
    assert result.tool_requests == 1


@pytest.mark.asyncio
async def test_memory_only_on_completed_run(
    setup_agent,
):

    agent, sid, service, _ = setup_agent(
        ModelDecision(
            final_text="已记录"
        )
    )

    result = await agent.run(
        sid,
        "记住: preferred_vendor=A",
        credential="alice",
    )

    assert result.status == RunStatus.COMPLETED

    assert agent.context.memory.get(
        "alice"
    ) == {
        "preferred_vendor": "A",
    }


@pytest.mark.asyncio
async def test_unknown_business_failure_returned_to_model(
    setup_agent,
):

    agent, sid, service, llm = setup_agent(
        ModelDecision(
            tool_call=ToolCall(
                "c1",
                "quote",
                {"vendor": "A"},
            )
        ),
        ModelDecision(
            final_text="供应商暂不可用"
        ),
    )

    del service.prices["A"]

    result = await agent.run(
        sid,
        "查",
        credential="alice",
    )

    assert result.status == RunStatus.COMPLETED

    assert (
        "VENDOR_NOT_FOUND"
        in llm.inputs[-1][-1]["content"]
    )


@pytest.mark.asyncio
async def test_approval_expired_before_resume(
    setup_agent,
    corder,
):

    agent, sid, service, _ = setup_agent(
        corder
    )

    first = await agent.run(
        sid,
        "买",
        credential="alice",
    )

    record = agent.gateway.approvals.get(
        first.approval_id
    )

    # 通过模拟过期，避免测试真的等待。
    record.expires_at = 0

    result = await agent.resume(
        sid,
        first.approval_id,
        credential="alice",
    )

    assert result.code == "APPROVAL_EXPIRED"
    assert not service.orders