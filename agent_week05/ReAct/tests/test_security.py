import pytest

from react_agent.domain.errors import AgentError

from react_agent.domain.models import (
    ModelDecision,
    Principal,
    ToolCall,
)

from react_agent.application.tools import ToolSpec


def test_unsafe_write_registration_rejected():

    with pytest.raises(ValueError):
        ToolSpec(
            "danger",
            "x",
            {},
            frozenset(),
            frozenset({"buyer"}),
            False,
            False,
        )


@pytest.mark.asyncio
async def test_two_distinct_ids_approval_operation(
    setup_agent,
):

    agent, sid, service, _ = setup_agent(
        ModelDecision(
            tool_call=ToolCall(
                "c1",
                "order",
                {
                    "vendor": "A",
                    "amount": 850,
                },
            )
        )
    )

    result = await agent.run(
        sid,
        "买",
        credential="alice",
    )

    record = agent.gateway.approvals.get(
        result.approval_id
    )

    assert (
        record.approval_id
        != record.operation_id
    )

    assert (
        result.operation_id
        == record.operation_id
    )


@pytest.mark.asyncio
async def test_wrong_session_cannot_resume_approval(
    setup_agent,
):

    agent, sid, service, _ = setup_agent(
        ModelDecision(
            tool_call=ToolCall(
                "c1",
                "order",
                {
                    "vendor": "A",
                    "amount": 850,
                },
            )
        )
    )

    result = await agent.run(
        sid,
        "买",
        credential="alice",
    )

    second = agent.create_session(
        "alice"
    )

    with pytest.raises(
        AgentError,
        match="PENDING_RUN_NOT_FOUND",
    ):
        await agent.resume(
            second,
            result.approval_id,
            credential="alice",
        )

    assert not service.orders


@pytest.mark.asyncio
async def test_same_user_cannot_self_approve(
    setup_agent,
):

    agent, sid, service, _ = setup_agent(
        ModelDecision(
            tool_call=ToolCall(
                "c1",
                "order",
                {
                    "vendor": "A",
                    "amount": 850,
                },
            )
        )
    )

    result = await agent.run(
        sid,
        "买",
        credential="alice",
    )

    agent.auth.update(
        "alice",
        Principal(
            "alice",
            frozenset({
                "buyer",
                "manager",
            }),
            frozenset({"A"}),
        ),
    )

    with pytest.raises(
        AgentError,
        match="APPROVER_NOT_ALLOWED",
    ):
        await agent.review(
            "alice",
            result.approval_id,
            approve=True,
        )