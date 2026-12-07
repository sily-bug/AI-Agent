
import asyncio
import json

import pytest

from agent.lifecycle import (
    LifecycleAgent,
    ModelDecision,
    RunStatus,
    ToolCall,
)
from agent.reliability import (
    BusinessToolError,
    ReliabilityPolicy,
    RetryableError,
)
from agent.session import SessionStore


class ScriptedLLM:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = 0
        self.messages = []

    async def generate(self, messages):
        self.calls += 1
        self.messages.append(list(messages))

        value = self.answers.pop(0)

        if isinstance(value, Exception):
            raise value

        return value


def tool_decision(
    name="search_quote",
    args=None,
    call_id="call-1",
):
    return ModelDecision(
        tool_call=ToolCall(
            call_id,
            name,
            args or {"vendor": "A"},
        )
    )


def make_agent(llm, tool, **overrides):
    settings = dict(
        model_max_attempts=2,
        read_tool_max_attempts=2,
        base_delay_s=0,
        jitter_ratio=0,
        read_only_tools=frozenset({
            "search_quote",
            "compare_quote",
        }),
    )

    settings.update(
        overrides.pop("policy", {})
    )

    return LifecycleAgent(
        llm=llm,
        store=overrides.pop(
            "store", SessionStore()
        ),
        tool_executor=tool,
        max_model_calls=overrides.pop(
            "max_model_calls", 5
        ),
        reliability_policy=ReliabilityPolicy(
            **settings
        ),
        **overrides,
    )


async def ok_tool(call):
    return "报价100"


@pytest.mark.asyncio
async def test_model_transient_retry_with_separate_counters():
    llm = ScriptedLLM(
        RetryableError("429"),
        "最终报价建议",
    )

    agent = make_agent(llm, ok_tool)
    result = await agent.run("s", "查询")

    assert result.status == RunStatus.COMPLETED
    assert (
        result.model_calls,
        result.model_api_attempts,
    ) == (1, 2)
    assert llm.calls == 2


@pytest.mark.asyncio
async def test_model_non_retryable_exception():
    llm = ScriptedLLM(
        ValueError("bad key")
    )

    result = await make_agent(
        llm, ok_tool
    ).run("s", "查询")

    assert result.status == RunStatus.FAILED
    assert llm.calls == 1
    assert result.error_type == "ValueError"


@pytest.mark.asyncio
async def test_read_tool_temporary_error_is_retried():
    llm = ScriptedLLM(
        tool_decision(),
        "比较完成",
    )

    count = 0

    async def flaky_tool(call):
        nonlocal count
        count += 1

        if count == 1:
            raise RetryableError("network")

        return "报价100"

    result = await make_agent(
        llm, flaky_tool
    ).run("s", "查报价")

    assert result.status == RunStatus.COMPLETED
    assert (
        result.tool_calls,
        result.tool_attempts,
    ) == (1, 2)
    assert count == 2


@pytest.mark.asyncio
async def test_business_error_goes_back_to_model():
    llm = ScriptedLLM(
        tool_decision(),
        "供应商不存在，请确认名称",
    )

    async def business_tool(call):
        raise BusinessToolError(
            "VENDOR_NOT_FOUND",
            "供应商不存在",
        )

    result = await make_agent(
        llm, business_tool
    ).run("s", "查询")

    assert result.status == RunStatus.COMPLETED

    tool_content = json.loads(
        llm.messages[1][-1]["content"]
    )

    assert (
        tool_content["code"]
        == "VENDOR_NOT_FOUND"
    )
    assert tool_content["ok"] is False

    assert (
        "tool_error_returned:search_quote"
        in result.trace
    )


@pytest.mark.asyncio
async def test_read_tool_retry_exhausted_returns_error_to_model():
    llm = ScriptedLLM(
        tool_decision(),
        "当前报价不可用",
    )

    count = 0

    async def down(call):
        nonlocal count
        count += 1
        raise RetryableError("down")

    result = await make_agent(
        llm, down
    ).run("s", "查报价")

    assert result.status == RunStatus.COMPLETED
    assert count == 2
    assert result.tool_attempts == 2

    content = json.loads(
        llm.messages[1][-1]["content"]
    )

    assert (
        content["code"]
        == "READ_TOOL_TEMPORARY_FAILURE"
    )


@pytest.mark.asyncio
async def test_read_tool_timeout_can_retry():
    llm = ScriptedLLM(
        tool_decision(),
        "请求完成",
    )

    count = 0

    async def slow_then_fast(call):
        nonlocal count
        count += 1

        if count == 1:
            await asyncio.sleep(0.04)

        return "100"

    agent = make_agent(
        llm,
        slow_then_fast,
        policy={"tool_timeout_s": 0.005},
    )

    result = await agent.run("s", "查询")

    assert result.status == RunStatus.COMPLETED
    assert count == 2


@pytest.mark.asyncio
async def test_write_timeout_unknown_outcome_never_auto_retried():
    llm = ScriptedLLM(
        tool_decision("submit_order")
    )

    writes = []

    async def write_tool(call):
        writes.append("order-created")
        await asyncio.sleep(0.05)
        return "ok"

    store = SessionStore()

    agent = make_agent(
        llm,
        write_tool,
        store=store,
        policy={"tool_timeout_s": 0.005},
    )

    result = await agent.run("s", "下单")

    assert result.status == RunStatus.FAILED
    assert (
        result.error_type
        == "WRITE_OUTCOME_UNCERTAIN"
    )
    assert result.tool_attempts == 1
    assert writes == ["order-created"]
    assert store.get("s").messages == []


@pytest.mark.asyncio
async def test_write_transient_error_is_not_automatically_retried():
    llm = ScriptedLLM(
        tool_decision("submit_order")
    )

    count = 0

    async def down(call):
        nonlocal count
        count += 1
        raise RetryableError("gateway error")

    result = await make_agent(
        llm, down
    ).run("s", "下单")

    assert result.status == RunStatus.FAILED
    assert (
        result.error_type
        == "WRITE_OUTCOME_UNCERTAIN"
    )
    assert count == 1


@pytest.mark.asyncio
async def test_duplicate_calls_blocked_before_third_execution():
    llm = ScriptedLLM(
        tool_decision(call_id="c1"),
        tool_decision(call_id="c2"),
        tool_decision(call_id="c3"),
    )

    count = 0

    async def tool(call):
        nonlocal count
        count += 1
        return "ok"

    result = await make_agent(
        llm, tool
    ).run("s", "查询")

    assert result.status == RunStatus.FAILED
    assert result.error_type == "DuplicateToolCall"
    assert result.tool_attempts == 2
    assert count == 2


@pytest.mark.asyncio
async def test_duplicate_canonical_arguments_ignore_key_order():
    llm = ScriptedLLM(
        tool_decision(
            args={"vendor": "A", "date": "now"},
            call_id="c1",
        ),
        tool_decision(
            args={"date": "now", "vendor": "A"},
            call_id="c2",
        ),
    )

    count = 0

    async def tool(call):
        nonlocal count
        count += 1
        return "ok"

    result = await make_agent(
        llm,
        tool,
        policy={"duplicate_limit": 1},
    ).run("s", "查询")

    assert result.error_type == "DuplicateToolCall"
    assert count == 1


@pytest.mark.asyncio
async def test_repeat_exemption_is_allowed():
    llm = ScriptedLLM(
        tool_decision(call_id="c1"),
        tool_decision(call_id="c2"),
        "完成",
    )

    result = await make_agent(
        llm,
        ok_tool,
        policy={
            "duplicate_limit": 1,
            "repeat_exempt_tools": frozenset({
                "search_quote"
            }),
        },
    ).run("s", "查询")

    assert result.status == RunStatus.COMPLETED
    assert result.tool_calls == 2


@pytest.mark.asyncio
async def test_tool_request_budget():
    llm = ScriptedLLM(
        tool_decision(call_id="c1"),
        tool_decision(
            name="compare_quote",
            call_id="c2",
        ),
    )

    count = 0

    async def tool(call):
        nonlocal count
        count += 1
        return "ok"

    result = await make_agent(
        llm,
        tool,
        policy={"max_tool_calls": 1},
    ).run("s", "查询")

    assert result.error_type == "ToolBudgetExceeded"
    assert count == 1


@pytest.mark.asyncio
async def test_total_deadline_prevents_further_retries():
    llm = ScriptedLLM(
        RetryableError(
            "429",
            retry_after_s=10,
        )
    )

    agent = make_agent(
        llm,
        ok_tool,
        policy={"total_timeout_s": 0.02},
    )

    result = await agent.run("s", "查询")

    assert result.status == RunStatus.TIMEOUT
    assert result.error_type == "TotalBudgetExceeded"
    assert llm.calls == 1


@pytest.mark.asyncio
async def test_model_timeout_exhaustion_is_timeout_status():
    class SlowLLM:
        async def generate(self, messages):
            await asyncio.sleep(0.03)
            return "done"

    agent = make_agent(
        SlowLLM(),
        ok_tool,
        policy={"model_timeout_s": 0.002},
    )

    result = await agent.run("s", "查询")

    assert result.status == RunStatus.TIMEOUT
    assert result.model_api_attempts == 2


@pytest.mark.asyncio
async def test_legacy_day03_without_policy_unchanged():
    store = SessionStore()

    llm = ScriptedLLM(
        tool_decision(),
        "完成",
    )

    agent = LifecycleAgent(
        llm=llm,
        store=store,
        tool_executor=ok_tool,
        max_model_calls=2,
    )

    result = await agent.run("s", "查询")

    assert result.status == RunStatus.COMPLETED

    assert (
        result.model_calls,
        result.tool_calls,
    ) == (2, 1)

    assert [
        m["role"]
        for m in store.get("s").messages
    ] == ["user", "assistant"]


@pytest.mark.asyncio
async def test_total_deadline_during_write_is_uncertain():
    llm = ScriptedLLM(
        tool_decision("submit_order")
    )

    state = []

    async def write_tool(call):
        state.append("written")
        await asyncio.sleep(0.05)
        return "ok"

    agent = make_agent(
        llm,
        write_tool,
        policy={
            "total_timeout_s": 0.005,
            "tool_timeout_s": 1,
        },
    )

    result = await agent.run("s", "submit")

    assert result.status == RunStatus.FAILED

    assert (
        result.error_type
        == "WRITE_OUTCOME_UNCERTAIN"
    )

    assert state == ["written"]
