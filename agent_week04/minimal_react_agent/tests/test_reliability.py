
import asyncio
import json
import logging

import pytest

from agent.runtime import run_agent_safely
from tools.registry import build_registry


# =====================================================
# 1. 模拟 LLM
# =====================================================

class ScriptedLLM:

    def __init__(self, responses):
        self.responses = list(responses)
        self.received = []

    async def acomplete(self, *, messages, tools):

        self.received.append(messages)

        response = self.responses.pop(0)

        if isinstance(response, BaseException):
            raise response

        return response


def call(call_id, arguments):

    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "calculator",
            "arguments": json.dumps(arguments),
        },
    }


def tool_response(*calls):

    return {
        "role": "assistant",
        "content": None,
        "tool_calls": list(calls),
    }


def run(llm, *, registry=None, **kwargs):

    return asyncio.run(
        run_agent_safely(
            llm=llm,
            registry=(
                registry
                if registry is not None
                else build_registry()
            ),
            messages=[
                {
                    "role": "system",
                    "content": "测试助手",
                },
                {
                    "role": "user",
                    "content": "测试请求",
                },
            ],
            allowed_tools={
                "calculator",
                "search_mock",
            },
            **kwargs,
        )
    )


# =====================================================
# 2. 正常执行结果
# =====================================================

def test_completed_outcome_has_result():

    llm = ScriptedLLM([
        tool_response(
            call(
                "c1",
                {
                    "a": 1,
                    "b": 2,
                    "operation": "add",
                },
            )
        ),
        {
            "role": "assistant",
            "content": "计算完成",
        },
    ])

    outcome = run(llm)

    assert outcome.status == "completed"
    assert outcome.error_type is None
    assert outcome.result.model_calls == 2
    assert outcome.result.tool_requests == 1
    assert outcome.duration_ms >= 0


# =====================================================
# 3. LLM 请求异常
# =====================================================

def test_llm_error_is_classified_without_leaking_details():

    llm = ScriptedLLM([
        TimeoutError("API_KEY_SECRET")
    ])

    outcome = run(llm)

    assert outcome.status == "failed"

    assert outcome.error_type == "LLMCallFailed"

    assert "API_KEY_SECRET" not in outcome.message

    assert outcome.result is None


# =====================================================
# 4. 模型返回非法响应
# =====================================================

def test_invalid_model_response_returns_failed_outcome():

    llm = ScriptedLLM([
        {
            "role": "assistant",
            "content": "",
        }
    ])

    outcome = run(llm)

    assert outcome.status == "failed"

    assert outcome.error_type == "InvalidModelResponse"


# =====================================================
# 5. 重复调用：不同字段顺序应被识别为同一操作
# =====================================================

def test_duplicate_signature_normalizes_json_and_blocks_third(
    monkeypatch,
):

    registry = build_registry()

    original_execute = registry.execute
    executed = []

    async def record_execute(
        *,
        name,
        arguments_json,
        allowed_tools,
    ):

        executed.append(
            (name, arguments_json)
        )

        return await original_execute(
            name=name,
            arguments_json=arguments_json,
            allowed_tools=allowed_tools,
        )

    monkeypatch.setattr(
        registry,
        "execute",
        record_execute,
    )

    one = {
        "a": 1,
        "b": 2,
        "operation": "add",
    }

    reordered = {
        "operation": "add",
        "b": 2,
        "a": 1,
    }

    llm = ScriptedLLM([
        tool_response(call("c1", one)),
        tool_response(call("c2", reordered)),
        tool_response(call("c3", one)),
    ])

    outcome = run(
        llm,
        registry=registry,
        max_rounds=5,
    )

    assert outcome.error_type == "RepeatedToolCall"

    # 前两次允许执行，第三次必须被拦截
    assert len(executed) == 2

    assert len(llm.received) == 3


# =====================================================
# 6. 相同工具但参数不同，不应误判
# =====================================================

def test_different_arguments_are_not_repetitions():

    llm = ScriptedLLM([
        tool_response(
            call(
                "c1",
                {
                    "a": 1,
                    "b": 2,
                    "operation": "add",
                },
            )
        ),
        tool_response(
            call(
                "c2",
                {
                    "a": 1,
                    "b": 3,
                    "operation": "add",
                },
            )
        ),
        {
            "role": "assistant",
            "content": "完成",
        },
    ])

    outcome = run(llm)

    assert outcome.status == "completed"

    assert outcome.result.tool_requests == 2


# =====================================================
# 7. 最后一轮不能执行新工具
# =====================================================

def test_last_round_does_not_execute_tool(
    monkeypatch,
):

    registry = build_registry()

    async def forbidden_execute(
        *,
        name,
        arguments_json,
        allowed_tools,
    ):
        raise AssertionError(
            "最后一轮不应该执行工具"
        )

    monkeypatch.setattr(
        registry,
        "execute",
        forbidden_execute,
    )

    llm = ScriptedLLM([
        tool_response(
            call(
                "c1",
                {
                    "a": 1,
                    "b": 2,
                    "operation": "add",
                },
            )
        )
    ])

    outcome = run(
        llm,
        registry=registry,
        max_rounds=1,
    )

    assert outcome.error_type == "MaxRoundsExceeded"


# =====================================================
# 8. 工具业务异常不应使整个 Agent 崩溃
# =====================================================

def test_tool_business_error_is_observation_not_agent_crash():

    llm = ScriptedLLM([
        tool_response(
            call(
                "c1",
                {
                    "a": 10,
                    "b": 0,
                    "operation": "divide",
                },
            )
        ),
        {
            "role": "assistant",
            "content": "除数不能为零",
        },
    ])

    outcome = run(llm)

    assert outcome.status == "completed"

    tool_result = json.loads(
        outcome.result.messages[3]["content"]
    )

    assert tool_result["ok"] is False


# =====================================================
# 9. 业务数据不存在不等于执行错误
# =====================================================

def test_search_not_found_is_not_execution_error():

    search_call = {
        "id": "c1",
        "type": "function",
        "function": {
            "name": "search_mock",
            "arguments": json.dumps({
                "query": "不存在商品"
            }),
        },
    }

    llm = ScriptedLLM([
        tool_response(search_call),
        {
            "role": "assistant",
            "content": "没有匹配记录",
        },
    ])

    outcome = run(llm)

    assert outcome.status == "completed"

    tool_result = json.loads(
        outcome.result.messages[3]["content"]
    )

    assert tool_result["ok"] is True


# =====================================================
# 10. 日志不应直接记录异常中的敏感内容
# =====================================================

def test_logs_do_not_contain_error_secret(caplog):

    caplog.set_level(logging.INFO)

    llm = ScriptedLLM([
        TimeoutError("TOKEN_NOT_FOR_LOG")
    ])

    outcome = run(llm)

    assert outcome.status == "failed"

    assert "TOKEN_NOT_FOR_LOG" not in caplog.text


# =====================================================
# 11. 取消任务不能被当作普通失败吞掉
# =====================================================

def test_cancellation_is_propagated():

    llm = ScriptedLLM([
        asyncio.CancelledError()
    ])

    with pytest.raises(asyncio.CancelledError):
        run(llm)
