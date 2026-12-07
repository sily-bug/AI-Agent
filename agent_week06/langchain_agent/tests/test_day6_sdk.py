
import asyncio

import pytest

from agents import MaxTurnsExceeded
from agents.testing import (
    ScriptedModel,
    assistant_message,
    function_call,
)

from langchain_agent.sdk_day6 import (
    IssueCatalog,
    build_sdk_agent,
    create_context,
    execute_sdk_agent,
    query_issue,
)


def make_model(*steps):
    return ScriptedModel(list(steps))


def run_test(model, question, context=None, max_turns=5):
    if context is None:
        context = create_context()

    agent = build_sdk_agent(model)

    return asyncio.run(
        execute_sdk_agent(
            agent,
            question,
            context,
            max_turns=max_turns,
        )
    )


def test_registered_tools():
    model = make_model([
        assistant_message("你好")
    ])

    agent = build_sdk_agent(model)

    names = {tool.name for tool in agent.tools}

    assert names == {
        "query_issue",
        "query_release",
    }


def test_context_not_exposed_in_tool_schema():
    schema = query_issue.params_json_schema

    properties = schema["properties"]

    assert "issue_id" in properties
    assert "user_id" not in properties
    assert "ctx" not in properties


def test_two_sequential_tool_calls():
    model = make_model(
        [
            function_call(
                "query_issue",
                {"issue_id": "BUG-102"},
                call_id="call_001",
            ),
        ],
        [
            function_call(
                "query_release",
                {"version": "v2.3.1"},
                call_id="call_002",
            ),
        ],
        [
            assistant_message(
                "BUG-102 已修复，v2.3.1 已发布。"
            ),
        ],
    )

    result, report = run_test(
        model,
        "查询 BUG-102 的修复和发布情况",
    )

    assert result.final_output is not None
    assert len(model.calls) == 3

    assert len(report["tool_calls"]) == 2
    assert len(report["tool_outputs"]) == 2

    assert report["tool_status"] == "all_tools_ok"
    assert report["task_status"] == "unverified"

    assert all(
        item["data"]["ok"]
        for item in report["tool_outputs"]
    )

    model.assert_complete()


def test_tool_results_reach_next_model_call():
    model = make_model(
        [
            function_call(
                "query_issue",
                {"issue_id": "BUG-102"},
                call_id="call_001",
            ),
        ],
        [
            assistant_message("查询完成"),
        ],
    )

    run_test(model, "查询 BUG-102")

    next_input = model.last_call.input

    assert any(
        item.get("type") == "function_call_output"
        for item in next_input
    )

    model.assert_complete()


def test_direct_answer_without_tool():
    model = make_model([
        assistant_message("你好，我是研发助手。")
    ])

    _, report = run_test(model, "你好")

    assert report["runner_finished"] is True
    assert report["tool_status"] == "no_tool_result"
    assert report["task_status"] == "unverified"

    model.assert_complete()


def test_unknown_issue_business_failure():
    model = make_model(
        [
            function_call(
                "query_issue",
                {"issue_id": "BUG-999"},
                call_id="call_001",
            ),
        ],
        [
            assistant_message("未找到可访问的工单。"),
        ],
    )

    _, report = run_test(
        model,
        "查询 BUG-999",
    )

    assert report["runner_finished"] is True
    assert report["tool_status"] == "business_error"

    data = report["tool_outputs"][0]["data"]

    assert data["ok"] is False
    assert data["code"] == "NOT_ACCESSIBLE"

    model.assert_complete()


def test_user_cannot_read_other_users_issue():
    model = make_model(
        [
            function_call(
                "query_issue",
                {"issue_id": "BUG-102"},
                call_id="call_001",
            ),
        ],
        [
            assistant_message("未找到可访问的工单。"),
        ],
    )

    # BUG-102 属于 dev-01。
    context = create_context(user_id="dev-02")

    _, report = run_test(
        model,
        "查询 BUG-102",
        context=context,
    )

    data = report["tool_outputs"][0]["data"]

    assert data["ok"] is False
    assert data["code"] == "NOT_ACCESSIBLE"
    assert "fixed" not in str(data)

    model.assert_complete()


def test_wrong_final_answer_not_marked_verified():
    model = make_model(
        [
            function_call(
                "query_issue",
                {"issue_id": "BUG-102"},
                call_id="call_001",
            ),
        ],
        [
            assistant_message(
                "BUG-102 尚未修复。"
            ),
        ],
    )

    _, report = run_test(
        model,
        "BUG-102 是否已经修复？",
    )

    # 工具成功，但模型回答与真实工单状态矛盾。
    assert report["tool_status"] == "all_tools_ok"

    # 尚未建立独立的答案校验器，
    # 所以不能自动标记任务已成功。
    assert report["task_status"] == "unverified"

    model.assert_complete()


def test_unexpected_service_error_propagates():
    class BrokenCatalog(IssueCatalog):
        def query_issue(self, principal, issue_id):
            raise RuntimeError(
                "模拟内部业务服务故障"
            )

    model = make_model([
        function_call(
            "query_issue",
            {"issue_id": "BUG-102"},
            call_id="call_001",
        ),
    ])

    context = create_context()
    context.catalog = BrokenCatalog()

    # failure_error_function=None：
    # 未处理的工具异常不能被伪装成成功的业务结果。
    with pytest.raises(Exception):
        run_test(
            model,
            "查询 BUG-102",
            context=context,
        )


def test_invalid_question_rejected():
    model = make_model([
        assistant_message("不会执行")
    ])

    with pytest.raises(ValueError):
        run_test(
            model,
            "   ",
        )
