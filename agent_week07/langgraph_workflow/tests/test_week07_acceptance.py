
import pytest

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from workflow_agent.graph_reliable import (
    create_reliable_graph,
    safe_invoke,
)
from workflow_agent.state_reliable import make_reliable_input
from workflow_agent.week07_acceptance import (
    EXPECTED,
    SCENARIOS,
    FaultModel,
    call,
    check_contract,
    run_scenario,
    snapshot,
)


# ============================================================
# 1~8. 八种综合场景的契约测试
# ============================================================

@pytest.mark.parametrize("scenario", SCENARIOS)
def test_acceptance_scenario(scenario):
    result, model = run_scenario(scenario)

    data = snapshot(
        scenario,
        result,
        model,
    )

    assert check_contract(scenario, data), (
        f"场景 {scenario} 不符合预期: "
        f"{data}"
    )

    assert data["status"] == EXPECTED[scenario]["status"]


# ============================================================
# 9. 图定义包含全部关键节点及失败出口
# ============================================================

def test_graph_structure_and_mermaid():
    graph = create_reliable_graph(
        FaultModel([
            AIMessage(content="测试"),
        ])
    )

    diagram = graph.get_graph().draw_mermaid()

    for node in (
        "validate_request",
        "call_model",
        "execute_tools",
        "finish_answer",
        "finish_invalid",
        "finish_tool_limit",
        "finish_tool_error",
    ):
        assert node in diagram


# ============================================================
# 10. 一个模型回复中的两个工具调用必须正确配对
# ============================================================

def test_tool_message_pairing():
    result, model = run_scenario("two_tools")

    tool_messages = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]

    by_id = {
        message.tool_call_id: message
        for message in tool_messages
    }

    assert set(by_id) == {"p002", "r002"}

    assert by_id["p002"].status == "success"
    assert by_id["r002"].status == "success"

    assert "无线键盘" in by_id["p002"].content
    assert "退货政策" in by_id["r002"].content

    # 第二次进入模型时，应看到两个工具结果
    received_tool_messages = [
        message
        for message in model.received[1]
        if isinstance(message, ToolMessage)
    ]

    assert len(received_tool_messages) == 2


# ============================================================
# 11. 执行轨迹与状态计数必须一致
# ============================================================

def test_trace_and_state_consistency():
    result, model = run_scenario("two_tools")

    assert result["events"] == [
        "validate_request",
        "call_model",
        "execute_tools",
        "call_model",
        "finish_answer",
    ]

    assert result["model_calls"] == 2
    assert result["tool_rounds"] == 1

    result_retry, model_retry = run_scenario(
        "transient_recovery"
    )

    # 一次失败尝试 + 一次成功尝试
    assert len(model_retry.received) == 2

    # 但只有成功的模型节点提交状态更新
    assert result_retry["model_calls"] == 1


# ============================================================
# 12. 同一图的独立请求不能共享本次执行状态
# ============================================================

def test_independent_graph_invocations():
    model = FaultModel([
        AIMessage(content="请求 A 的回复"),
        AIMessage(content="请求 B 的回复"),
    ])

    graph = create_reliable_graph(model)

    first = safe_invoke(
        graph,
        make_reliable_input("请求 A"),
    )

    second = safe_invoke(
        graph,
        make_reliable_input("请求 B"),
    )

    assert first["status"] == "completed"
    assert second["status"] == "completed"

    assert first["answer"] == "请求 A 的回复"
    assert second["answer"] == "请求 B 的回复"

    assert first["request_id"] != second["request_id"]

    assert first["model_calls"] == 1
    assert second["model_calls"] == 1

    assert len(first["messages"]) == 2
    assert len(second["messages"]) == 2


# ============================================================
# 13. 非法工具批次不能提前执行合法工具
# ============================================================

def test_unauthorized_batch_has_no_side_effect():
    executed = []

    @tool("lookup_product")
    def spy_lookup(product_id: str) -> str:
        """测试商品查询工具。"""
        executed.append(product_id)
        return "查询成功"

    model = FaultModel([
        AIMessage(
            content="",
            tool_calls=[
                call("lookup_product", "allowed001"),
                call(
                    "refund_order",
                    "forbidden002",
                    {"order_id": "1001"},
                ),
            ],
        ),
    ])

    graph = create_reliable_graph(
        model,
        tools=[spy_lookup],
    )

    result = safe_invoke(
        graph,
        make_reliable_input("查询商品并执行退款"),
    )

    assert result["status"] == "tool_rejected"
    assert result["error_code"] == "tool_not_allowed"

    # 整批校验拒绝后，合法工具也没有提前执行
    assert executed == []
    assert result["tool_rounds"] == 0
