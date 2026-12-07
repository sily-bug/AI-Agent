
import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from workflow_agent.graph_agent import create_agent_graph
from workflow_agent.mock_agent import ScriptedModel
from workflow_agent.state_agent import make_agent_input


def tool_call(name, call_id, product_id="P100"):
    return {
        "name": name,
        "args": {"product_id": product_id},
        "id": call_id,
    }


def make_graph(responses):
    model = ScriptedModel(responses)
    graph = create_agent_graph(model)
    return graph, model


def run_graph(
    graph,
    question="查询P100",
    max_tool_rounds=2,
):
    return graph.invoke(
        make_agent_input(
            question=question,
            max_tool_rounds=max_tool_rounds,
        ),
        config={"recursion_limit": 20},
    )


# ============================================================
# 1. 无需工具时直接回复
# ============================================================

def test_direct_answer():
    graph, model = make_graph([
        AIMessage(content="你好，我可以帮助查询商品。")
    ])

    result = run_graph(graph, question="你好")

    assert result["status"] == "completed"
    assert result["tool_rounds"] == 0
    assert result["model_calls"] == 1
    assert result["answer"] == "你好，我可以帮助查询商品。"
    assert "execute_tools" not in result["events"]


# ============================================================
# 2. 完成一次工具调用
# ============================================================

def test_single_tool_call():
    graph, model = make_graph([
        AIMessage(
            content="",
            tool_calls=[
                tool_call(
                    "lookup_product",
                    "call_001",
                )
            ],
        ),
        AIMessage(content="商品P100是一款无线键盘。"),
    ])

    result = run_graph(graph)

    assert result["status"] == "completed"
    assert result["tool_rounds"] == 1
    assert result["model_calls"] == 2

    tools = [
        m for m in result["messages"]
        if isinstance(m, ToolMessage)
    ]

    assert len(tools) == 1
    assert tools[0].tool_call_id == "call_001"
    assert "无线键盘" in tools[0].content

    # 第二次模型调用时必须已经收到工具结果
    assert any(
        isinstance(m, ToolMessage)
        for m in model.received[1]
    )


# ============================================================
# 3. 同一模型回复包含两个工具调用
# ============================================================

def test_two_tools_in_one_round():
    graph, model = make_graph([
        AIMessage(
            content="",
            tool_calls=[
                tool_call("lookup_product", "call_p"),
                tool_call("lookup_return_policy", "call_r"),
            ],
        ),
        AIMessage(content="已整理商品和退货政策。"),
    ])

    result = run_graph(graph)

    tools = [
        m for m in result["messages"]
        if isinstance(m, ToolMessage)
    ]

    assert result["tool_rounds"] == 1
    assert result["model_calls"] == 2
    assert len(tools) == 2

    # 不依赖并行工具的返回顺序
    by_id = {
        m.tool_call_id: m.content
        for m in tools
    }

    assert "call_p" in by_id
    assert "call_r" in by_id
    assert "无线键盘" in by_id["call_p"]
    assert "退货政策" in by_id["call_r"]


# ============================================================
# 4. 工具执行后模型仍然可以再次请求工具
# ============================================================

def test_two_tool_rounds():
    graph, model = make_graph([
        AIMessage(
            content="",
            tool_calls=[
                tool_call("lookup_product", "call_1")
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                tool_call(
                    "lookup_return_policy",
                    "call_2",
                )
            ],
        ),
        AIMessage(content="商品和退货政策均已查询。"),
    ])

    result = run_graph(graph, max_tool_rounds=2)

    assert result["status"] == "completed"
    assert result["tool_rounds"] == 2
    assert result["model_calls"] == 3
    assert result["events"].count("execute_tools") == 2


# ============================================================
# 5. 达到工具轮次上限时拒绝额外执行
# ============================================================

def test_tool_round_limit():
    graph, model = make_graph([
        AIMessage(
            content="",
            tool_calls=[
                tool_call("lookup_product", "first")
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                tool_call(
                    "lookup_product",
                    "blocked",
                    product_id="P200",
                )
            ],
        ),
    ])

    result = run_graph(
        graph,
        max_tool_rounds=1,
    )

    assert result["status"] == "tool_limit"
    assert result["tool_rounds"] == 1
    assert result["events"].count("execute_tools") == 1

    tools = [
        m for m in result["messages"]
        if isinstance(m, ToolMessage)
    ]

    assert len(tools) == 2

    by_id = {
        m.tool_call_id: m.content
        for m in tools
    }

    assert "无线键盘" in by_id["first"]
    assert "未执行" in by_id["blocked"]
    assert "无线鼠标" not in by_id["blocked"]


# ============================================================
# 6. 非法用户输入不能进入模型节点
# ============================================================

def test_empty_request_rejected():
    graph, model = make_graph([
        AIMessage(content="不会执行到这里")
    ])

    with pytest.raises(ValueError, match="非空用户消息"):
        run_graph(graph, question="   ")

    assert len(model.received) == 0


# ============================================================
# 7. 非法工具轮次配置必须被拒绝
# ============================================================

def test_invalid_tool_budget():
    graph, model = make_graph([
        AIMessage(content="不会执行到这里")
    ])

    with pytest.raises(ValueError, match="max_tool_rounds"):
        run_graph(graph, max_tool_rounds=0)

    assert len(model.received) == 0


# ============================================================
# 8. 不能将非法工具调用当成正常回复
# ============================================================

def test_invalid_tool_call():
    graph, model = make_graph([
        AIMessage(
            content="",
            invalid_tool_calls=[
                {
                    "name": "lookup_product",
                    "args": "{invalid json",
                    "id": "bad_001",
                    "error": "JSON 解析失败",
                }
            ],
        )
    ])

    result = run_graph(graph)

    assert result["status"] == "invalid_tool_call"
    assert result["tool_rounds"] == 0
    assert "execute_tools" not in result["events"]


# ============================================================
# 9. 模型响应类型不合法时显式报错
# ============================================================

def test_invalid_model_response():
    graph, model = make_graph([
        HumanMessage(content="错误的响应类型")
    ])

    with pytest.raises(TypeError, match="AIMessage"):
        run_graph(graph)


# ============================================================
# 10. 模型仅绑定允许的工具
# ============================================================

def test_tool_allowlist():
    graph, model = make_graph([
        AIMessage(content="无需工具")
    ])

    assert set(model.bound_tool_names) == {
        "lookup_product",
        "lookup_return_policy",
    }

    assert len(model.bound_tool_names) == 2


# ============================================================
# 11. 同一个 Graph 的独立运行不能串状态
# ============================================================

def test_independent_invocations():
    graph, model = make_graph([
        AIMessage(content="第一个请求"),
        AIMessage(content="第二个请求"),
    ])

    first = run_graph(graph, question="请求A")
    second = run_graph(graph, question="请求B")

    assert first["answer"] == "第一个请求"
    assert second["answer"] == "第二个请求"

    assert first["model_calls"] == 1
    assert second["model_calls"] == 1

    assert first["tool_rounds"] == 0
    assert second["tool_rounds"] == 0

    assert len(first["messages"]) == 2
    assert len(second["messages"]) == 2


# ============================================================
# 12. Stream 能追踪模型与工具节点的执行
# ============================================================

def test_stream_execution_trace():
    graph, model = make_graph([
        AIMessage(
            content="",
            tool_calls=[
                tool_call("lookup_product", "stream_001")
            ],
        ),
        AIMessage(content="查询完成"),
    ])

    updates = list(
        graph.stream(
            make_agent_input("查询P100"),
            config={"recursion_limit": 20},
            stream_mode="updates",
        )
    )

    executed_nodes = [
        node_name
        for chunk in updates
        for node_name in chunk.keys()
    ]

    assert executed_nodes == [
        "validate_request",
        "call_model",
        "execute_tools",
        "call_model",
        "finish_answer",
    ]
