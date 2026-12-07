
import pytest

from workflow_agent.graph_routing import (
    create_routing_graph,
)

from workflow_agent.nodes_routing import (
    classify_intent,
    route_request,
)


def execute(request, graph=None):
    if graph is None:
        graph = create_routing_graph()

    return graph.invoke({
        "request": request,
        "events": [],
    })


# ============================================================
# 1. 商品查询只能进入商品分支
# ============================================================

def test_product_route():
    result = execute("查询商品信息")

    assert result["intent"] == "product"

    assert result["events"] == [
        "normalize_request",
        "classify_intent",
        "lookup_product",
        "format_answer",
    ]

    assert "商品资料" in result["answer"]
    assert "lookup_order" not in result["events"]


# ============================================================
# 2. 订单查询只能进入订单分支
# ============================================================

def test_order_route():
    result = execute("查询我的订单")

    assert result["intent"] == "order"

    assert result["events"] == [
        "normalize_request",
        "classify_intent",
        "lookup_order",
        "format_answer",
    ]

    assert "订单查询" in result["answer"]
    assert "lookup_product" not in result["events"]


# ============================================================
# 3. 普通问候不执行查询工具
# ============================================================

def test_general_route():
    result = execute("你好")

    assert result["intent"] == "general"

    assert result["events"] == [
        "normalize_request",
        "classify_intent",
        "direct_reply",
    ]

    assert "lookup_product" not in result["events"]
    assert "lookup_order" not in result["events"]


# ============================================================
# 4. 未知业务进入兜底分支
# ============================================================

def test_unsupported_route():
    result = execute("帮我预订机票")

    assert result["intent"] == "unsupported"

    assert result["events"] == [
        "normalize_request",
        "classify_intent",
        "unsupported_reply",
    ]

    assert "当前仅支持" in result["answer"]


# ============================================================
# 5. 多意图歧义不能随意执行工具
# ============================================================

def test_ambiguous_request():
    result = execute("查询订单和商品信息")

    assert result["intent"] == "unsupported"

    assert "请分别提问" in result["answer"]
    assert "lookup_product" not in result["events"]
    assert "lookup_order" not in result["events"]


# ============================================================
# 6. 空输入必须被拒绝
# ============================================================

def test_empty_request():
    with pytest.raises(ValueError, match="不能为空"):
        execute("    ")


# ============================================================
# 7. 输入类型不合法必须被拒绝
# ============================================================

def test_invalid_input_type():
    with pytest.raises(TypeError, match="必须是字符串"):
        execute(123)


# ============================================================
# 8. 非法路由标识应明确报错
# ============================================================

def test_invalid_route_key():
    state = {
        "request": "查询商品",
        "events": [],
        "intent": "unknown_key",
    }

    with pytest.raises(ValueError, match="非法路由标识"):
        route_request(state)


# ============================================================
# 9. 同一个 Graph 的多次独立调用不会串状态
# ============================================================

def test_independent_invocations():
    graph = create_routing_graph()

    first = execute("查询商品", graph)
    second = execute("你好", graph)

    assert first["intent"] == "product"
    assert second["intent"] == "general"

    assert "lookup_product" in first["events"]
    assert "lookup_product" not in second["events"]

    assert len(first["events"]) == 4
    assert len(second["events"]) == 3


# ============================================================
# 10. Stream 只能出现被选中的业务节点
# ============================================================

def test_stream_branch_selection():
    graph = create_routing_graph()

    updates = list(
        graph.stream(
            {
                "request": "查询我的订单",
                "events": [],
            },
            stream_mode="updates",
        )
    )

    executed = [
        node
        for chunk in updates
        for node in chunk.keys()
    ]

    assert executed == [
        "normalize_request",
        "classify_intent",
        "lookup_order",
        "format_answer",
    ]


# ============================================================
# 11. 意图识别节点返回局部更新
# ============================================================

def test_classifier_returns_state_update():
    state = {
        "request": "查询订单",
        "normalized_request": "查询订单",
        "events": [],
    }

    update = classify_intent(state)

    assert update["intent"] == "order"
    assert update["events"] == ["classify_intent"]

    # 节点不直接修改传入的 State
    assert "intent" not in state
    assert state["events"] == []


# ============================================================
# 12. 图结构包含全部业务分支
# ============================================================

def test_graph_visualization():
    graph = create_routing_graph()

    mermaid = graph.get_graph().draw_mermaid()

    for node in [
        "classify_intent",
        "lookup_product",
        "lookup_order",
        "direct_reply",
        "unsupported_reply",
        "format_answer",
    ]:
        assert node in mermaid
