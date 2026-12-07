
from langgraph.graph import StateGraph, START, END

from .state_routing import RoutingState

from .nodes_routing import (
    normalize_request,
    classify_intent,
    route_request,
    lookup_product,
    lookup_order,
    format_answer,
    direct_reply,
    unsupported_reply,
)


def create_routing_graph():
    builder = StateGraph(RoutingState)

    # 1. 注册所有节点
    builder.add_node(
        "normalize_request",
        normalize_request,
    )

    builder.add_node(
        "classify_intent",
        classify_intent,
    )

    builder.add_node(
        "lookup_product",
        lookup_product,
    )

    builder.add_node(
        "lookup_order",
        lookup_order,
    )

    builder.add_node(
        "format_answer",
        format_answer,
    )

    builder.add_node(
        "direct_reply",
        direct_reply,
    )

    builder.add_node(
        "unsupported_reply",
        unsupported_reply,
    )

    # 2. 固定执行部分
    builder.add_edge(START, "normalize_request")

    builder.add_edge(
        "normalize_request",
        "classify_intent",
    )

    # 3. 条件路由：根据 State.intent 选择路径
    builder.add_conditional_edges(
        "classify_intent",
        route_request,
        {
            "product": "lookup_product",
            "order": "lookup_order",
            "general": "direct_reply",
            "unsupported": "unsupported_reply",
        },
    )

    # 4. 两条业务查询路径汇合
    builder.add_edge(
        "lookup_product",
        "format_answer",
    )

    builder.add_edge(
        "lookup_order",
        "format_answer",
    )

    # 5. 定义各分支结束位置
    builder.add_edge("format_answer", END)

    builder.add_edge("direct_reply", END)

    builder.add_edge("unsupported_reply", END)

    # 6. 编译
    return builder.compile()
