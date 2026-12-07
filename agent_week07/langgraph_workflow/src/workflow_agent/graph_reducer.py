
from langgraph.graph import StateGraph, START, END

from .state_reducer import ConsultationState
from .nodes_reducer import (
    normalize_request,
    lookup_product,
    lookup_policy,
    generate_answer,
)


def create_reducer_graph():
    builder = StateGraph(ConsultationState)

    # 注册节点
    builder.add_node(
        "normalize_request",
        normalize_request,
    )
    builder.add_node(
        "lookup_product",
        lookup_product,
    )
    builder.add_node(
        "lookup_policy",
        lookup_policy,
    )
    builder.add_node(
        "generate_answer",
        generate_answer,
    )

    # 第一步：规范化输入
    builder.add_edge(START, "normalize_request")

    # 第二步：两个节点可以并行执行
    builder.add_edge(
        "normalize_request",
        "lookup_product",
    )
    builder.add_edge(
        "normalize_request",
        "lookup_policy",
    )

    # 第三步：等待两个查询节点均完成
    builder.add_edge(
        ["lookup_product", "lookup_policy"],
        "generate_answer",
    )

    # 第四步：工作流结束
    builder.add_edge("generate_answer", END)

    return builder.compile()
