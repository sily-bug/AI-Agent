
from langgraph.graph import StateGraph, START, END

from .state import WorkflowState
from .nodes import normalize_request, generate_answer


def create_graph():
    # 1. 创建状态图构建器
    builder = StateGraph(WorkflowState)

    # 2. 注册节点
    builder.add_node(
        "normalize_request",
        normalize_request,
    )

    builder.add_node(
        "generate_answer",
        generate_answer,
    )

    # 3. 定义执行路径
    builder.add_edge(
        START,
        "normalize_request",
    )

    builder.add_edge(
        "normalize_request",
        "generate_answer",
    )

    builder.add_edge(
        "generate_answer",
        END,
    )

    # 4. 编译为可执行图
    return builder.compile()
