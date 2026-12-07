
from typing import Literal

from langgraph.graph import StateGraph, START, END

from .state_loop import LoopState
from .nodes_loop import (
    validate_input,
    lookup,
    evaluate_command,
    evaluate_edges,
    route_after_evaluate,
    finish_success,
    finish_failure,
)


Mode = Literal["command", "edges"]


def create_loop_graph(mode: Mode = "command"):
    if mode not in {"command", "edges"}:
        raise ValueError(f"不支持的循环模式: {mode}")

    builder = StateGraph(LoopState)

    # 注册节点
    builder.add_node("validate_input", validate_input)
    builder.add_node("lookup", lookup)

    if mode == "command":
        builder.add_node("evaluate", evaluate_command)
    else:
        builder.add_node("evaluate", evaluate_edges)

    builder.add_node("finish_success", finish_success)
    builder.add_node("finish_failure", finish_failure)

    # 公共固定路径
    builder.add_edge(START, "validate_input")
    builder.add_edge("validate_input", "lookup")
    builder.add_edge("lookup", "evaluate")

    # 两种动态路由方式
    if mode == "edges":
        builder.add_conditional_edges(
            "evaluate",
            route_after_evaluate,
            {
                "lookup": "lookup",
                "finish_success": "finish_success",
                "finish_failure": "finish_failure",
            },
        )

    # Command 模式下，不为 evaluate 添加
    # 额外的固定输出边或条件边。
    # 其路由完全由 evaluate_command 返回的
    # Command.goto 决定。

    builder.add_edge("finish_success", END)
    builder.add_edge("finish_failure", END)

    return builder.compile()
