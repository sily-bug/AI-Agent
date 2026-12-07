
"""Week 15 Day 3: Agent as Tool versus Handoff (offline mock)."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command

from day2_supervisor import WorkerAgent


# 模拟可信授权数据
# 生产环境应由后端认证、授权服务提供
ORDER_SCOPE = {
    "buyer": {"PO-1024"},
    "auditor": {"PO-1024"},
}

AGENT_GRANTS = {
    "buyer": {"price_agent"},
    "auditor": {"price_agent", "contract_agent"},
}


class CollaborationState(TypedDict):
    user_id: str
    order_id: str
    query: str
    active_agent: str
    status: str
    results: dict[str, dict[str, Any]]
    trace: list[dict[str, Any]]
    hops: int
    answer: str | None
    error: str | None


def initial_state(
    query: str,
    user_id: str = "auditor",
    order_id: str = "PO-1024",
) -> CollaborationState:
    return {
        "user_id": user_id,
        "order_id": order_id,
        "query": query,
        "active_agent": "entry",
        "status": "pending",
        "results": {},
        "trace": [],
        "hops": 0,
        "answer": None,
        "error": None,
    }


def select_agents(query: str) -> list[str]:
    """模拟 Manager/Triage 的初始模型决策。"""
    price = "价格" in query or "综合" in query
    contract = "合同" in query or "综合" in query

    return [
        agent
        for agent, needed in (
            ("price_agent", price),
            ("contract_agent", contract),
        )
        if needed
    ]


def authorize(
    state: CollaborationState,
    agent: str,
) -> None:
    """可信执行层验证订单范围和 Agent 委派权限。"""
    allowed_orders = ORDER_SCOPE.get(
        state["user_id"], set()
    )

    if state["order_id"] not in allowed_orders:
        raise PermissionError(
            "order_access_denied"
        )

    allowed_agents = AGENT_GRANTS.get(
        state["user_id"], set()
    )

    if agent not in allowed_agents:
        raise PermissionError(
            "agent_not_allowed"
        )


def invoke_specialist(
    agent: str,
    state: CollaborationState,
    failing: set[str],
) -> dict[str, Any]:
    """执行专业 Agent 的内部模型循环。"""
    authorize(state, agent)

    worker = WorkerAgent(
        agent,
        fail_tool=agent in failing,
    )

    return worker.run(state["order_id"])


# ==========================================================
# Mode A: Agent as Tool
# ==========================================================

def build_agent_as_tool_graph(
    fail_agents: tuple[str, ...] = (),
):
    failing = set(fail_agents)

    def call_agent_tool(
        agent: str,
        state: CollaborationState,
    ) -> dict[str, Any]:
        """把专业 Agent 包装为 Manager 可调用的子任务工具。"""
        return invoke_specialist(
            agent,
            state,
            failing,
        )

    def manager(state: CollaborationState) -> dict:
        plan = select_agents(state["query"])

        if not plan:
            return {
                "status": "failed",
                "active_agent": "manager",
                "error": "unknown_intent",
                "answer": "不支持该请求",
            }

        # 先验证全部委派权限，避免无授权的部分执行
        try:
            for agent in plan:
                authorize(state, agent)
        except PermissionError as exc:
            return {
                "status": "failed",
                "active_agent": "manager",
                "error": str(exc),
                "answer": "任务未授权，未执行子任务",
            }

        results: dict[str, dict[str, Any]] = {}
        trace: list[dict[str, Any]] = []

        for agent in plan:
            # Manager 调用 Agent 工具并等待返回
            outcome = call_agent_tool(agent, state)

            results[agent] = outcome

            trace.append({
                "type": "agent_as_tool",
                "agent": agent,
                "status": outcome["status"],
            })

            trace.extend(outcome["trace"])

            if outcome["status"] != "completed":
                return {
                    "active_agent": "manager",
                    "status": "failed",
                    "error": f"{agent}_failed",
                    "answer": "子任务失败，无法形成完整报告",
                    "results": results,
                    "trace": trace,
                }

        # 子任务结束后，由 Manager 负责最终汇总
        return {
            "active_agent": "manager",
            "status": "completed",
            "results": results,
            "trace": trace,
            "answer": "；".join(
                results[name]["answer"]
                for name in plan
            ),
        }

    graph = StateGraph(CollaborationState)

    graph.add_node("manager", manager)

    graph.add_edge(START, "manager")
    graph.add_edge("manager", END)

    return graph.compile()


# ==========================================================
# Mode B: Handoff
# ==========================================================

def build_handoff_graph(
    fail_agents: tuple[str, ...] = (),
):
    failing = set(fail_agents)

    def triage(
        state: CollaborationState,
    ) -> Command[
        Literal[
            "price_agent",
            "contract_agent",
            "reject",
        ]
    ]:
        plan = select_agents(state["query"])

        # 当前演示要求一次移交给一个专业 Agent
        if len(plan) != 1:
            return Command(
                goto="reject",
                update={
                    "status": "failed",
                    "error": "handoff_requires_one_specialist",
                },
            )

        agent = plan[0]

        # 移交控制权之前进行授权
        try:
            authorize(state, agent)
        except PermissionError as exc:
            return Command(
                goto="reject",
                update={
                    "status": "failed",
                    "error": str(exc),
                },
            )

        # 限制重复移交
        if state["hops"] >= 1:
            return Command(
                goto="reject",
                update={
                    "status": "failed",
                    "error": "handoff_limit",
                },
            )

        # Command 同时更新状态和下一执行节点
        return Command(
            goto=agent,
            update={
                "active_agent": agent,
                "hops": state["hops"] + 1,
                "trace": [
                    *state["trace"],
                    {
                        "type": "handoff",
                        "from": "triage",
                        "to": agent,
                    },
                ],
            },
        )

    def make_specialist_node(agent: str):
        def specialist_node(
            state: CollaborationState,
        ) -> dict:
            # 移交后由目标专业 Agent 执行
            outcome = invoke_specialist(
                agent,
                state,
                failing,
            )

            success = (
                outcome["status"] == "completed"
            )

            return {
                "status": (
                    "completed"
                    if success
                    else "failed"
                ),
                "error": (
                    None
                    if success
                    else f"{agent}_failed"
                ),
                "answer": (
                    outcome["answer"]
                    if success
                    else "专业处理失败"
                ),
                "results": {
                    agent: outcome,
                },
                "trace": [
                    *state["trace"],
                    *outcome["trace"],
                ],
            }

        return specialist_node

    def reject(state: CollaborationState) -> dict:
        return {
            "answer": (
                f"无法移交：{state['error']}"
            )
        }

    graph = StateGraph(CollaborationState)

    graph.add_node("triage", triage)

    graph.add_node(
        "price_agent",
        make_specialist_node("price_agent"),
    )

    graph.add_node(
        "contract_agent",
        make_specialist_node("contract_agent"),
    )

    graph.add_node("reject", reject)

    graph.add_edge(START, "triage")

    # 移交后没有自动返回 triage 的边
    for node in (
        "price_agent",
        "contract_agent",
        "reject",
    ):
        graph.add_edge(node, END)

    return graph.compile()


if __name__ == "__main__":
    manager = build_agent_as_tool_graph()
    handoff = build_handoff_graph()

    examples = (
        (
            "agent_as_tool",
            manager,
            "综合采购审核：价格与合同",
        ),
        (
            "handoff",
            handoff,
            "合同条款审核",
        ),
    )

    for name, app, query in examples:
        result = app.invoke(
            initial_state(query)
        )

        print(
            name,
            result["status"],
            result["active_agent"],
            result["answer"],
        )

        print(
            "trace:",
            result["trace"],
        )
