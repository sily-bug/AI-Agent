
"""Week 15 Day 2: Router + Supervisor + simulated Worker Agents."""

from __future__ import annotations

import json
from typing import Any, TypedDict

from langgraph.graph import StateGraph, START, END


# 仅用于演示的只读业务数据
DATA = {
    "PO-1024": {
        "price": {
            "order_price": 120,
            "quote_price": 110,
        },
        "contract": {
            "payment_term": "NET30",
            "risk": "none",
        },
    }
}

# Worker 与允许调用的工具映射
AGENT_TOOL = {
    "price_agent": "get_price_evidence",
    "contract_agent": "get_contract_evidence",
}


class MockWorkerModel:
    """模拟每个 Worker 独立的模型决策。"""

    def __init__(self, worker: str):
        self.worker = worker

    def complete(
        self,
        messages: list[dict[str, Any]],
        order_id: str,
    ) -> dict:
        tool_messages = [
            m for m in messages
            if m["role"] == "tool"
        ]

        if not tool_messages:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": f"{self.worker}-1",
                    "type": "function",
                    "function": {
                        "name": AGENT_TOOL[self.worker],
                        "arguments": json.dumps({
                            "order_id": order_id
                        }),
                    },
                }],
            }

        evidence = json.loads(
            tool_messages[-1]["content"]
        )

        if self.worker == "price_agent":
            diff = (
                (evidence["order_price"]
                 - evidence["quote_price"])
                / evidence["quote_price"] * 100
            )
            answer = (
                f"价格差异 {diff:.2f}%，"
                + ("异常" if diff > 5 else "正常")
            )
        else:
            answer = (
                f"合同付款条款 "
                f"{evidence['payment_term']}，"
                f"风险={evidence['risk']}"
            )

        return {
            "role": "assistant",
            "content": answer,
        }


class WorkerAgent:
    """具有独立模拟模型循环和工具权限的 Worker。"""

    def __init__(
        self,
        worker: str,
        fail_tool: bool = False,
    ):
        if worker not in AGENT_TOOL:
            raise ValueError("unknown worker")

        self.worker = worker
        self.model = MockWorkerModel(worker)
        self.fail_tool = fail_tool

    def run(self, order_id: str) -> dict:
        messages: list[dict[str, Any]] = [{
            "role": "system",
            "content": (
                f"You are {self.worker}; "
                "use only your assigned read-only tool."
            ),
        }]

        trace = []
        verified_data: dict[str, Any] = {}

        for model_calls in range(1, 4):
            response = self.model.complete(
                messages,
                order_id,
            )
            messages.append(response)

            calls = response.get("tool_calls", [])

            if not calls:
                return {
                    "status": "completed",
                    "answer": response["content"],
                    "data": verified_data,
                    "model_calls": model_calls,
                    "trace": trace,
                }

            for call in calls:
                name = call["function"]["name"]

                try:
                    arguments = json.loads(
                        call["function"]["arguments"]
                    )

                    if (
                        name != AGENT_TOOL[self.worker]
                        or not isinstance(arguments, dict)
                        or set(arguments) != {"order_id"}
                        or arguments["order_id"] != order_id
                    ):
                        raise PermissionError(
                            "invalid tool or order scope"
                        )

                    if self.fail_tool:
                        raise TimeoutError(
                            "simulated tool timeout"
                        )

                    field = (
                        "price"
                        if self.worker == "price_agent"
                        else "contract"
                    )

                    payload = DATA[order_id][field]

                    if field == "price":
                        if payload["quote_price"] <= 0:
                            raise ValueError(
                                "invalid quote price"
                            )

                        # 确定性业务规则，不信任模型自报判断
                        verified_data["price_abnormal"] = (
                            payload["order_price"]
                            > 1.05 * payload["quote_price"]
                        )

                except (
                    KeyError,
                    ValueError,
                    PermissionError,
                    TimeoutError,
                ) as exc:
                    trace.append({
                        "worker": self.worker,
                        "tool": name,
                        "status": "failed",
                        "error": str(exc),
                    })

                    return {
                        "status": "failed",
                        "answer": None,
                        "model_calls": model_calls,
                        "trace": trace,
                        "error": str(exc),
                    }

                trace.append({
                    "worker": self.worker,
                    "tool": name,
                    "status": "ok",
                })

                messages.append({
                    "role": "tool",
                    "name": name,
                    "tool_call_id": call["id"],
                    "content": json.dumps(payload),
                })

        return {
            "status": "failed",
            "answer": None,
            "model_calls": 3,
            "trace": trace,
            "error": "worker_max_rounds",
        }


class WorkflowState(TypedDict):
    query: str
    order_id: str
    required_workers: list[str]
    next_worker: str
    results: dict[str, dict[str, Any]]
    trace: list[dict[str, Any]]
    decisions: int
    status: str
    error: str | None
    answer: str | None


def initial_state(
    query: str,
    order_id: str = "PO-1024",
) -> WorkflowState:
    return {
        "query": query,
        "order_id": order_id,
        "required_workers": [],
        "next_worker": "finish",
        "results": {},
        "trace": [],
        "decisions": 0,
        "status": "pending",
        "error": None,
        "answer": None,
    }


def build_app(
    max_assignments: int = 3,
    fail_workers: tuple[str, ...] = (),
):
    if max_assignments < 1:
        raise ValueError(
            "max_assignments must be positive"
        )

    workers = {
        name: WorkerAgent(
            name,
            name in fail_workers,
        )
        for name in AGENT_TOOL
    }

    # ========== Router ==========

    def router(state: WorkflowState) -> dict:
        query = state["query"]

        conditional_contract = (
            "异常再审合同" in query
        )

        wants_price = (
            "价格" in query
            or "报价" in query
            or "综合" in query
        )

        wants_contract = (
            "合同" in query
            or "综合" in query
        ) and not conditional_contract

        required = [
            name
            for name, needed in (
                ("price_agent", wants_price),
                ("contract_agent", wants_contract),
            )
            if needed
        ]

        if not required:
            return {
                "required_workers": [],
                "status": "failed",
                "error": "unknown_intent",
            }

        return {
            "required_workers": required,
            "status": "running",
        }

    # ========== Supervisor ==========

    def supervisor(state: WorkflowState) -> dict:
        decisions = state["decisions"] + 1

        if state["status"] == "failed":
            return {
                "decisions": decisions,
                "next_worker": "finish",
            }

        if any(
            value["status"] == "failed"
            for value in state["results"].values()
        ):
            return {
                "decisions": decisions,
                "next_worker": "finish",
                "status": "failed",
                "error": "worker_failed",
            }

        required = list(state["required_workers"])
        price_result = state["results"].get(
            "price_agent"
        )

        # 根据 Worker 返回的已校验业务数据扩展任务
        if (
            "异常再审合同" in state["query"]
            and price_result is not None
            and price_result["status"] == "completed"
            and price_result.get("data", {}).get(
                "price_abnormal"
            )
            and "contract_agent" not in required
        ):
            required.append("contract_agent")

        missing = [
            name for name in required
            if name not in state["results"]
        ]

        if not missing:
            return {
                "decisions": decisions,
                "next_worker": "finish",
                "required_workers": required,
                "status": "completed",
            }

        if state["decisions"] >= max_assignments:
            return {
                "decisions": decisions,
                "next_worker": "finish",
                "required_workers": required,
                "status": "failed",
                "error": "supervisor_limit",
            }

        return {
            "decisions": decisions,
            "next_worker": missing[0],
            "required_workers": required,
        }

    # ========== Worker Nodes ==========

    def make_worker_node(name: str):
        def worker_node(state: WorkflowState) -> dict:
            if (
                state["next_worker"] != name
                or name not in state["required_workers"]
            ):
                raise PermissionError(
                    "worker is not authorized for this task"
                )

            worker_result = workers[name].run(
                state["order_id"]
            )

            return {
                "results": {
                    **state["results"],
                    name: worker_result,
                },
                "trace": [
                    *state["trace"],
                    *worker_result["trace"],
                ],
            }

        return worker_node

    # ========== Final Result ==========

    def finish(state: WorkflowState) -> dict:
        if state["status"] != "completed":
            return {
                "answer": (
                    f"任务失败：{state['error']}"
                )
            }

        parts = [
            state["results"][name]["answer"]
            for name in state["required_workers"]
        ]

        return {
            "answer": "；".join(parts)
        }

    # ========== LangGraph Assembly ==========

    builder = StateGraph(WorkflowState)

    builder.add_node("router", router)
    builder.add_node("supervisor", supervisor)

    builder.add_node(
        "price_agent",
        make_worker_node("price_agent"),
    )
    builder.add_node(
        "contract_agent",
        make_worker_node("contract_agent"),
    )
    builder.add_node("finish", finish)

    builder.add_edge(START, "router")
    builder.add_edge("router", "supervisor")

    builder.add_conditional_edges(
        "supervisor",
        lambda state: state["next_worker"],
        {
            "price_agent": "price_agent",
            "contract_agent": "contract_agent",
            "finish": "finish",
        },
    )

    builder.add_edge("price_agent", "supervisor")
    builder.add_edge("contract_agent", "supervisor")
    builder.add_edge("finish", END)

    return builder.compile()


if __name__ == "__main__":
    app = build_app()

    for query in (
        "核验采购价格",
        "审查采购合同",
        "综合采购审核",
        "核验价格，异常再审合同",
    ):
        result = app.invoke(initial_state(query))

        print(json.dumps(
            {
                key: result[key]
                for key in (
                    "query",
                    "status",
                    "required_workers",
                    "decisions",
                    "trace",
                    "answer",
                )
            },
            ensure_ascii=False,
            indent=2,
        ))
