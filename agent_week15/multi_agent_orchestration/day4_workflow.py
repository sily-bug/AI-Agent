
"""Week 15 Day 4: Planner-Executor-Reviewer, offline role simulation."""
from __future__ import annotations

import json
from typing import Any, TypedDict
from langgraph.graph import START, END, StateGraph


ORDERS = {
    "PO-1024": {
        "order_unit_price": 120.0,
        "quote_unit_price": 110.0,
        "payment_term": "NET30",
        "contract_risk": "low",
    }
}


class Task(TypedDict):
    task_id: str
    depends_on: list[str]


class AuditState(TypedDict):
    query: str
    order_id: str
    plan: list[Task]
    results: dict[str, dict[str, Any]]
    attempts: dict[str, int]
    next_task: str | None
    draft: str | None
    review: dict[str, Any]
    review_rounds: int
    status: str
    error: str | None
    answer: str | None
    trace: list[dict[str, Any]]


def initial_state(
    query: str,
    order_id: str = "PO-1024",
) -> AuditState:
    return {
        "query": query,
        "order_id": order_id,
        "plan": [],
        "results": {},
        "attempts": {},
        "next_task": None,
        "draft": None,
        "review": {},
        "review_rounds": 0,
        "status": "pending",
        "error": None,
        "answer": None,
        "trace": [],
    }


class MockPlanner:
    """模拟 Planner 的结构化规划输出。"""

    def plan(self, query: str) -> list[Task]:
        want_price = (
            "价格" in query
            or "报价" in query
            or "综合" in query
        )
        want_contract = (
            "合同" in query
            or "综合" in query
        )

        tasks: list[Task] = []

        if want_price:
            tasks.append({
                "task_id": "price_check",
                "depends_on": [],
            })

        if want_contract:
            tasks.append({
                "task_id": "contract_check",
                "depends_on": [],
            })

        if want_price and want_contract:
            tasks.append({
                "task_id": "reconcile",
                "depends_on": [
                    "price_check",
                    "contract_check",
                ],
            })

        return tasks


class MockExecutor:
    """模拟 Executor，执行限定的只读业务任务。"""

    def __init__(
        self,
        *,
        bad_price_once: bool = False,
        always_bad_price: bool = False,
    ):
        self.bad_price_once = bad_price_once
        self.always_bad_price = always_bad_price

    def execute(
        self,
        task_id: str,
        order_id: str,
        results: dict[str, dict[str, Any]],
        attempt: int,
    ) -> dict[str, Any]:
        order = ORDERS.get(order_id)

        if order is None:
            return {
                "status": "failed",
                "error": "order_not_found",
            }

        if task_id == "price_check":
            quote = order["quote_unit_price"]

            if quote <= 0:
                return {
                    "status": "failed",
                    "error": "invalid_quote",
                }

            difference = round(
                (
                    order["order_unit_price"] - quote
                ) / quote * 100,
                2,
            )

            # 模拟模型第一次计算错误
            if (
                self.always_bad_price
                or (
                    self.bad_price_once
                    and attempt == 1
                )
            ):
                difference = 1.0

            return {
                "status": "completed",
                "data": {
                    "order_unit_price": (
                        order["order_unit_price"]
                    ),
                    "quote_unit_price": quote,
                    "difference_percent": difference,
                    "abnormal": difference > 5,
                },
                "source": (
                    "mock:purchase_order+supplier_quote"
                ),
            }

        if task_id == "contract_check":
            return {
                "status": "completed",
                "data": {
                    "payment_term": order["payment_term"],
                    "risk": order["contract_risk"],
                },
                "source": "mock:contract",
            }

        if task_id == "reconcile":
            dependencies = (
                "price_check",
                "contract_check",
            )

            if any(
                results[dep]["status"] != "completed"
                for dep in dependencies
            ):
                return {
                    "status": "failed",
                    "error": "missing_dependency",
                }

            price_abnormal = results[
                "price_check"
            ]["data"]["abnormal"]

            risk = results[
                "contract_check"
            ]["data"]["risk"]

            summary = (
                "价格"
                + ("异常" if price_abnormal else "正常")
                + "；合同风险="
                + risk
            )

            return {
                "status": "completed",
                "data": {
                    "summary": summary,
                },
                "source": (
                    "derived:price_check+contract_check"
                ),
            }

        return {
            "status": "failed",
            "error": "unknown_task",
        }


class MockReviewer:
    """模拟独立结果审核，不负责业务授权。"""

    def review(
        self,
        state: AuditState,
    ) -> dict[str, Any]:
        results = state["results"]

        if "price_check" in results:
            data = results[
                "price_check"
            ]["data"]

            expected = round(
                (
                    data["order_unit_price"]
                    - data["quote_unit_price"]
                )
                / data["quote_unit_price"]
                * 100,
                2,
            )

            inconsistent = (
                abs(
                    expected
                    - data["difference_percent"]
                ) > 1e-6
                or data["abnormal"] != (
                    expected > 5
                )
            )

            if inconsistent:
                return {
                    "decision": "revise",
                    "redo_tasks": ["price_check"],
                    "reason": (
                        "price_result_inconsistent"
                    ),
                }

        required = {
            task["task_id"]
            for task in state["plan"]
        }

        if not required <= set(results):
            return {
                "decision": "failed",
                "redo_tasks": [],
                "reason": "missing_required_results",
            }

        if not state["draft"]:
            return {
                "decision": "failed",
                "redo_tasks": [],
                "reason": "empty_draft",
            }

        return {
            "decision": "approved",
            "redo_tasks": [],
            "reason": "evidence_consistent",
        }


def build_app(
    *,
    bad_price_once: bool = False,
    always_bad_price: bool = False,
    max_task_attempts: int = 2,
    max_reviews: int = 2,
):
    if max_task_attempts < 1 or max_reviews < 1:
        raise ValueError("limits must be positive")

    planner_role = MockPlanner()

    executor_role = MockExecutor(
        bad_price_once=bad_price_once,
        always_bad_price=always_bad_price,
    )

    reviewer_role = MockReviewer()

    # ============ Planner Node ============

    def planner(state: AuditState) -> dict:
        plan = planner_role.plan(state["query"])

        if not plan:
            return {
                "status": "failed",
                "error": "unknown_intent",
                "plan": [],
            }

        return {
            "plan": plan,
            "status": "running",
            "trace": [
                *state["trace"],
                {
                    "node": "planner",
                    "tasks": [
                        x["task_id"]
                        for x in plan
                    ],
                },
            ],
        }

    # ============ Task Dispatcher ============

    def dispatcher(state: AuditState) -> dict:
        if state["status"] == "failed":
            return {"next_task": None}

        for task in state["plan"]:
            task_id = task["task_id"]

            if task_id in state["results"]:
                if (
                    state["results"][task_id]["status"]
                    != "completed"
                ):
                    return {
                        "status": "failed",
                        "error": f"{task_id}_failed",
                        "next_task": None,
                    }
                continue

            dependencies_ready = all(
                dep in state["results"]
                and state["results"][dep]["status"]
                == "completed"
                for dep in task["depends_on"]
            )

            if dependencies_ready:
                attempts = state["attempts"].get(
                    task_id, 0
                )

                if attempts >= max_task_attempts:
                    return {
                        "status": "failed",
                        "error": "task_attempt_limit",
                        "next_task": None,
                    }

                return {
                    "next_task": task_id
                }

        remaining = [
            task
            for task in state["plan"]
            if task["task_id"]
            not in state["results"]
        ]

        if remaining:
            return {
                "next_task": None,
                "status": "failed",
                "error": "dependency_unresolved",
            }

        return {"next_task": None}

    def route_dispatcher(state: AuditState) -> str:
        if state["status"] == "failed":
            return "finish"

        if state["next_task"]:
            return "executor"

        return "draft"

    # ============ Executor Node ============

    def executor(state: AuditState) -> dict:
        task_id = state["next_task"]

        if task_id is None:
            raise RuntimeError(
                "executor received no task"
            )

        attempt = (
            state["attempts"].get(task_id, 0)
            + 1
        )

        outcome = executor_role.execute(
            task_id,
            state["order_id"],
            state["results"],
            attempt,
        )

        return {
            "attempts": {
                **state["attempts"],
                task_id: attempt,
            },
            "results": {
                **state["results"],
                task_id: outcome,
            },
            "trace": [
                *state["trace"],
                {
                    "node": "executor",
                    "task": task_id,
                    "attempt": attempt,
                    "status": outcome["status"],
                },
            ],
        }

    # ============ Draft Generation ============

    def draft(state: AuditState) -> dict:
        segments: list[str] = []

        if "price_check" in state["results"]:
            data = state["results"][
                "price_check"
            ]["data"]

            segments.append(
                f"价格差异 "
                f"{data['difference_percent']:.2f}%，"
                f"核验"
                f"{'异常' if data['abnormal'] else '正常'}"
            )

        if "contract_check" in state["results"]:
            data = state["results"][
                "contract_check"
            ]["data"]

            segments.append(
                f"合同付款 {data['payment_term']}，"
                f"风险 {data['risk']}"
            )

        return {
            "draft": (
                f"订单 {state['order_id']}："
                + "；".join(segments)
            )
        }

    # ============ Reviewer Node ============

    def reviewer(state: AuditState) -> dict:
        assessment = reviewer_role.review(state)
        rounds = state["review_rounds"] + 1

        updates = {
            "review": assessment,
            "review_rounds": rounds,
            "trace": [
                *state["trace"],
                {
                    "node": "reviewer",
                    "round": rounds,
                    "decision": (
                        assessment["decision"]
                    ),
                    "reason": (
                        assessment["reason"]
                    ),
                },
            ],
        }

        if assessment["decision"] == "approved":
            updates["status"] = "completed"

        elif (
            assessment["decision"] == "failed"
            or rounds >= max_reviews
        ):
            updates["status"] = "failed"

            updates["error"] = (
                assessment["reason"]
                if assessment["decision"] == "failed"
                else "review_limit"
            )

        return updates

    def route_review(state: AuditState) -> str:
        if state["status"] in (
            "completed",
            "failed",
        ):
            return "finish"

        return "repair"

    # ============ Selective Repair ============

    def repair(state: AuditState) -> dict:
        bad = set(
            state["review"]["redo_tasks"]
        )

        # 递归找出依赖错误任务的下游任务
        changed = True

        while changed:
            old_count = len(bad)

            for task in state["plan"]:
                if any(
                    dep in bad
                    for dep in task["depends_on"]
                ):
                    bad.add(task["task_id"])

            changed = len(bad) != old_count

        # 保留不受影响的任务结果
        remaining = {
            key: value
            for key, value in state["results"].items()
            if key not in bad
        }

        return {
            "results": remaining,
            "draft": None,
            "trace": [
                *state["trace"],
                {
                    "node": "repair",
                    "invalidated": sorted(bad),
                },
            ],
        }

    # ============ Finish Node ============

    def finish(state: AuditState) -> dict:
        approved = (
            state["status"] == "completed"
            and state["review"].get("decision")
            == "approved"
        )

        if approved:
            return {
                "answer": state["draft"]
            }

        return {
            "answer": (
                "审核未完成："
                + (
                    state["error"]
                    or "unknown_failure"
                )
            )
        }

    # ============ LangGraph Assembly ============

    builder = StateGraph(AuditState)

    for name, fn in (
        ("planner", planner),
        ("dispatcher", dispatcher),
        ("executor", executor),
        ("draft", draft),
        ("reviewer", reviewer),
        ("repair", repair),
        ("finish", finish),
    ):
        builder.add_node(name, fn)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "dispatcher")

    builder.add_conditional_edges(
        "dispatcher",
        route_dispatcher,
        {
            "executor": "executor",
            "draft": "draft",
            "finish": "finish",
        },
    )

    builder.add_edge("executor", "dispatcher")
    builder.add_edge("draft", "reviewer")

    builder.add_conditional_edges(
        "reviewer",
        route_review,
        {
            "repair": "repair",
            "finish": "finish",
        },
    )

    builder.add_edge("repair", "dispatcher")
    builder.add_edge("finish", END)

    return builder.compile()


if __name__ == "__main__":
    for label, options in (
        ("normal", {}),
        (
            "review-repair",
            {"bad_price_once": True},
        ),
    ):
        result = build_app(**options).invoke(
            initial_state("综合采购审核")
        )

        print(
            label,
            json.dumps(
                {
                    key: result[key]
                    for key in (
                        "status",
                        "answer",
                        "review_rounds",
                        "attempts",
                        "trace",
                    )
                },
                ensure_ascii=False,
                indent=2,
            ),
        )
