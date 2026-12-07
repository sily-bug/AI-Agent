
"""Week 15 Day 5: LangGraph dynamic fan-out and isolated worker failure."""
from __future__ import annotations

import asyncio
import json
import operator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send


TASKS = ("price_check", "contract_check", "supplier_check")
MOCK_DB = {
    "PO-1024": {
        "price_check": {"order_price": 120.0, "quote_price": 110.0},
        "contract_check": {"payment_term": "NET30", "risk": "low"},
        "supplier_check": {"supplier_risk": "low"},
    }
}


class OverallState(TypedDict):
    order_id: str
    require_supplier: bool
    plan: list[str]
    outcomes: Annotated[list[dict[str, Any]], operator.add]
    results: dict[str, dict[str, Any]]
    trace: list[dict[str, Any]]
    peak_parallel: int
    status: str
    answer: str | None


class WorkerInput(TypedDict):
    order_id: str
    task_id: str


def initial_state(order_id: str = "PO-1024", *, strict: bool = False) -> OverallState:
    return {
        "order_id": order_id,
        "require_supplier": strict,
        "plan": [],
        "outcomes": [],
        "results": {},
        "trace": [],
        "peak_parallel": 0,
        "status": "pending",
        "answer": None,
    }


class MockMCP:
    """Only read-only tools. Delays allow real asyncio concurrency tests."""

    def __init__(self, faults: dict[str, str]):
        self.faults = faults
        self.active = 0
        self.peak_parallel = 0

    async def read(self, task_id: str, order_id: str, attempt: int) -> dict:
        self.active += 1
        self.peak_parallel = max(self.peak_parallel, self.active)
        try:
            fault = self.faults.get(task_id, "")
            force_timeout = (
                fault == "timeout_always"
                or (fault == "timeout_once" and attempt == 1)
            )
            await asyncio.sleep(0.08 if force_timeout else 0.01)
            if fault == "permission_denied":
                raise PermissionError("tool_access_denied")
            if fault == "service_unavailable":
                raise ConnectionError("mcp_service_unavailable")
            if fault == "unavailable_once" and attempt == 1:
                raise ConnectionError("temporary_disconnect")
            if order_id not in MOCK_DB:
                raise LookupError("order_not_found")
            if task_id not in TASKS:
                raise ValueError("unknown_task")
            return dict(MOCK_DB[order_id][task_id])
        finally:
            self.active -= 1


def build_app(
    *,
    faults: dict[str, str] | None = None,
    max_attempts: int = 2,
    call_timeout: float = 0.03,
):
    if max_attempts < 1 or call_timeout <= 0:
        raise ValueError("invalid_retry_config")

    service = MockMCP(faults or {})

    def planner(state: OverallState) -> dict:
        return {"plan": list(TASKS), "status": "running"}

    def fanout(state: OverallState) -> list[Send]:
        return [
            Send("worker", {"order_id": state["order_id"], "task_id": task})
            for task in state["plan"]
        ]

    async def worker(input_state: WorkerInput) -> dict:
        task_id = input_state["task_id"]
        order_id = input_state["order_id"]
        history: list[dict[str, Any]] = []
        for attempt in range(1, max_attempts + 1):
            try:
                data = await asyncio.wait_for(
                    service.read(task_id, order_id, attempt),
                    timeout=call_timeout,
                )
                history.append({
                    "worker": task_id, "attempt": attempt, "status": "ok"
                })
                return {"outcomes": [{
                    "task_id": task_id, "status": "completed",
                    "attempts": attempt, "data": data, "history": history,
                }]}
            except (TimeoutError, ConnectionError) as exc:
                code = "timeout" if isinstance(exc, TimeoutError) else "unavailable"
                history.append({
                    "worker": task_id, "attempt": attempt,
                    "status": "failed", "error": code,
                })
                if attempt < max_attempts:
                    await asyncio.sleep(0.002 * attempt)
                    continue
            except (PermissionError, LookupError, ValueError) as exc:
                code = str(exc)
                history.append({
                    "worker": task_id, "attempt": attempt,
                    "status": "failed", "error": code,
                })
            return {"outcomes": [{
                "task_id": task_id, "status": "failed",
                "attempts": attempt, "error": code, "history": history,
            }]}
        raise RuntimeError("unreachable")

    def collect(state: OverallState) -> dict:
        outcomes = state["outcomes"]
        if len(outcomes) != len(state["plan"]):
            raise RuntimeError("missing_worker_outcomes")
        results = {outcome["task_id"]: outcome for outcome in outcomes}
        if set(results) != set(state["plan"]) or len(results) != len(outcomes):
            raise RuntimeError("duplicate_or_unknown_worker_result")

        required = {"price_check", "contract_check"}
        if state["require_supplier"]:
            required.add("supplier_check")

        if any(results[t]["status"] != "completed" for t in required):
            status = "failed"
        elif any(item["status"] != "completed" for item in results.values()):
            status = "partial"
        else:
            status = "completed"

        return {
            "results": results,
            "status": status,
            "trace": [event for t in state["plan"] for event in results[t]["history"]],
            "peak_parallel": service.peak_parallel,
        }

    def report(state: OverallState) -> dict:
        if state["status"] == "failed":
            failed = [
                task for task in state["plan"]
                if state["results"][task]["status"] == "failed"
            ]
            return {"answer": f"审核失败：{', '.join(failed)} 未取得有效结果"}

        price = state["results"]["price_check"]["data"]
        contract = state["results"]["contract_check"]["data"]
        difference = (price["order_price"] - price["quote_price"]) / price["quote_price"] * 100
        price_status = "异常" if difference > 5 else "正常"
        parts = [
            f"订单 {state['order_id']}：价格差异 {difference:.2f}%，{price_status}",
            f"合同条款 {contract['payment_term']}，风险 {contract['risk']}",
        ]
        supplier = state["results"]["supplier_check"]
        if supplier["status"] == "completed":
            parts.append(f"供应商风险 {supplier['data']['supplier_risk']}")
        else:
            parts.append("供应商风险信息不可用（部分完成，不能视为完整核验）")
        return {"answer": "；".join(parts)}

    builder = StateGraph(OverallState)
    builder.add_node("planner", planner)
    builder.add_node("worker", worker)
    builder.add_node("collect", collect)
    builder.add_node("report", report)
    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", fanout)
    builder.add_edge("worker", "collect")
    builder.add_edge("collect", "report")
    builder.add_edge("report", END)
    return builder.compile()


async def main():
    for label, kwargs in (
        ("normal", {}),
        ("transient_timeout", {"faults": {"supplier_check": "timeout_once"}}),
        ("optional_failed", {"faults": {"supplier_check": "timeout_always"}}),
    ):
        result = await build_app(**kwargs).ainvoke(
            initial_state(), config={"max_concurrency": 3}
        )
        print(label, json.dumps({
            k: result[k] for k in ("status", "answer", "peak_parallel", "trace")
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
