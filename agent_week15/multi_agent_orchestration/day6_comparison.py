
"""Week 15 Day 6. Fair offline comparison of single and multi Agent orchestration.

The MockModel is NOT a real LLM. Reported calls are simulated logical model calls.
No actual token usage or API costs are available in mock mode.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import operator
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, TypedDict

TASKS = ("price", "contract", "supplier")
TOOL_DELAY = {"price": 0.025, "contract": 0.035, "supplier": 0.045}
CASES = {
    "PO-1024": {
        "price": {"order": 120, "quote": 110},
        "contract": {"risk": "low"},
        "supplier": {"risk": "low"},
    },
    "PO-1025": {
        "price": {"order": 100, "quote": 100},
        "contract": {"risk": "high"},
        "supplier": {"risk": "medium"},
    },
    "PO-1026": {
        "price": {"order": 105, "quote": 100},
        "contract": {"risk": "low"},
        "supplier": {"risk": "high"},
    },
}
# Reference labels are separately declared, not inferred from model output.
EXPECTED = {
    "PO-1024": (True, "low", "low"),
    "PO-1025": (False, "high", "medium"),
    "PO-1026": (False, "low", "high"),  # exactly 5% is NOT > 5%
}


@dataclass
class MockModel:
    model_calls: int = 0
    roles: list[str] = field(default_factory=list)

    async def decide(self, role: str) -> None:
        # Simulates model request latency, not language-model inference.
        self.model_calls += 1
        self.roles.append(role)
        await asyncio.sleep(0.008)


async def tool_task(
    order_id: str,
    task: str,
    *,
    fault: str | None = None,
    max_attempts: int = 2,
    timeout_s: float = 0.06,
) -> dict[str, Any]:
    """Identical read-only tool behavior in every architecture."""
    events = []
    for attempt in range(1, max_attempts + 1):
        call_id = f"{order_id}:{task}:{attempt}"
        try:
            async def perform() -> dict[str, Any]:
                if fault == "permission_denied":
                    raise PermissionError("permission_denied")
                if fault == "timeout_always" or (fault == "timeout_once" and attempt == 1):
                    await asyncio.sleep(timeout_s + 0.02)
                else:
                    await asyncio.sleep(TOOL_DELAY[task])
                if order_id not in CASES:
                    raise LookupError("order_not_found")
                return dict(CASES[order_id][task])

            data = await asyncio.wait_for(perform(), timeout=timeout_s)
            events.append({"agent": task, "tool_call_id": call_id, "status": "ok"})
            return {"task": task, "status": "completed", "data": data, "events": events}
        except (TimeoutError, PermissionError, LookupError) as exc:
            reason = (
                "timeout" if isinstance(exc, TimeoutError) else str(exc)
            )
            events.append({
                "agent": task,
                "tool_call_id": call_id,
                "status": "failed",
                "reason": reason,
            })
            if reason == "timeout" and attempt < max_attempts:
                await asyncio.sleep(0.003 * attempt)
                continue
            return {"task": task, "status": "failed", "reason": reason, "events": events}
    raise AssertionError("unreachable")


def combine(order_id: str, outcomes: list[dict[str, Any]], *, supplier_required: bool) -> dict[str, Any]:
    """Shared verifier/aggregator for ALL comparison groups."""
    by_task = {item["task"]: item for item in outcomes}
    if set(by_task) != set(TASKS) or len(by_task) != len(outcomes):
        raise RuntimeError("duplicate_or_missing_worker_results")
    required = set(TASKS if supplier_required else ("price", "contract"))
    failed = [t for t in TASKS if by_task[t]["status"] != "completed"]
    status = (
        "failed" if any(t in required for t in failed)
        else "partial" if failed else "completed"
    )
    trace = [event for task in TASKS for event in by_task[task]["events"]]
    if status == "failed":
        return {
            "status": status, "facts": None,
            "answer": "审核失败：必需证据不完整", "trace": trace,
            "failed_tasks": failed,
        }

    price = by_task["price"]["data"]
    if price["quote"] <= 0:
        raise ValueError("invalid_reference_price")
    difference = (price["order"] - price["quote"]) / price["quote"] * 100
    facts = {
        "price_abnormal": difference > 5,
        "contract_risk": by_task["contract"]["data"]["risk"],
        "supplier_risk": (
            by_task["supplier"]["data"]["risk"] if "supplier" not in failed else None
        ),
    }
    answer = (
        f"{order_id}: 差异率 {difference:.2f}%，"
        f"价格{'异常' if facts['price_abnormal'] else '正常'}；"
        f"合同风险 {facts['contract_risk']}；"
        f"供应商风险 {facts['supplier_risk'] or '未取得（降级）'}"
    )
    return {
        "status": status, "facts": facts, "answer": answer,
        "trace": trace, "failed_tasks": failed,
    }


async def run_single(
    order_id: str,
    *,
    parallel_tools: bool,
    faults: dict[str, str] | None = None,
    supplier_required: bool = True,
) -> dict[str, Any]:
    model = MockModel()
    begin = time.perf_counter()
    await model.decide("single:plan")
    kws = {"order_id": order_id}
    if parallel_tools:
        outcomes = await asyncio.gather(*[
            tool_task(**kws, task=task, fault=(faults or {}).get(task)) for task in TASKS
        ])
    else:
        outcomes = []
        for task in TASKS:
            outcomes.append(await tool_task(**kws, task=task, fault=(faults or {}).get(task)))
    result = combine(order_id, outcomes, supplier_required=supplier_required)
    await model.decide("single:answer")
    return finish_metrics(
        result, begin, model,
        "single_parallel" if parallel_tools else "single_serial",
    )


class GraphState(TypedDict):
    order_id: str
    supplier_required: bool
    plan: list[str]
    outcomes: Annotated[list[dict[str, Any]], operator.add]
    final: dict[str, Any]


class WorkerInput(TypedDict):
    order_id: str
    task: str


def build_multi_graph(model: MockModel, faults: dict[str, str] | None = None):
    """Real LangGraph dynamic parallel worker dispatch. Requires langgraph installed."""
    from langgraph.graph import START, END, StateGraph
    from langgraph.types import Send

    async def planner(state: GraphState) -> dict:
        await model.decide("planner")
        return {"plan": list(TASKS)}

    def fanout(state: GraphState):
        return [
            Send(
                "worker",
                {
                    "order_id": state["order_id"],
                    "task": t,
                },
            )
            for t in state["plan"]
        ]
    async def worker(state: WorkerInput) -> dict:
        await model.decide("worker:" + state["task"])
        item = await tool_task(
            state["order_id"], state["task"],
            fault=(faults or {}).get(state["task"]),
        )
        return {"outcomes": [item]}

    async def reviewer(state: GraphState) -> dict:
        await model.decide("reviewer")
        result = combine(
            state["order_id"], state["outcomes"],
            supplier_required=state["supplier_required"],
        )
        return {"final": result}

    async def reporter(state: GraphState) -> dict:
        await model.decide("reporter")
        return {}  # final result was validated by the same shared verifier

    graph = StateGraph(GraphState)
    graph.add_node("planner", planner)
    graph.add_node("worker", worker)
    graph.add_node("reviewer", reviewer)
    graph.add_node("reporter", reporter)
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", fanout)
    graph.add_edge("worker", "reviewer")
    graph.add_edge("reviewer", "reporter")
    graph.add_edge("reporter", END)
    return graph.compile()


async def run_multi(
    order_id: str,
    *,
    faults: dict[str, str] | None = None,
    supplier_required: bool = True,
) -> dict[str, Any]:
    model = MockModel()
    graph = build_multi_graph(model, faults)
    begin = time.perf_counter()
    state = await graph.ainvoke(
        {
            "order_id": order_id,
            "supplier_required": supplier_required,
            "plan": [], "outcomes": [], "final": {},
        },
        config={"max_concurrency": 3},
    )
    return finish_metrics(state["final"], begin, model, "multi_parallel")


def finish_metrics(result: dict[str, Any], begin: float, model: MockModel, mode: str) -> dict[str, Any]:
    return {
        "mode": mode, **result,
        "elapsed_ms": round((time.perf_counter() - begin) * 1000, 2),
        "model_calls_mock": model.model_calls,
        "model_roles": model.roles,
        "tool_calls": len(result["trace"]),
        "input_tokens": None, "output_tokens": None, "api_cost_usd": None,
    }


def quality_score(order_id: str, run: dict[str, Any]) -> float:
    """Independent, same rubric: 1 only for all-required correct and completed."""
    if run["status"] != "completed" or run["facts"] is None:
        return 0.0
    expected = EXPECTED[order_id]
    facts = run["facts"]
    observed = (facts["price_abnormal"], facts["contract_risk"], facts["supplier_risk"])
    return float(observed == expected)


async def benchmark(repeats: int = 3) -> dict[str, Any]:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    runners = {
        "single_serial": lambda oid: run_single(oid, parallel_tools=False),
        "single_parallel": lambda oid: run_single(oid, parallel_tools=True),
        "multi_parallel": lambda oid: run_multi(oid),
    }
    summary = []
    for mode, run in runners.items():
        latencies, scores, call_counts = [], [], []
        for oid in CASES:
            for _ in range(repeats):
                output = await run(oid)
                latencies.append(output["elapsed_ms"])
                scores.append(quality_score(oid, output))
                call_counts.append(output["model_calls_mock"])
        summary.append({
            "mode": mode,
            "cases": len(CASES),
            "runs": len(latencies),
            "task_success_rate": round(sum(scores) / len(scores), 3),
            "median_latency_ms": round(statistics.median(latencies), 2),
            "mean_mock_model_calls": round(statistics.mean(call_counts), 2),
            "input_tokens": None,
            "output_tokens": None,
            "api_cost_usd": None,
        })
    return {
        "metadata": {
            "type": "offline_mock_not_real_llm",
            "repeats_per_case": repeats,
            "cases": list(CASES),
            "pricing": "not measured",
        },
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", default="day6_report.json")
    args = parser.parse_args()
    report = asyncio.run(benchmark(args.repeats))
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
