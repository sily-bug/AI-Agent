
"""Day 6 reproducible tests. Multi-Agent tests run when langgraph is installed."""
import asyncio
import pytest

from day6_comparison import (
    CASES, combine, run_single, run_multi, benchmark, quality_score,
)


def run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize("order_id", list(CASES))
def test_single_modes_have_same_evidence_and_quality(order_id):
    serial = run(run_single(order_id, parallel_tools=False))
    parallel = run(run_single(order_id, parallel_tools=True))
    assert serial["status"] == parallel["status"] == "completed"
    assert serial["facts"] == parallel["facts"]
    assert quality_score(order_id, serial) == quality_score(order_id, parallel) == 1.0
    assert serial["model_calls_mock"] == parallel["model_calls_mock"] == 2
    assert serial["tool_calls"] == parallel["tool_calls"] == 3


def test_single_parallel_has_less_waiting_than_serial():
    serial = run(run_single("PO-1024", parallel_tools=False))
    parallel = run(run_single("PO-1024", parallel_tools=True))
    assert parallel["elapsed_ms"] < serial["elapsed_ms"]


def test_timeout_once_only_retries_one_tool():
    output = run(run_single(
        "PO-1024", parallel_tools=True, faults={"supplier": "timeout_once"}
    ))
    assert output["status"] == "completed"
    assert output["tool_calls"] == 4
    assert [x["tool_call_id"] for x in output["trace"] if x["status"] == "failed"] == [
        "PO-1024:supplier:1"
    ]


def test_optional_supplier_failure_is_partial():
    output = run(run_single(
        "PO-1024", parallel_tools=True,
        faults={"supplier": "timeout_always"}, supplier_required=False,
    ))
    assert output["status"] == "partial"
    assert output["facts"]["supplier_risk"] is None
    assert "未取得" in output["answer"]
    assert output["failed_tasks"] == ["supplier"]
    assert quality_score("PO-1024", output) == 0.0  # strict full-quality score


def test_required_supplier_failure_is_failure():
    output = run(run_single(
        "PO-1024", parallel_tools=True,
        faults={"supplier": "timeout_always"}, supplier_required=True,
    ))
    assert output["status"] == "failed"
    assert output["facts"] is None
    assert output["failed_tasks"] == ["supplier"]


def test_permission_error_not_retried_and_traceable():
    output = run(run_single(
        "PO-1024", parallel_tools=True, faults={"contract": "permission_denied"}
    ))
    assert output["status"] == "failed"
    assert [x["tool_call_id"] for x in output["trace"] if x["agent"] == "contract"] == [
        "PO-1024:contract:1"
    ]


def test_unknown_order_reports_failure_not_fabrication():
    output = run(run_single("PO-9999", parallel_tools=True))
    assert output["status"] == "failed"
    assert output["facts"] is None


def test_independent_quality_evaluator_detects_wrong_facts():
    output = run(run_single("PO-1024", parallel_tools=True))
    output["facts"]["price_abnormal"] = False
    assert quality_score("PO-1024", output) == 0.0


def test_reducer_aggregation_rejects_duplicate_task():
    repeated = [
        {"task": "price", "status": "completed", "data": {}, "events": []},
        {"task": "price", "status": "completed", "data": {}, "events": []},
        {"task": "supplier", "status": "completed", "data": {}, "events": []},
    ]
    with pytest.raises(RuntimeError, match="duplicate_or_missing"):
        combine("PO-1024", repeated, supplier_required=True)


def test_mock_usage_never_claims_actual_token_cost():
    output = run(run_single("PO-1024", parallel_tools=True))
    assert output["input_tokens"] is None
    assert output["output_tokens"] is None
    assert output["api_cost_usd"] is None


def test_multi_graph_roles_and_results():
    pytest.importorskip("langgraph")
    output = run(run_multi("PO-1024"))
    assert output["status"] == "completed"
    assert quality_score("PO-1024", output) == 1.0
    assert output["model_calls_mock"] == 6
    assert output["tool_calls"] == 3
    assert set(output["model_roles"]) == {
        "planner", "worker:price", "worker:contract", "worker:supplier",
        "reviewer", "reporter",
    }


def test_multi_tool_failure_points_to_agent_and_call():
    pytest.importorskip("langgraph")
    output = run(run_multi("PO-1024", faults={"supplier": "timeout_always"}))
    assert output["status"] == "failed"
    assert output["failed_tasks"] == ["supplier"]
    assert [x["tool_call_id"] for x in output["trace"] if x["status"] == "failed"] == [
        "PO-1024:supplier:1", "PO-1024:supplier:2",
    ]


def test_benchmark_comparison_three_modes():
    pytest.importorskip("langgraph")
    report = run(benchmark(repeats=1))
    assert [x["mode"] for x in report["summary"]] == [
        "single_serial", "single_parallel", "multi_parallel"
    ]
    assert [x["task_success_rate"] for x in report["summary"]] == [1.0] * 3
    assert report["summary"][0]["mean_mock_model_calls"] == 2.0
    assert report["summary"][2]["mean_mock_model_calls"] == 6.0
