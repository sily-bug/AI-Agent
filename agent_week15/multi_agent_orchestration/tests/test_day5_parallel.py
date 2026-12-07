
"""Week 15 Day 5 core behavior and failure-isolation tests."""
import asyncio

from day5_parallel import build_app, initial_state


def run(*, faults=None, strict=False, max_attempts=2, max_concurrency=3, order_id="PO-1024"):
    return asyncio.run(
        build_app(faults=faults, max_attempts=max_attempts).ainvoke(
            initial_state(order_id, strict=strict),
            config={"max_concurrency": max_concurrency},
        )
    )


def test_all_workers_parallel_and_report_complete():
    state = run()
    assert state["status"] == "completed"
    assert set(state["results"]) == {"price_check", "contract_check", "supplier_check"}
    assert state["peak_parallel"] >= 2
    assert "9.09%" in state["answer"]
    assert len(state["trace"]) == 3


def test_only_transient_worker_retries():
    state = run(faults={"supplier_check": "timeout_once"})
    assert state["status"] == "completed"
    assert state["results"]["supplier_check"]["attempts"] == 2
    assert state["results"]["price_check"]["attempts"] == 1
    assert state["results"]["contract_check"]["attempts"] == 1
    assert [event["error"] for event in state["trace"] if event.get("error")] == ["timeout"]


def test_optional_worker_failure_is_partial_not_complete():
    state = run(faults={"supplier_check": "timeout_always"})
    assert state["status"] == "partial"
    assert state["results"]["supplier_check"]["status"] == "failed"
    assert state["results"]["price_check"]["status"] == "completed"
    assert "不可用" in state["answer"]


def test_required_worker_failure_is_overall_failure():
    state = run(faults={"supplier_check": "timeout_always"}, strict=True)
    assert state["status"] == "failed"
    assert "审核失败" in state["answer"]


def test_permission_failure_not_retried():
    state = run(faults={"contract_check": "permission_denied"})
    assert state["status"] == "failed"
    assert state["results"]["contract_check"]["attempts"] == 1
    assert state["results"]["price_check"]["status"] == "completed"


def test_unknown_order_does_not_fabricate_report():
    state = run(order_id="PO-9999")
    assert state["status"] == "failed"
    assert all(x["status"] == "failed" for x in state["results"].values())


def test_concurrency_limit_changes_peak_workers():
    serial = run(max_concurrency=1)
    parallel = run(max_concurrency=3)
    assert serial["peak_parallel"] == 1
    assert parallel["peak_parallel"] >= 2
    assert serial["status"] == parallel["status"] == "completed"


def test_retry_exhaustion_does_not_repeat_other_workers():
    state = run(faults={"supplier_check": "service_unavailable"}, max_attempts=2)
    assert state["status"] == "partial"
    assert state["results"]["supplier_check"]["attempts"] == 2
    assert state["results"]["price_check"]["attempts"] == 1
    assert state["results"]["contract_check"]["attempts"] == 1
