
from day4_workflow import (
    build_app,
    initial_state,
)


def test_integrated_success():
    state = build_app().invoke(
        initial_state("综合采购审核")
    )

    assert state["status"] == "completed"
    assert state["review_rounds"] == 1

    assert state["attempts"] == {
        "price_check": 1,
        "contract_check": 1,
        "reconcile": 1,
    }

    assert "9.09%" in state["answer"]
    assert "NET30" in state["answer"]

    assert (
        state["review"]["decision"]
        == "approved"
    )

    executed = [
        item["task"]
        for item in state["trace"]
        if item["node"] == "executor"
    ]

    assert executed == [
        "price_check",
        "contract_check",
        "reconcile",
    ]


def test_price_only():
    state = build_app().invoke(
        initial_state("核验价格")
    )

    assert state["status"] == "completed"

    assert [
        task["task_id"]
        for task in state["plan"]
    ] == ["price_check"]

    assert "合同" not in state["answer"]


def test_contract_only():
    state = build_app().invoke(
        initial_state("审核合同")
    )

    assert state["status"] == "completed"

    assert list(state["results"]) == [
        "contract_check"
    ]


def test_unknown_intent():
    state = build_app().invoke(
        initial_state("你好")
    )

    assert state["status"] == "failed"
    assert state["error"] == "unknown_intent"
    assert state["review_rounds"] == 0


def test_missing_order():
    state = build_app().invoke(
        initial_state(
            "核验价格",
            "PO-9999",
        )
    )

    assert state["status"] == "failed"
    assert state["error"] == "price_check_failed"
    assert state["review_rounds"] == 0


def test_targeted_repair_retains_contract():
    state = build_app(
        bad_price_once=True
    ).invoke(
        initial_state("综合采购审核")
    )

    assert state["status"] == "completed"
    assert state["review_rounds"] == 2

    assert state["attempts"] == {
        "price_check": 2,
        "contract_check": 1,
        "reconcile": 2,
    }

    assert any(
        item.get("invalidated")
        == ["price_check", "reconcile"]
        for item in state["trace"]
    )

    assert "9.09%" in state["answer"]


def test_reviewer_limit():
    state = build_app(
        always_bad_price=True
    ).invoke(
        initial_state("综合采购审核")
    )

    assert state["status"] == "failed"
    assert state["review_rounds"] == 2
    assert state["error"] == "review_limit"

    assert (
        state["attempts"]["contract_check"]
        == 1
    )


def test_task_attempt_limit():
    state = build_app(
        bad_price_once=True,
        max_task_attempts=1,
    ).invoke(
        initial_state("综合采购审核")
    )

    assert state["status"] == "failed"
    assert state["error"] == "task_attempt_limit"


def test_invalid_limits():
    import pytest

    with pytest.raises(ValueError):
        build_app(max_task_attempts=0)

    with pytest.raises(ValueError):
        build_app(max_reviews=0)
