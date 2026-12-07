
from day2_supervisor import (
    build_app,
    initial_state,
)


def test_single_price_route():
    result = build_app().invoke(
        initial_state("核验采购价格")
    )

    assert result["status"] == "completed"
    assert result["required_workers"] == [
        "price_agent"
    ]
    assert [
        x["worker"] for x in result["trace"]
    ] == ["price_agent"]
    assert "9.09%" in result["answer"]


def test_contract_route():
    result = build_app().invoke(
        initial_state("审查合同")
    )

    assert result["status"] == "completed"
    assert result["required_workers"] == [
        "contract_agent"
    ]
    assert "NET30" in result["answer"]


def test_multi_worker_sequence():
    result = build_app().invoke(
        initial_state("综合采购审核")
    )

    assert result["status"] == "completed"
    assert result["decisions"] == 3
    assert [
        x["worker"] for x in result["trace"]
    ] == [
        "price_agent",
        "contract_agent",
    ]
    assert len(result["results"]) == 2


def test_unknown_intent():
    result = build_app().invoke(
        initial_state("你好")
    )

    assert result["status"] == "failed"
    assert result["error"] == "unknown_intent"
    assert result["trace"] == []


def test_failed_worker_blocks_overall_completion():
    app = build_app(
        fail_workers=("price_agent",)
    )
    result = app.invoke(
        initial_state("综合采购审核")
    )

    assert result["status"] == "failed"
    assert result["error"] == "worker_failed"

    assert [
        x["worker"] for x in result["trace"]
    ] == ["price_agent"]

    assert result["trace"][0]["status"] == "failed"


def test_supervisor_assignment_limit():
    result = build_app(
        max_assignments=1
    ).invoke(
        initial_state("综合采购审核")
    )

    assert result["status"] == "failed"
    assert result["error"] == "supervisor_limit"
    assert len(result["results"]) == 1


def test_missing_order():
    result = build_app().invoke(
        initial_state(
            "核验价格",
            "PO-9999",
        )
    )

    assert result["status"] == "failed"
    assert (
        result["results"]["price_agent"]["status"]
        == "failed"
    )


def test_supervisor_extends_plan_after_price_result():
    result = build_app().invoke(
        initial_state(
            "核验价格，异常再审合同"
        )
    )

    assert result["status"] == "completed"
    assert result["required_workers"] == [
        "price_agent",
        "contract_agent",
    ]
    assert [
        x["worker"] for x in result["trace"]
    ] == [
        "price_agent",
        "contract_agent",
    ]
