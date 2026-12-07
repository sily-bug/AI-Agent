
from day3_collaboration import (
    build_agent_as_tool_graph,
    build_handoff_graph,
    initial_state,
)


def test_agent_as_tool_returns_control_to_manager():
    result = build_agent_as_tool_graph().invoke(
        initial_state("综合采购审核")
    )

    assert result["status"] == "completed"
    assert result["active_agent"] == "manager"

    assert set(result["results"]) == {
        "price_agent",
        "contract_agent",
    }

    tool_calls = [
        x["agent"]
        for x in result["trace"]
        if x.get("type") == "agent_as_tool"
    ]

    assert tool_calls == [
        "price_agent",
        "contract_agent",
    ]

    assert "9.09%" in result["answer"]
    assert "NET30" in result["answer"]


def test_agent_as_tool_only_price():
    result = build_agent_as_tool_graph().invoke(
        initial_state(
            "价格核验",
            user_id="buyer",
        )
    )

    assert result["status"] == "completed"
    assert list(result["results"]) == [
        "price_agent"
    ]


def test_manager_denies_contract_delegation_before_any_tool():
    result = build_agent_as_tool_graph().invoke(
        initial_state(
            "综合采购审核",
            user_id="buyer",
        )
    )

    assert result["status"] == "failed"
    assert result["error"] == "agent_not_allowed"
    assert result["trace"] == []


def test_manager_denies_order_access():
    result = build_agent_as_tool_graph().invoke(
        initial_state(
            "价格核验",
            order_id="PO-9999",
        )
    )

    assert result["error"] == "order_access_denied"
    assert result["trace"] == []


def test_subagent_failure_is_not_silently_successful():
    app = build_agent_as_tool_graph(
        fail_agents=("price_agent",)
    )

    result = app.invoke(
        initial_state("综合采购审核")
    )

    assert result["status"] == "failed"
    assert result["error"] == "price_agent_failed"


def test_handoff_specialist_owns_final_answer():
    result = build_handoff_graph().invoke(
        initial_state("合同条款审核")
    )

    assert result["status"] == "completed"
    assert result["active_agent"] == "contract_agent"
    assert result["hops"] == 1

    assert result["trace"][0] == {
        "type": "handoff",
        "from": "triage",
        "to": "contract_agent",
    }

    assert "NET30" in result["answer"]


def test_handoff_price_to_specialist():
    result = build_handoff_graph().invoke(
        initial_state("价格核验")
    )

    assert result["active_agent"] == "price_agent"
    assert result["status"] == "completed"


def test_handoff_does_not_discard_multidomain_task():
    result = build_handoff_graph().invoke(
        initial_state("综合采购审核")
    )

    assert result["status"] == "failed"

    assert result["error"] == (
        "handoff_requires_one_specialist"
    )

    assert result["trace"] == []


def test_handoff_checks_authorization_before_transfer():
    result = build_handoff_graph().invoke(
        initial_state(
            "合同审核",
            user_id="buyer",
        )
    )

    assert result["status"] == "failed"
    assert result["error"] == "agent_not_allowed"
    assert result["hops"] == 0
    assert result["trace"] == []


def test_handoff_worker_failure_is_reported():
    app = build_handoff_graph(
        fail_agents=("contract_agent",)
    )

    result = app.invoke(
        initial_state("合同审核")
    )

    assert result["status"] == "failed"
    assert result["error"] == "contract_agent_failed"

    assert result["active_agent"] == "contract_agent"
