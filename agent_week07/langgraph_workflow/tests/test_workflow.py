
import pytest

from workflow_agent.graph import create_graph
from workflow_agent.nodes import normalize_request


def test_normal_workflow():
    graph = create_graph()

    result = graph.invoke({
        "request": "查询订单"
    })

    assert result["normalized_request"] == "查询订单"
    assert result["answer"] == "已收到咨询：查询订单"
    assert result["visited"] == [
        "normalize_request",
        "generate_answer",
    ]


def test_request_normalization():
    graph = create_graph()

    result = graph.invoke({
        "request": "  如何   查询   订单？  "
    })

    assert result["normalized_request"] == "如何 查询 订单？"


def test_empty_request_rejected():
    graph = create_graph()

    with pytest.raises(ValueError, match="不能为空"):
        graph.invoke({"request": "   "})


def test_invalid_request_type():
    graph = create_graph()

    with pytest.raises(TypeError, match="必须是字符串"):
        graph.invoke({"request": 123})


def test_separate_invocations():
    graph = create_graph()

    first = graph.invoke({"request": "订单 A"})
    second = graph.invoke({"request": "订单 B"})

    assert first["answer"] == "已收到咨询：订单 A"
    assert second["answer"] == "已收到咨询：订单 B"

    assert first["visited"] == second["visited"] == [
        "normalize_request",
        "generate_answer",
    ]


def test_partial_state_update():
    update = normalize_request({
        "request": "  查询 订单  "
    })

    assert update["normalized_request"] == "查询 订单"
    assert "request" not in update


def test_graph_visualization():
    graph = create_graph()

    mermaid = graph.get_graph().draw_mermaid()

    assert "normalize_request" in mermaid
    assert "generate_answer" in mermaid
    assert "__start__" in mermaid
    assert "__end__" in mermaid
