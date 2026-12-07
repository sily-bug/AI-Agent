
from collections import Counter
from typing import TypedDict

import pytest

from langgraph.errors import InvalidUpdateError
from langgraph.graph import StateGraph, START, END

from workflow_agent.graph_reducer import (
    create_reducer_graph,
)
from workflow_agent.nodes_reducer import (
    normalize_request,
)


def initial_state(request="查询商品"):
    return {
        "request": request,
        "events": [],
    }


# 1. 验证完整工作流
def test_complete_workflow():
    graph = create_reducer_graph()
    result = graph.invoke(initial_state())

    assert "商品信息" in result["answer"]
    assert "售后政策" in result["answer"]


# 2. 验证输入规范化
def test_normalization():
    graph = create_reducer_graph()

    result = graph.invoke(
        initial_state("  查询   商品  ")
    )

    assert result["normalized_request"] == "查询 商品"


# 3. 验证 Reducer 合并全部事件
def test_reducer_merges_events():
    graph = create_reducer_graph()
    result = graph.invoke(initial_state())

    expected = [
        "normalize_request",
        "lookup_product",
        "lookup_policy",
        "generate_answer",
    ]

    assert Counter(result["events"]) == Counter(expected)


# 4. 验证普通字段保留独立结果
def test_separate_state_fields():
    graph = create_reducer_graph()
    result = graph.invoke(initial_state())

    assert "product_info" in result
    assert "policy_info" in result
    assert "answer" in result


# 5. 验证局部更新不会修改输入对象
def test_node_returns_delta():
    state = initial_state("  查询   商品  ")

    update = normalize_request(state)

    assert update["events"] == ["normalize_request"]
    assert update["normalized_request"] == "查询 商品"

    assert state["events"] == []
    assert state["request"] == "  查询   商品  "


# 6. 验证重复运行不会自动继承上次状态
def test_independent_runs():
    graph = create_reducer_graph()

    first = graph.invoke(initial_state("商品 A"))
    second = graph.invoke(initial_state("商品 B"))

    assert "商品 A" in first["answer"]
    assert "商品 B" in second["answer"]

    assert len(first["events"]) == 4
    assert len(second["events"]) == 4


# 7. 验证无效输入处理
def test_empty_request():
    graph = create_reducer_graph()

    with pytest.raises(ValueError, match="不能为空"):
        graph.invoke(initial_state("   "))


# 8. 验证 Stream 提供节点更新
def test_stream_updates():
    graph = create_reducer_graph()

    updates = list(
        graph.stream(
            initial_state(),
            stream_mode="updates",
        )
    )

    executed_nodes = {
        name
        for chunk in updates
        for name in chunk.keys()
    }

    assert executed_nodes == {
        "normalize_request",
        "lookup_product",
        "lookup_policy",
        "generate_answer",
    }


# 9. 验证没有 Reducer 时的串行覆盖
def test_default_overwrite():
    class SimpleState(TypedDict):
        values: list[str]

    def first(state):
        return {"values": ["first"]}

    def second(state):
        return {"values": ["second"]}

    builder = StateGraph(SimpleState)

    builder.add_node("first", first)
    builder.add_node("second", second)

    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)

    graph = builder.compile()

    result = graph.invoke({"values": []})

    assert result["values"] == ["second"]


# 10. 验证并行写入同一普通字段会发生冲突
def test_concurrent_update_without_reducer():
    class ConflictState(TypedDict):
        events: list[str]

    def left(state):
        return {"events": ["left"]}

    def right(state):
        return {"events": ["right"]}

    builder = StateGraph(ConflictState)

    builder.add_node("left", left)
    builder.add_node("right", right)

    builder.add_edge(START, "left")
    builder.add_edge(START, "right")

    builder.add_edge("left", END)
    builder.add_edge("right", END)

    graph = builder.compile()

    with pytest.raises(InvalidUpdateError):
        graph.invoke({"events": []})
