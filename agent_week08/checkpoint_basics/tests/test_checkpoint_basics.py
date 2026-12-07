
import pytest

from langgraph.checkpoint.memory import InMemorySaver

from checkpoint_basics import (
    build_graph,
    make_initial_state,
)


def get_config(thread_id):
    return {
        "configurable": {
            "thread_id": thread_id
        }
    }


# 1. 正常执行后状态正确保存
def test_checkpoint_saved():
    graph = build_graph(InMemorySaver())
    config = get_config("task-001")

    result = graph.invoke(
        make_initial_state("A1001", "北京"),
        config,
        durability="sync",
    )

    snapshot = graph.get_state(config)

    assert result["status"] == "review_pending"
    assert snapshot.values["order_id"] == "A1001"
    assert snapshot.next == ()
    assert len(snapshot.values["events"]) == 2


# 2. 同一个 thread_id 能保持状态连续性
def test_same_thread_retains_history():
    graph = build_graph(InMemorySaver())
    config = get_config("task-002")

    graph.invoke(
        make_initial_state("A1001", "北京"),
        config,
        durability="sync",
    )

    result = graph.invoke(
        make_initial_state("A1001", "上海"),
        config,
        durability="sync",
    )

    assert result["new_address"] == "上海"
    assert len(result["events"]) == 4


# 3. 不同 thread_id 状态相互隔离
def test_different_threads_are_isolated():
    graph = build_graph(InMemorySaver())

    config_a = get_config("task-A")
    config_b = get_config("task-B")

    graph.invoke(
        make_initial_state("A1001", "北京"),
        config_a,
        durability="sync",
    )

    graph.invoke(
        make_initial_state("B2002", "上海"),
        config_b,
        durability="sync",
    )

    state_a = graph.get_state(config_a).values
    state_b = graph.get_state(config_b).values

    assert state_a["order_id"] == "A1001"
    assert state_b["order_id"] == "B2002"
    assert len(state_a["events"]) == 2
    assert len(state_b["events"]) == 2


# 4. 失败后可从最近检查点恢复
def test_resume_after_failure():
    calls = {
        "create_draft": 0,
        "prepare_review": 0,
    }

    graph = build_graph(
        InMemorySaver(),
        fail_review_once=True,
        calls=calls,
    )

    config = get_config("task-failure")

    with pytest.raises(
        RuntimeError,
        match="simulated_review_failure",
    ):
        graph.invoke(
            make_initial_state("A1001", "北京"),
            config,
            durability="sync",
        )

    snapshot = graph.get_state(config)

    assert snapshot.values["status"] == "drafted"
    assert snapshot.next == ("prepare_review",)

    result = graph.invoke(
        None,
        config,
        durability="sync",
    )

    assert result["status"] == "review_pending"
    assert calls["create_draft"] == 1
    assert calls["prepare_review"] == 2


# 5. 已完成的任务继续调用不会重复执行节点
def test_completed_thread_resume_is_noop():
    calls = {
        "create_draft": 0,
        "prepare_review": 0,
    }

    graph = build_graph(
        InMemorySaver(),
        calls=calls,
    )

    config = get_config("task-completed")

    graph.invoke(
        make_initial_state("A1001", "北京"),
        config,
        durability="sync",
    )

    before = calls.copy()

    result = graph.invoke(
        None,
        config,
        durability="sync",
    )

    assert result["status"] == "review_pending"
    assert calls == before


# 6. 使用新的内存 Checkpointer 无法恢复旧状态
def test_new_memory_saver_has_no_history():
    config = get_config("task-memory")

    first_graph = build_graph(InMemorySaver())

    first_graph.invoke(
        make_initial_state("A1001", "北京"),
        config,
        durability="sync",
    )

    second_graph = build_graph(InMemorySaver())

    assert list(
        second_graph.get_state_history(config)
    ) == []


# 7. 重新编译图但复用同一 Checkpointer 可读取状态
def test_recompile_with_same_saver():
    saver = InMemorySaver()
    config = get_config("task-recompile")

    first_graph = build_graph(saver)

    first_graph.invoke(
        make_initial_state("A1001", "北京"),
        config,
        durability="sync",
    )

    second_graph = build_graph(saver)

    snapshot = second_graph.get_state(config)

    assert snapshot.values["order_id"] == "A1001"
    assert snapshot.values["status"] == "review_pending"


# 8. Checkpoint 历史包含中间执行状态
def test_checkpoint_history():
    graph = build_graph(InMemorySaver())
    config = get_config("task-history")

    graph.invoke(
        make_initial_state("A1001", "北京"),
        config,
        durability="sync",
    )

    history = list(
        graph.get_state_history(config)
    )

    assert len(history) >= 3

    before_review = next(
        item for item in history
        if item.next == ("prepare_review",)
    )

    assert before_review.values["status"] == "drafted"
    assert history[0].next == ()
