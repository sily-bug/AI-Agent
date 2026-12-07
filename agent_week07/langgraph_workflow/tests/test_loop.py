
import pytest

from langgraph.errors import GraphRecursionError

from workflow_agent.graph_loop import create_loop_graph
from workflow_agent.state_loop import make_initial_state


def run_case(
    results,
    max_attempts=3,
    mode="command",
    request="查询售后政策",
):
    graph = create_loop_graph(mode)

    state = make_initial_state(
        mock_results=results,
        max_attempts=max_attempts,
        request=request,
    )

    return graph.invoke(
        state,
        config={"recursion_limit": 30},
    )


# ============================================================
# 1. 首次成功，不能继续查询
# ============================================================

def test_success_on_first_attempt():
    result = run_case(["OK:查询成功"])

    assert result["status"] == "success"
    assert result["attempts"] == 1
    assert result["final_answer"] == "查询成功"
    assert result["events"].count("lookup:1") == 1
    assert "lookup:2" not in result["events"]


# ============================================================
# 2. 第一次不完整，第二次成功
# ============================================================

def test_retry_then_success():
    result = run_case([
        "PENDING",
        "OK:获得完整资料",
    ])

    assert result["status"] == "success"
    assert result["attempts"] == 2
    assert result["final_answer"] == "获得完整资料"

    assert "evaluate:retry" in result["events"]
    assert "lookup:2" in result["events"]


# ============================================================
# 3. 达到上限，进入业务失败出口
# ============================================================

def test_exhausted_after_max_attempts():
    result = run_case([
        None,
        "PENDING",
        None,
    ])

    assert result["status"] == "exhausted"
    assert result["attempts"] == 3
    assert "查询失败" in result["final_answer"]
    assert "finish_failure" in result["events"]
    assert "lookup:4" not in result["events"]


# ============================================================
# 4. 最后一次成功，应优先判定成功
# ============================================================

def test_success_on_final_attempt():
    result = run_case([
        None,
        None,
        "OK:第三次成功",
    ])

    assert result["attempts"] == 3
    assert result["status"] == "success"
    assert result["final_answer"] == "第三次成功"
    assert "finish_failure" not in result["events"]


# ============================================================
# 5. 模拟数据耗尽仍能正常终止
# ============================================================

def test_no_available_results():
    result = run_case(
        results=[],
        max_attempts=2,
    )

    assert result["attempts"] == 2
    assert result["status"] == "exhausted"


# ============================================================
# 6. 空请求被拒绝
# ============================================================

def test_invalid_request():
    with pytest.raises(ValueError, match="request"):
        run_case(
            ["OK:正常"],
            request="   ",
        )


# ============================================================
# 7. 非法业务重试次数被拒绝
# ============================================================

def test_invalid_max_attempts():
    with pytest.raises(ValueError, match="max_attempts"):
        run_case(
            ["OK:正常"],
            max_attempts=0,
        )


# ============================================================
# 8. 非法模拟查询结果被拒绝
# ============================================================

def test_invalid_mock_result():
    with pytest.raises(TypeError, match="模拟结果"):
        run_case(
            ["PENDING", 123],
        )


# ============================================================
# 9. Command 与条件边结果应一致
# ============================================================

def test_command_and_edges_equivalence():
    cases = [
        ["OK:首次成功"],
        ["PENDING", "OK:第二次成功"],
        [None, None, None],
    ]

    for responses in cases:
        command_result = run_case(
            responses,
            mode="command",
        )

        edges_result = run_case(
            responses,
            mode="edges",
        )

        assert (
            command_result["status"]
            == edges_result["status"]
        )

        assert (
            command_result["attempts"]
            == edges_result["attempts"]
        )

        assert (
            command_result["final_answer"]
            == edges_result["final_answer"]
        )


# ============================================================
# 10. Stream 能够看到重复执行的节点
# ============================================================

def test_stream_loop_trace():
    graph = create_loop_graph("command")

    initial = make_initial_state([
        "PENDING",
        "OK:资料齐全",
    ])

    updates = list(
        graph.stream(
            initial,
            config={"recursion_limit": 30},
            stream_mode="updates",
        )
    )

    executed = [
        node
        for chunk in updates
        for node in chunk.keys()
    ]

    assert executed == [
        "validate_input",
        "lookup",
        "evaluate",
        "lookup",
        "evaluate",
        "finish_success",
    ]


# ============================================================
# 11. 验证 LangGraph 框架级步数保护
# ============================================================

def test_recursion_limit_guard():
    graph = create_loop_graph("command")

    initial = make_initial_state(
        mock_results=[],
        max_attempts=10,
    )

    with pytest.raises(GraphRecursionError):
        graph.invoke(
            initial,
            config={"recursion_limit": 3},
        )


# ============================================================
# 12. 多次独立运行不能继承前一次计数
# ============================================================

def test_independent_invocations():
    graph = create_loop_graph("command")

    first = graph.invoke(
        make_initial_state([
            "PENDING",
            "OK:第一次任务",
        ]),
        config={"recursion_limit": 30},
    )

    second = graph.invoke(
        make_initial_state([
            "OK:第二次任务",
        ]),
        config={"recursion_limit": 30},
    )

    assert first["attempts"] == 2
    assert second["attempts"] == 1

    assert first["final_answer"] == "第一次任务"
    assert second["final_answer"] == "第二次任务"

    assert len(first["events"]) > len(second["events"])
