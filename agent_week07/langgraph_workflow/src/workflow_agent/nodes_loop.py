
from typing import Literal

from langgraph.types import Command

from .state_loop import Decision, LoopState


# ============================================================
# 1. 校验输入
# ============================================================

def validate_input(state: LoopState) -> dict:
    request = state["request"]
    max_attempts = state["max_attempts"]
    attempts = state["attempts"]
    mock_results = state["mock_results"]

    if not isinstance(request, str) or not request.strip():
        raise ValueError("request 必须是非空字符串")

    if (
        type(max_attempts) is not int
        or max_attempts <= 0
    ):
        raise ValueError("max_attempts 必须是正整数")

    if type(attempts) is not int or attempts != 0:
        raise ValueError("初始 attempts 必须为 0")

    if not isinstance(mock_results, list):
        raise TypeError("mock_results 必须是列表")

    if not all(
        item is None or isinstance(item, str)
        for item in mock_results
    ):
        raise TypeError("模拟结果必须是字符串或 None")

    return {
        "request": request.strip(),
        "events": ["validate_input"],
    }


# ============================================================
# 2. 执行一次模拟查询
# ============================================================

def lookup(state: LoopState) -> dict:
    attempt_no = state["attempts"] + 1

    results = state["mock_results"]
    index = attempt_no - 1

    # 当模拟数据耗尽时，视为没有获得结果
    value = (
        results[index]
        if index < len(results)
        else None
    )

    return {
        "attempts": attempt_no,
        "last_result": value,
        "events": [f"lookup:{attempt_no}"],
    }


# ============================================================
# 3. 纯业务决策函数
# ============================================================

def decide_next(state: LoopState) -> Decision:
    result = state.get("last_result")
    attempts = state["attempts"]
    max_attempts = state["max_attempts"]

    # 成功优先：即使最后一次达到次数上限，
    # 只要结果有效，也应该判定为成功。
    if (
        isinstance(result, str)
        and result.startswith("OK:")
        and result[3:].strip()
    ):
        return "success"

    # 没有成功，检查是否达到业务上限
    if attempts >= max_attempts:
        return "exhausted"

    return "retry"


# ============================================================
# 4A. Command 版本：更新状态并直接路由
# ============================================================

def evaluate_command(
    state: LoopState,
) -> Command[
    Literal["lookup", "finish_success", "finish_failure"]
]:
    decision = decide_next(state)

    if decision == "retry":
        next_node = "lookup"
    elif decision == "success":
        next_node = "finish_success"
    else:
        next_node = "finish_failure"

    return Command(
        update={
            "status": decision,
            "events": [f"evaluate:{decision}"],
        },
        goto=next_node,
    )


# ============================================================
# 4B. 条件边版本：只更新状态
# ============================================================

def evaluate_edges(state: LoopState) -> dict:
    decision = decide_next(state)

    return {
        "status": decision,
        "events": [f"evaluate:{decision}"],
    }


def route_after_evaluate(state: LoopState) -> str:
    decision = state["status"]

    mapping = {
        "retry": "lookup",
        "success": "finish_success",
        "exhausted": "finish_failure",
    }

    if decision not in mapping:
        raise ValueError(f"未知决策: {decision}")

    return mapping[decision]


# ============================================================
# 5. 成功出口
# ============================================================

def finish_success(state: LoopState) -> dict:
    result = state["last_result"]

    return {
        "final_answer": result[3:].strip(),
        "events": ["finish_success"],
    }


# ============================================================
# 6. 失败出口
# ============================================================

def finish_failure(state: LoopState) -> dict:
    attempts = state["attempts"]

    return {
        "final_answer": (
            f"查询失败：已尝试 {attempts} 次，"
            "仍未获得完整资料。"
        ),
        "events": ["finish_failure"],
    }
