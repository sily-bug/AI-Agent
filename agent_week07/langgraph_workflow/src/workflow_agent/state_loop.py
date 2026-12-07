
import operator

from typing import Annotated, Literal, NotRequired, TypedDict


Decision = Literal["retry", "success", "exhausted"]


class LoopState(TypedDict):
    # 用户输入
    request: str

    # 模拟查询工具每一次的响应
    mock_results: list[str | None]

    # 业务执行次数限制
    max_attempts: int
    attempts: int

    # 累积执行事件
    events: Annotated[list[str], operator.add]

    # 运行过程中产生的状态
    last_result: NotRequired[str | None]
    status: NotRequired[Decision]
    final_answer: NotRequired[str]


def make_initial_state(
    mock_results: list[str | None],
    max_attempts: int = 3,
    request: str = "查询商品售后政策",
) -> LoopState:
    return {
        "request": request,
        "mock_results": mock_results,
        "max_attempts": max_attempts,
        "attempts": 0,
        "events": [],
    }
