
import operator

from typing import (
    Annotated,
    Literal,
    NotRequired,
    TypedDict,
)


Intent = Literal[
    "product",
    "order",
    "general",
    "unsupported",
]


class RoutingState(TypedDict):
    # 外部输入
    request: str

    # 追加型执行记录
    events: Annotated[list[str], operator.add]

    # 各个节点产生的中间状态
    normalized_request: NotRequired[str]
    intent: NotRequired[Intent]
    reason: NotRequired[str]
    tool_result: NotRequired[str]
    answer: NotRequired[str]
