
import operator

from typing import Annotated, NotRequired, TypedDict


class ConsultationState(TypedDict):
    # 输入字段
    request: str

    # 记录节点新增事件，使用 Reducer 合并
    events: Annotated[list[str], operator.add]

    # 运行过程中逐步生成的字段
    normalized_request: NotRequired[str]
    product_info: NotRequired[str]
    policy_info: NotRequired[str]
    answer: NotRequired[str]
