
from typing import NotRequired, TypedDict


class WorkflowState(TypedDict):
    # 外部调用者提供
    request: str

    # 由工作流节点生成
    normalized_request: NotRequired[str]
    answer: NotRequired[str]

    # 教学用执行轨迹
    visited: NotRequired[list[str]]
