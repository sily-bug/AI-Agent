
from .state import WorkflowState


def normalize_request(state: WorkflowState) -> dict:
    """节点一：规范化用户请求。"""

    raw = state["request"]

    if not isinstance(raw, str):
        raise TypeError("request 必须是字符串")

    normalized = " ".join(raw.split())

    if not normalized:
        raise ValueError("request 不能为空")

    return {
        "normalized_request": normalized,
        "visited": [
            *state.get("visited", []),
            "normalize_request",
        ],
    }


def generate_answer(state: WorkflowState) -> dict:
    """节点二：根据规范化请求生成回复。"""

    request = state["normalized_request"]

    answer = f"已收到咨询：{request}"

    return {
        "answer": answer,
        "visited": [
            *state.get("visited", []),
            "generate_answer",
        ],
    }
