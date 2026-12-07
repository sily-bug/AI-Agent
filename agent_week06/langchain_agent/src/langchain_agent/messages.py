
from collections.abc import Sequence

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)


SYSTEM_PROMPT = (
    "你是一个研发助手。"
    "只回答你能够确定的信息。"
    "没有工具或外部资料时，不要编造真实工单状态。"
)


def build_messages(
    question: str,
    history: Sequence[BaseMessage] | None = None,
) -> list[BaseMessage]:

    if not isinstance(question, str) or not question.strip():
        raise ValueError("question 不能为空")

    return [
        SystemMessage(content=SYSTEM_PROMPT),
        *(history if history is not None else []),
        HumanMessage(content=question),
    ]


def append_successful_turn(
    history: list[BaseMessage],
    question: str,
    response: AIMessage,
) -> None:

    # 只有模型调用成功后才更新历史。
    history.extend([
        HumanMessage(content=question),
        response,
    ])
