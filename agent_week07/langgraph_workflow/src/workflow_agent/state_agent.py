
import operator

from typing import Annotated, Literal, NotRequired, TypedDict

from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState


AgentStatus = Literal[
    "completed",
    "tool_limit",
    "invalid_tool_call",
]


class ToolAgentState(MessagesState):
    # 一轮 = 模型一次回复中提出的一组工具调用
    tool_rounds: int
    max_tool_rounds: int

    # 模型调用计数
    model_calls: int

    # 执行轨迹
    events: Annotated[list[str], operator.add]

    # 最终结果
    answer: NotRequired[str]
    status: NotRequired[AgentStatus]


def make_agent_input(
    question: str,
    max_tool_rounds: int = 2,
) -> ToolAgentState:
    return {
        "messages": [HumanMessage(content=question)],
        "tool_rounds": 0,
        "max_tool_rounds": max_tool_rounds,
        "model_calls": 0,
        "events": [],
    }
