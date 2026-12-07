
import operator
import uuid

from typing import (
    Annotated,
    Literal,
    NotRequired,
)

from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState


ReliableStatus = Literal[
    "completed",
    "tool_limit",
    "invalid_tool_call",
    "tool_rejected",
    "tool_failed",
    "model_unavailable",
    "graph_limit",
    "invalid_request",
    "internal_error",
]


class ReliableState(MessagesState):
    request_id: str

    model_calls: int
    tool_rounds: int
    max_tool_rounds: int

    events: Annotated[list[str], operator.add]

    status: NotRequired[ReliableStatus]
    answer: NotRequired[str]
    error_code: NotRequired[str]


def make_reliable_input(
    question: str,
    max_tool_rounds: int = 2,
    request_id: str | None = None,
) -> ReliableState:
    return {
        "request_id": request_id or uuid.uuid4().hex,
        "messages": [
            HumanMessage(content=question),
        ],
        "model_calls": 0,
        "tool_rounds": 0,
        "max_tool_rounds": max_tool_rounds,
        "events": [],
    }
