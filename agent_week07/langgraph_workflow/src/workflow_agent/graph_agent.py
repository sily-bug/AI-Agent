
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from .state_agent import ToolAgentState
from .tools_agent import AGENT_TOOLS
from .llm_agent import SYSTEM_PROMPT


def validate_request(state: ToolAgentState) -> dict:
    """校验本次请求的基础参数。"""

    messages = state["messages"]

    if (
        not messages
        or not isinstance(messages[-1], HumanMessage)
        or not isinstance(messages[-1].content, str)
        or not messages[-1].content.strip()
    ):
        raise ValueError("必须提供非空用户消息")

    budget = state["max_tool_rounds"]

    if type(budget) is not int or budget <= 0:
        raise ValueError("max_tool_rounds 必须是正整数")

    if (
        state["tool_rounds"] != 0
        or state["model_calls"] != 0
    ):
        raise ValueError("本次执行计数必须从 0 开始")

    return {
        "events": ["validate_request"],
    }


def route_after_model(state: ToolAgentState) -> str:
    """根据模型消息决定下一个节点。"""

    last = state["messages"][-1]

    if not isinstance(last, AIMessage):
        raise TypeError("最后一条模型消息不是 AIMessage")

    # 模型输出了无法解析的工具调用
    if last.invalid_tool_calls:
        return "invalid"

    # 模型提出工具调用请求
    if last.tool_calls:
        if state["tool_rounds"] >= state["max_tool_rounds"]:
            return "limit"

        return "tools"

    # 没有工具调用，视为最终回复
    return "finish"


def finish_answer(state: ToolAgentState) -> dict:
    """提取模型最终回复。"""

    last = state["messages"][-1]
    content = last.content

    if not isinstance(content, str) or not content.strip():
        answer = "模型未返回有效的文本回复"
    else:
        answer = content

    return {
        "answer": answer,
        "status": "completed",
        "events": ["finish_answer"],
    }


def finish_invalid(state: ToolAgentState) -> dict:
    """终止无法正确解析的工具调用。"""

    return {
        "answer": "模型产生了无法正确解析的工具调用参数。",
        "status": "invalid_tool_call",
        "events": ["finish_invalid"],
    }


def finish_tool_limit(state: ToolAgentState) -> dict:
    """超过工具执行轮次预算时终止。"""

    last = state["messages"][-1]

    # 为本轮未执行的工具请求补充明确的拒绝结果。
    # 这样消息中不会把未执行的工具误认为已完成。
    rejected_messages = []

    for call in last.tool_calls:
        rejected_messages.append(
            ToolMessage(
                content="未执行：已达到工具调用轮次上限",
                tool_call_id=call["id"],
                name=call["name"],
            )
        )

    return {
        "messages": rejected_messages,
        "answer": "任务已达到允许的工具调用轮次上限，未继续执行。",
        "status": "tool_limit",
        "events": ["finish_tool_limit"],
    }


def create_agent_graph(model):
    """使用注入的模型构建 LangGraph Agent。"""

    # 1. 模型只获得被允许的工具定义
    model_with_tools = model.bind_tools(AGENT_TOOLS)

    # 2. 程序实际执行的工具集合
    tool_executor = ToolNode(AGENT_TOOLS)

    # 3. 模型节点
    def call_model(state: ToolAgentState) -> dict:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"],
        ]

        response = model_with_tools.invoke(messages)

        if not isinstance(response, AIMessage):
            raise TypeError("模型必须返回 AIMessage")

        return {
            "messages": [response],
            "model_calls": state["model_calls"] + 1,
            "events": ["call_model"],
        }

    # 4. 工具执行节点
    def execute_tools(state: ToolAgentState) -> dict:
        result = tool_executor.invoke({
            "messages": state["messages"],
        })

        return {
            "messages": result["messages"],
            "tool_rounds": state["tool_rounds"] + 1,
            "events": ["execute_tools"],
        }

    # 5. 构建状态图
    builder = StateGraph(ToolAgentState)

    builder.add_node(
        "validate_request",
        validate_request,
    )

    builder.add_node("call_model", call_model)
    builder.add_node("execute_tools", execute_tools)
    builder.add_node("finish_answer", finish_answer)
    builder.add_node("finish_invalid", finish_invalid)
    builder.add_node("finish_tool_limit", finish_tool_limit)

    # 6. 初始执行路径
    builder.add_edge(START, "validate_request")
    builder.add_edge("validate_request", "call_model")

    # 7. 根据模型输出选择执行路径
    builder.add_conditional_edges(
        "call_model",
        route_after_model,
        {
            "tools": "execute_tools",
            "finish": "finish_answer",
            "invalid": "finish_invalid",
            "limit": "finish_tool_limit",
        },
    )

    # 8. 工具结果返回模型节点
    builder.add_edge("execute_tools", "call_model")

    # 9. 正常终止路径
    builder.add_edge("finish_answer", END)
    builder.add_edge("finish_invalid", END)
    builder.add_edge("finish_tool_limit", END)

    return builder.compile()
