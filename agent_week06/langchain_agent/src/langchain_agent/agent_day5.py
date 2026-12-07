
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.tools import ToolException
from pydantic import ValidationError

from .issue_service import IssueService, Principal
from .tools import build_tools


SYSTEM_PROMPT = """
你是企业研发工单查询助手。

规则：
1. 查询工单信息时，使用 query_issue。
2. 查询版本发布情况时，使用 query_release。
3. 用户同时询问修复和发布情况时，
   应在取得相关资料后给出回答。
4. 不得编造工单状态或版本发布结果。
5. 工具查询失败时，明确说明无法取得结果。
6. 不要声称已经执行未实际执行的操作。
7. 当前 Agent 只允许查询，不允许修改工单。
"""


@wrap_tool_call
def handle_expected_tool_errors(request, handler):
    """
    将可预期的工具错误转换为 ToolMessage。

    其他未预料的系统异常继续向上传播，
    不伪装成成功的查询结果。
    """
    try:
        return handler(request)

    except ToolException as exc:
        return ToolMessage(
            content=f"业务查询失败：{exc}",
            tool_call_id=request.tool_call["id"],
            name=request.tool_call["name"],
            status="error",
        )

    except ValidationError:
        return ToolMessage(
            content="工具参数校验失败，请检查参数。",
            tool_call_id=request.tool_call["id"],
            name=request.tool_call["name"],
            status="error",
        )

    except PermissionError:
        return ToolMessage(
            content="权限校验失败，操作被拒绝。",
            tool_call_id=request.tool_call["id"],
            name=request.tool_call["name"],
            status="error",
        )


def select_agent_tools(
    service: IssueService,
    principal: Principal,
):
    """
    只向模型开放查询工具。

    update_issue 在 Day 4 已实现，
    但本日不把写工具注册给 Agent。
    """
    registry = build_tools(
        service,
        principal,
        approved_updates=False,
    )

    return [
        registry["query_issue"],
        registry["query_release"],
    ]


def build_issue_agent(
    model,
    service: IssueService,
    principal: Principal,
):
    """
    创建 LangChain Agent。

    这里不手写 Agent Loop，
    由 create_agent 管理循环。
    """
    tools = select_agent_tools(
        service,
        principal,
    )

    return create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            handle_expected_tool_errors,
        ],
    )


def summarize_agent_run(state: dict) -> dict:
    """
    从 AgentState 提取执行报告。

    区分：
    1. Agent 是否生成终止回答
    2. 工具是否执行成功
    3. 业务任务是否得到独立验证
    """
    messages = state["messages"]

    final_message = messages[-1]

    tool_calls = []
    tool_results = []

    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                tool_calls.append({
                    "name": call["name"],
                    "id": call["id"],
                    "args": call["args"],
                })

        elif isinstance(message, ToolMessage):
            tool_results.append({
                "tool_call_id": message.tool_call_id,
                "status": message.status,
                "content": message.content,
            })

    agent_finished = (
        isinstance(final_message, AIMessage)
        and not final_message.tool_calls
    )

    has_tool_error = any(
        item["status"] == "error"
        for item in tool_results
    )

    if has_tool_error:
        tool_execution_status = "error_observed"
    elif tool_results:
        tool_execution_status = "all_succeeded"
    else:
        tool_execution_status = "no_tool_called"

    return {
        "agent_finished": agent_finished,
        "final_answer": (
            str(final_message.content)
            if agent_finished
            else ""
        ),
        "tool_calls": tool_calls,
        "tool_results": tool_results,
        "tool_execution_status": tool_execution_status,

        # 这是保守的教学设计：
        # 工具执行成功不等于最终回答已经被独立核验。
        "task_success_verified": False,
    }


def run_issue_agent(
    agent,
    question: str,
    *,
    recursion_limit: int = 12,
):
    """
    执行一次 Agent 请求。

    返回完整状态及执行报告。
    未处理的异常继续向调用方传播。
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question 不能为空")

    state = agent.invoke(
        {
            "messages": [
                HumanMessage(content=question),
            ]
        },
        config={
            "recursion_limit": recursion_limit,
        },
    )

    report = summarize_agent_run(state)

    return state, report
