
import json
import logging

from langchain_core.messages import (
    AIMessage,
    SystemMessage,
    ToolMessage,
)

from langgraph.errors import GraphRecursionError
from langgraph.graph import StateGraph, START, END
from langgraph.types import RetryPolicy

from .state_reliable import ReliableState

from .tools_agent import AGENT_TOOLS
from .llm_agent import SYSTEM_PROMPT

# 复用 Day 5 已经通过测试的节点与路由函数
from .graph_agent import (
    validate_request,
    route_after_model,
    finish_answer,
    finish_invalid,
    finish_tool_limit,
)


logger = logging.getLogger(__name__)

# 教学项目允许执行的业务工具
ALLOWED_TOOL_NAMES = {
    "lookup_product",
    "lookup_return_policy",
}


# ============================================================
# 1. 结构化运行记录
# ============================================================

def audit(state, node, outcome, error_code=None):
    record = {
        "request_id": state.get("request_id", "unknown"),
        "node": node,
        "outcome": outcome,
    }

    if error_code:
        record["error_code"] = error_code

    logger.info(
        json.dumps(record, ensure_ascii=False)
    )


# ============================================================
# 2. 安全创建 ToolMessage
# ============================================================

def make_tool_message(call, content, is_error=False):
    return ToolMessage(
        content=content,
        name=call["name"],
        tool_call_id=call["id"],
        status="error" if is_error else "success",
    )


# ============================================================
# 3. 工具执行前统一预校验
# ============================================================

def validate_tool_batch(calls, tool_map):
    """
    返回:
      None: 整批工具调用合法
      str:  失败代码

    先校验整批，再执行任何工具。
    """

    seen_ids = set()

    for call in calls:
        name = call.get("name")
        call_id = call.get("id")
        args = call.get("args")

        if (
            not isinstance(call_id, str)
            or not call_id
            or call_id in seen_ids
        ):
            return "invalid_tool_call_id"

        seen_ids.add(call_id)

        # 权限边界：不在允许名单中的工具禁止执行
        if (
            name not in ALLOWED_TOOL_NAMES
            or name not in tool_map
        ):
            return "tool_not_allowed"

        # 工具参数必须是对象
        if not isinstance(args, dict):
            return "invalid_tool_arguments"

        # 按工具 Schema 进行校验
        tool = tool_map[name]

        try:
            schema = tool.get_input_schema()
            schema.model_validate(args)
        except (ValueError, TypeError):
            return "invalid_tool_arguments"

        # 本项目两个工具都只接受 product_id。
        # 显式拒绝额外参数及空商品编号。
        if (
            set(args) != {"product_id"}
            or not isinstance(args["product_id"], str)
            or not args["product_id"].strip()
        ):
            return "invalid_tool_arguments"

    return None


# ============================================================
# 4. 处理工具节点完成后的路由
# ============================================================

def route_after_tools(state: ReliableState) -> str:
    status = state.get("status")

    if status in {"tool_rejected", "tool_failed"}:
        return "error"

    return "model"


# ============================================================
# 5. 工具失败的确定性终止节点
# ============================================================

def finish_tool_error(state: ReliableState) -> dict:
    status = state["status"]

    if status == "tool_rejected":
        answer = (
            "请求包含不允许或不合法的工具调用，"
            "未执行本批次工具。"
        )
    else:
        answer = (
            "工具执行出现异常，"
            "任务未确认完成，请稍后重试。"
        )

    return {
        "answer": answer,
        "events": ["finish_tool_error"],
    }


# ============================================================
# 6. 创建可靠性增强版 Agent
# ============================================================

def create_reliable_graph(model, tools=None):
    selected_tools = list(
        AGENT_TOOLS if tools is None else tools
    )

    tool_map = {
        tool.name: tool
        for tool in selected_tools
    }

    # 防止错误注册或未授权的工具被加入执行器
    if (
        len(tool_map) != len(selected_tools)
        or not set(tool_map).issubset(ALLOWED_TOOL_NAMES)
    ):
        raise ValueError("工具注册表包含重复或非法工具")

    model_with_tools = model.bind_tools(selected_tools)

    # --------------------------------------------------------
    # 模型节点
    # --------------------------------------------------------

    def call_model(state: ReliableState) -> dict:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"],
        ]

        # 网络故障由 LangGraph RetryPolicy 处理
        response = model_with_tools.invoke(messages)

        if not isinstance(response, AIMessage):
            raise TypeError("模型未返回 AIMessage")

        audit(state, "call_model", "success")

        return {
            "messages": [response],
            "model_calls": state["model_calls"] + 1,
            "events": ["call_model"],
        }

    # --------------------------------------------------------
    # 工具执行节点
    # --------------------------------------------------------

    def execute_tools(state: ReliableState) -> dict:
        last = state["messages"][-1]
        calls = last.tool_calls

        error_code = validate_tool_batch(
            calls,
            tool_map,
        )

        # 先验证整批调用，任何一个不合法都不执行
        if error_code:
            rejected = [
                make_tool_message(
                    call,
                    "未执行：本批工具请求未通过校验",
                    is_error=True,
                )
                for call in calls
                if isinstance(call.get("id"), str)
                and call["id"]
            ]

            audit(
                state,
                "execute_tools",
                "rejected",
                error_code,
            )

            return {
                "messages": rejected,
                "status": "tool_rejected",
                "error_code": error_code,
                "events": ["reject_tools"],
            }

        messages = []
        failed = False

        # 本次演示使用只读工具。
        # 不对具有写入副作用的工具自动重试。
        for call in calls:
            tool = tool_map[call["name"]]

            try:
                output = tool.invoke(call["args"])

                messages.append(
                    make_tool_message(
                        call,
                        str(output),
                    )
                )

            except Exception as exc:
                failed = True

                # 不记录敏感参数或原始异常内容
                logger.warning(
                    "request_id=%s tool=%s error_type=%s",
                    state["request_id"],
                    call["name"],
                    type(exc).__name__,
                )

                messages.append(
                    make_tool_message(
                        call,
                        "工具执行失败",
                        is_error=True,
                    )
                )

        audit(
            state,
            "execute_tools",
            "failed" if failed else "success",
        )

        update = {
            "messages": messages,
            "tool_rounds": state["tool_rounds"] + 1,
            "events": ["execute_tools"],
        }

        if failed:
            update.update({
                "status": "tool_failed",
                "error_code": "tool_execution_error",
            })

        return update

    # --------------------------------------------------------
    # Graph 构建
    # --------------------------------------------------------

    builder = StateGraph(ReliableState)

    builder.add_node(
        "validate_request",
        validate_request,
    )

    # 模型节点只重试允许的暂时性异常。
    builder.add_node(
        "call_model",
        call_model,
        retry_policy=RetryPolicy(
            max_attempts=2,
            retry_on=(TimeoutError, ConnectionError),
            initial_interval=0.01,
            backoff_factor=1.0,
            max_interval=0.01,
            jitter=False,
        ),
    )

    builder.add_node("execute_tools", execute_tools)
    builder.add_node("finish_answer", finish_answer)
    builder.add_node("finish_invalid", finish_invalid)
    builder.add_node("finish_tool_limit", finish_tool_limit)
    builder.add_node("finish_tool_error", finish_tool_error)

    builder.add_edge(START, "validate_request")
    builder.add_edge("validate_request", "call_model")

    # 根据模型是否产生 tool_calls 选择路径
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

    # 工具成功回到模型，工具失败进入终止节点
    builder.add_conditional_edges(
        "execute_tools",
        route_after_tools,
        {
            "model": "call_model",
            "error": "finish_tool_error",
        },
    )

    builder.add_edge("finish_answer", END)
    builder.add_edge("finish_invalid", END)
    builder.add_edge("finish_tool_limit", END)
    builder.add_edge("finish_tool_error", END)

    return builder.compile()


# ============================================================
# 7. 图外安全调用入口
# ============================================================

def safe_invoke(
    graph,
    initial_state,
    recursion_limit=20,
):
    """
    将已知运行故障转换为稳定的调用结果。

    注意：
    这不是 Checkpointer，也不会恢复失败图的历史状态。
    """

    request_id = initial_state.get(
        "request_id",
        "unknown",
    )

    try:
        return graph.invoke(
            initial_state,
            config={
                "recursion_limit": recursion_limit,
            },
        )

    except GraphRecursionError:
        status = "graph_limit"
        code = "graph_step_limit_exceeded"
        answer = "任务执行超过系统限制，已中止。"

    except (TimeoutError, ConnectionError) as exc:
        status = "model_unavailable"
        code = "transient_error_exhausted"
        answer = "模型服务暂时不可用，请稍后重试。"

        logger.warning(
            "request_id=%s error_type=%s",
            request_id,
            type(exc).__name__,
        )

    except (ValueError, TypeError):
        status = "invalid_request"
        code = "invalid_input"
        answer = "请求参数不合法。"

    except Exception as exc:
        status = "internal_error"
        code = "unexpected_error"
        answer = "系统执行出现异常，请稍后重试。"

        logger.error(
            "request_id=%s unexpected_type=%s",
            request_id,
            type(exc).__name__,
        )

    return {
        "request_id": request_id,
        "status": status,
        "error_code": code,
        "answer": answer,
        "events": [],
    }

