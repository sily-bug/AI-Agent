
import pytest

from langchain_core.messages import (
    AIMessage,
    ToolMessage,
)
from langchain_core.tools import tool

from workflow_agent.graph_reliable import (
    create_reliable_graph,
    safe_invoke,
)
from workflow_agent.state_reliable import (
    make_reliable_input,
)


class FlakyModel:
    """按顺序返回消息或抛出预设异常。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.received = []
        self.bound_names = []

    def bind_tools(self, tools):
        self.bound_names = [t.name for t in tools]
        return self

    def invoke(self, messages):
        self.calls += 1
        self.received.append(list(messages))

        if not self.responses:
            raise AssertionError("Mock 响应已耗尽")

        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response

        return response


def tool_call(
    name,
    call_id,
    args=None,
):
    if args is None:
        args = {"product_id": "P100"}

    return {
        "name": name,
        "args": args,
        "id": call_id,
    }


def run_case(
    responses,
    question="查询 P100",
    max_tool_rounds=2,
    tools=None,
):
    model = FlakyModel(responses)

    graph = create_reliable_graph(
        model,
        tools=tools,
    )

    result = safe_invoke(
        graph,
        make_reliable_input(
            question,
            max_tool_rounds=max_tool_rounds,
        ),
    )

    return result, model


# ============================================================
# 1. 正常回复
# ============================================================

def test_normal_completion():
    result, model = run_case([
        AIMessage(content="你好，可以帮助查询商品。")
    ])

    assert result["status"] == "completed"
    assert result["model_calls"] == 1
    assert result["tool_rounds"] == 0
    assert model.calls == 1


# ============================================================
# 2. 模型第一次超时，自动重试后成功
# ============================================================

def test_transient_model_retry_success():
    result, model = run_case([
        TimeoutError("temporary timeout"),
        AIMessage(content="模型恢复正常"),
    ])

    assert result["status"] == "completed"
    assert result["answer"] == "模型恢复正常"

    # 实际执行了两次模型调用
    assert model.calls == 2

    # 只有成功的节点更新被计入 State
    assert result["model_calls"] == 1
    assert result["events"].count("call_model") == 1


# ============================================================
# 3. 两次模型请求均超时
# ============================================================

def test_model_retry_exhausted():
    result, model = run_case([
        TimeoutError("timeout 1"),
        TimeoutError("timeout 2"),
    ])

    assert model.calls == 2
    assert result["status"] == "model_unavailable"

    assert (
        result["error_code"]
        == "transient_error_exhausted"
    )


# ============================================================
# 4. 不可重试的异常不能盲目重试
# ============================================================

def test_non_retryable_exception():
    result, model = run_case([
        RuntimeError("unexpected service error"),
        AIMessage(content="不应执行到这里"),
    ])

    assert model.calls == 1
    assert result["status"] == "internal_error"


# ============================================================
# 5. 两个合法工具正确执行并配对消息
# ============================================================

def test_two_valid_tools():
    result, model = run_case([
        AIMessage(
            content="",
            tool_calls=[
                tool_call("lookup_product", "call_p"),
                tool_call("lookup_return_policy", "call_r"),
            ],
        ),
        AIMessage(content="商品和退货政策已查询。"),
    ])

    assert result["status"] == "completed"
    assert result["tool_rounds"] == 1
    assert model.calls == 2

    messages = [
        m for m in result["messages"]
        if isinstance(m, ToolMessage)
    ]

    assert len(messages) == 2

    by_id = {
        m.tool_call_id: m
        for m in messages
    }

    assert by_id["call_p"].status == "success"
    assert by_id["call_r"].status == "success"

    assert "无线键盘" in by_id["call_p"].content
    assert "退货政策" in by_id["call_r"].content


# ============================================================
# 6. 未注册工具必须被拒绝
# ============================================================

def test_unknown_tool_rejected():
    result, model = run_case([
        AIMessage(
            content="",
            tool_calls=[
                tool_call(
                    "refund_order",
                    "unknown_001",
                    {"order_id": "1001"},
                )
            ],
        )
    ])

    assert result["status"] == "tool_rejected"
    assert result["error_code"] == "tool_not_allowed"

    assert result["tool_rounds"] == 0
    assert model.calls == 1

    messages = [
        m for m in result["messages"]
        if isinstance(m, ToolMessage)
    ]

    assert len(messages) == 1
    assert messages[0].status == "error"
    assert messages[0].tool_call_id == "unknown_001"


# ============================================================
# 7. 工具参数无效时不执行工具
# ============================================================

def test_invalid_tool_args():
    result, model = run_case([
        AIMessage(
            content="",
            tool_calls=[
                tool_call(
                    "lookup_product",
                    "bad_args",
                    {"product_id": 123},
                )
            ],
        )
    ])

    assert result["status"] == "tool_rejected"

    assert (
        result["error_code"]
        == "invalid_tool_arguments"
    )

    assert result["tool_rounds"] == 0


# ============================================================
# 8. 整批预校验：存在非法工具时不执行任何工具
# ============================================================

def test_batch_prevalidation_no_partial_execution():
    executed = []

    @tool("lookup_product")
    def spy_lookup(product_id: str) -> str:
        """教学用商品查询工具。"""
        executed.append(product_id)
        return "商品查询成功"

    result, model = run_case(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    tool_call(
                        "lookup_product",
                        "valid_001",
                    ),
                    tool_call(
                        "refund_order",
                        "invalid_002",
                        {"order_id": "1001"},
                    ),
                ],
            )
        ],
        tools=[spy_lookup],
    )

    assert result["status"] == "tool_rejected"
    assert executed == []
    assert result["tool_rounds"] == 0


# ============================================================
# 9. 工具运行异常应生成明确失败结果
# ============================================================

def test_tool_runtime_failure():
    @tool("lookup_product")
    def broken_lookup(product_id: str) -> str:
        """模拟商品服务执行失败。"""
        raise ConnectionError("internal service address")

    result, model = run_case(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    tool_call(
                        "lookup_product",
                        "failed_001",
                    )
                ],
            )
        ],
        tools=[broken_lookup],
    )

    assert result["status"] == "tool_failed"

    assert (
        result["error_code"]
        == "tool_execution_error"
    )

    # 不将底层异常内容直接返回给用户
    assert "internal service address" not in result["answer"]

    tool_messages = [
        m for m in result["messages"]
        if isinstance(m, ToolMessage)
    ]

    assert len(tool_messages) == 1
    assert tool_messages[0].status == "error"

    # 工具失败后不继续调用模型
    assert model.calls == 1


# ============================================================
# 10. 工具调用轮次限制仍然有效
# ============================================================

def test_tool_round_limit():
    result, model = run_case(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    tool_call("lookup_product", "first")
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    tool_call("lookup_product", "blocked")
                ],
            ),
        ],
        max_tool_rounds=1,
    )

    assert result["status"] == "tool_limit"
    assert result["tool_rounds"] == 1

    assert result["events"].count("execute_tools") == 1
    assert model.calls == 2


# ============================================================
# 11. Stream 能够追踪模型和工具节点
# ============================================================

def test_stream_trace():
    model = FlakyModel([
        AIMessage(
            content="",
            tool_calls=[
                tool_call("lookup_product", "stream_001")
            ],
        ),
        AIMessage(content="查询完成"),
    ])

    graph = create_reliable_graph(model)

    updates = list(
        graph.stream(
            make_reliable_input("查询 P100"),
            config={"recursion_limit": 20},
            stream_mode="updates",
        )
    )

    executed = [
        name
        for chunk in updates
        for name in chunk.keys()
    ]

    assert executed == [
        "validate_request",
        "call_model",
        "execute_tools",
        "call_model",
        "finish_answer",
    ]


# ============================================================
# 12. 图外调用边界能够处理输入和框架超限
# ============================================================

def test_safe_invocation_boundary():
    model = FlakyModel([
        AIMessage(content="不应执行"),
    ])

    graph = create_reliable_graph(model)

    invalid = safe_invoke(
        graph,
        make_reliable_input("   "),
    )

    assert invalid["status"] == "invalid_request"
    assert model.calls == 0

    limited = safe_invoke(
        graph,
        make_reliable_input("查询 P100"),
        recursion_limit=1,
    )

    assert limited["status"] == "graph_limit"
    assert (
        limited["error_code"]
        == "graph_step_limit_exceeded"
    )
