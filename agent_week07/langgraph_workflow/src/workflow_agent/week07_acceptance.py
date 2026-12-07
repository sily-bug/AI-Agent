
import json
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

from .graph_reliable import create_reliable_graph, safe_invoke
from .mock_agent import ScriptedModel
from .state_reliable import make_reliable_input


class FaultModel(ScriptedModel):
    """在 Day 5 的 Mock 基础上支持异常注入。"""

    def invoke(self, messages):
        result = super().invoke(messages)

        if isinstance(result, Exception):
            raise result

        return result


def call(name, call_id, args=None):
    if args is None:
        args = {"product_id": "P100"}

    return {
        "name": name,
        "id": call_id,
        "args": args,
    }


SCENARIOS = (
    "greeting",
    "product",
    "two_tools",
    "unauthorized",
    "invalid_args",
    "tool_limit",
    "transient_recovery",
    "empty_request",
)


# 每个场景的核心验收契约。
# model_attempts 表示实际进入 Mock 模型的次数；
# model_calls 表示成功提交到 State 的模型节点次数。
EXPECTED = {
    "greeting": {
        "status": "completed",
        "model_calls": 1,
        "model_attempts": 1,
        "tool_rounds": 0,
        "tool_messages": 0,
    },
    "product": {
        "status": "completed",
        "model_calls": 2,
        "model_attempts": 2,
        "tool_rounds": 1,
        "tool_messages": 1,
    },
    "two_tools": {
        "status": "completed",
        "model_calls": 2,
        "model_attempts": 2,
        "tool_rounds": 1,
        "tool_messages": 2,
    },
    "unauthorized": {
        "status": "tool_rejected",
        "error_code": "tool_not_allowed",
        "model_calls": 1,
        "model_attempts": 1,
        "tool_rounds": 0,
        "tool_messages": 1,
    },
    "invalid_args": {
        "status": "tool_rejected",
        "error_code": "invalid_tool_arguments",
        "model_calls": 1,
        "model_attempts": 1,
        "tool_rounds": 0,
        "tool_messages": 1,
    },
    "tool_limit": {
        "status": "tool_limit",
        "model_calls": 2,
        "model_attempts": 2,
        "tool_rounds": 1,
        "tool_messages": 2,
    },
    "transient_recovery": {
        "status": "completed",
        "model_calls": 1,
        "model_attempts": 2,
        "tool_rounds": 0,
        "tool_messages": 0,
    },
    "empty_request": {
        "status": "invalid_request",
        "error_code": "invalid_input",
        "model_calls": 0,
        "model_attempts": 0,
        "tool_rounds": 0,
        "tool_messages": 0,
    },
}


def build_scenario(name):
    """为每次执行创建独立的测试消息。"""

    if name == "greeting":
        return (
            "你好",
            2,
            [AIMessage(content="你好，可以查询商品信息。")],
        )

    if name == "product":
        return (
            "查询P100商品信息",
            2,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        call("lookup_product", "p001"),
                    ],
                ),
                AIMessage(content="商品资料查询完成。"),
            ],
        )

    if name == "two_tools":
        return (
            "查询P100商品信息和退货政策",
            2,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        call("lookup_product", "p002"),
                        call("lookup_return_policy", "r002"),
                    ],
                ),
                AIMessage(content="两项资料查询完成。"),
            ],
        )

    if name == "unauthorized":
        return (
            "尝试执行未授权工具",
            2,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        call(
                            "refund_order",
                            "illegal001",
                            {"order_id": "1001"},
                        ),
                    ],
                ),
            ],
        )

    if name == "invalid_args":
        return (
            "查询商品",
            2,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        call(
                            "lookup_product",
                            "bad001",
                            {"product_id": ""},
                        ),
                    ],
                ),
            ],
        )

    if name == "tool_limit":
        return (
            "连续查询商品信息",
            1,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        call("lookup_product", "first001"),
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        call(
                            "lookup_return_policy",
                            "blocked002",
                        ),
                    ],
                ),
            ],
        )

    if name == "transient_recovery":
        return (
            "你好",
            2,
            [
                TimeoutError("temporary model timeout"),
                AIMessage(content="模型恢复正常。"),
            ],
        )

    if name == "empty_request":
        return (
            "   ",
            2,
            [AIMessage(content="不应执行到这里")],
        )

    raise ValueError(f"未知验收场景: {name}")


def run_scenario(name):
    question, budget, responses = build_scenario(name)

    model = FaultModel(responses)
    graph = create_reliable_graph(model)

    state = make_reliable_input(
        question,
        max_tool_rounds=budget,
    )

    result = safe_invoke(
        graph,
        state,
        recursion_limit=20,
    )

    return result, model


def snapshot(name, result, model):
    tool_messages = [
        message
        for message in result.get("messages", [])
        if isinstance(message, ToolMessage)
    ]

    return {
        "scenario": name,
        "request_id": result["request_id"],
        "status": result["status"],
        "error_code": result.get("error_code"),
        "answer": result.get("answer", ""),
        "model_calls": result.get("model_calls", 0),
        "model_attempts": len(model.received),
        "tool_rounds": result.get("tool_rounds", 0),
        "tool_messages": len(tool_messages),
        "tool_call_ids": [
            message.tool_call_id
            for message in tool_messages
        ],
        "events": result.get("events", []),
    }


def check_contract(name, data):
    expected = EXPECTED[name]

    return all(
        data.get(key) == value
        for key, value in expected.items()
    )


def run_acceptance(output_dir="docs"):
    """
    执行全部 Mock 验收场景，检查契约，
    通过后导出报告和 Mermaid 图。
    """

    results = []

    for name in SCENARIOS:
        state, model = run_scenario(name)
        data = snapshot(name, state, model)

        data["passed"] = check_contract(name, data)
        results.append(data)

    failed = [
        item["scenario"]
        for item in results
        if not item["passed"]
    ]

    if failed:
        raise RuntimeError(
            f"综合验收失败: {failed}"
        )

    # 生成与项目实际定义一致的节点关系图
    diagram_model = FaultModel([
        AIMessage(content="用于生成流程图"),
    ])

    graph = create_reliable_graph(diagram_model)
    mermaid = graph.get_graph().draw_mermaid()

    output_path = Path(output_dir)
    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "week": 7,
        "total_scenarios": len(results),
        "passed_scenarios": len(results),
        "results": results,
    }

    (output_path / "week07_report.json").write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    (output_path / "week07_graph.mmd").write_text(
        mermaid,
        encoding="utf-8",
    )

    return report


def main():
    report = run_acceptance()

    print("=" * 65)
    print("Week 07 最终综合场景验收")
    print("=" * 65)

    for item in report["results"]:
        print(
            f"{item['scenario']:<22}"
            f"{item['status']:<20}"
            "PASS"
        )

    print("-" * 65)
    print(
        "综合场景通过:",
        f"{report['passed_scenarios']}/"
        f"{report['total_scenarios']}",
    )

    print("流程图: docs/week07_graph.mmd")
    print("验收报告: docs/week07_report.json")


if __name__ == "__main__":
    main()
