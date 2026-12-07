
import argparse

from langchain_core.messages import (
    AIMessage,
    ToolMessage,
)

from .graph_agent import create_agent_graph
from .llm_agent import create_real_model
from .mock_agent import ScriptedModel
from .state_agent import make_agent_input


def create_mock_model():
    """模拟一次包含两个工具调用的模型决策。"""

    return ScriptedModel([
        # 第一次模型调用：请求两个工具
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "lookup_product",
                    "args": {"product_id": "P100"},
                    "id": "call_product_001",
                },
                {
                    "name": "lookup_return_policy",
                    "args": {"product_id": "P100"},
                    "id": "call_policy_002",
                },
            ],
        ),

        # 第二次模型调用：读取工具结果后回答
        AIMessage(
            content=(
                "P100 是无线键盘，模拟售价199元。"
                "根据模拟政策，符合条件可在"
                "收货后7天内申请退货。"
            )
        ),
    ])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--live",
        action="store_true",
        help="使用真实 DeepSeek API",
    )

    parser.add_argument(
        "--question",
        default="查询P100的商品信息和退货政策",
    )

    args = parser.parse_args()

    if args.live:
        model = create_real_model()
        print("模型模式：Real DeepSeek")
    else:
        model = create_mock_model()
        print("模型模式：MockLLM")

    graph = create_agent_graph(model)

    result = graph.invoke(
        make_agent_input(
            question=args.question,
            max_tool_rounds=2,
        ),
        config={"recursion_limit": 20},
    )

    print("\n===== 执行结果 =====")
    print("执行状态：", result["status"])
    print("模型调用次数：", result["model_calls"])
    print("工具调用轮次：", result["tool_rounds"])
    print("执行轨迹：", result["events"])
    print("最终回复：", result["answer"])

    print("\n===== 工具执行消息 =====")

    for message in result["messages"]:
        if isinstance(message, ToolMessage):
            print(
                f"tool_call_id={message.tool_call_id}"
            )
            print("content:", message.content)

    print("\n===== Mermaid 状态图 =====")
    print(graph.get_graph().draw_mermaid())


if __name__ == "__main__":
    main()
