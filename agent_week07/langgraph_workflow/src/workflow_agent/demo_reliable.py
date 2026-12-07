
import argparse
import logging
import os

from langchain_core.messages import AIMessage

from .graph_reliable import (
    create_reliable_graph,
    safe_invoke,
)

from .state_reliable import make_reliable_input
from .mock_agent import ScriptedModel


def create_mock_model():
    return ScriptedModel([
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "lookup_product",
                    "args": {"product_id": "P100"},
                    "id": "mock_product_001",
                },
                {
                    "name": "lookup_return_policy",
                    "args": {"product_id": "P100"},
                    "id": "mock_policy_002",
                },
            ],
        ),
        AIMessage(
            content="P100 商品及退货政策查询完成。"
        ),
    ])


def create_live_model():
    from langchain_deepseek import ChatDeepSeek

    api_key = os.getenv("DEEPSEEK_API_KEY")

    if not api_key:
        raise RuntimeError(
            "缺少 DEEPSEEK_API_KEY 环境变量"
        )

    return ChatDeepSeek(
        model=os.getenv(
            "DEEPSEEK_MODEL",
            "deepseek-flash",
        ),
        api_key=api_key,
        timeout=30,

        # 避免与 LangGraph 的节点重试叠加
        max_retries=0,

        extra_body={
            "thinking": {"type": "disabled"},
        },
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--live",
        action="store_true",
    )

    parser.add_argument(
        "--question",
        default="查询P100的商品信息和退货政策",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
    )

    model = (
        create_live_model()
        if args.live
        else create_mock_model()
    )

    graph = create_reliable_graph(model)

    result = safe_invoke(
        graph,
        make_reliable_input(
            args.question,
            max_tool_rounds=2,
        ),
        recursion_limit=20,
    )

    print("\n===== Day 6 执行结果 =====")
    print("request_id:", result["request_id"])
    print("status:", result["status"])
    print("answer:", result["answer"])
    print("events:", result["events"])

    if "error_code" in result:
        print("error_code:", result["error_code"])

    if "model_calls" in result:
        print("model_calls:", result["model_calls"])

    if "tool_rounds" in result:
        print("tool_rounds:", result["tool_rounds"])


if __name__ == "__main__":
    main()
