
import argparse
import asyncio
import json
import sys
from pathlib import Path

from mcp import StdioServerParameters

from gateway import MultiMCPGateway


ROOT = Path(__file__).resolve().parent


def stdio_source(filename: str):
    return StdioServerParameters(
        command=sys.executable,
        args=[str(ROOT / filename)],
    )


async def main(knowledge_url=None):
    sources = {
        "orders": stdio_source("order_server.py"),

        "knowledge": (
            knowledge_url
            if knowledge_url
            else stdio_source("knowledge_server.py")
        ),
    }

    allowed = {
        "orders": {"get_order", "search"},
        "knowledge": {"search"},
    }

    async with MultiMCPGateway(
        sources,
        allowed,
    ) as gateway:

        print("=== 动态发现工具 ===")

        for tool in gateway.model_tools():
            print(json.dumps(
                tool,
                ensure_ascii=False,
                indent=2,
            ))

        # 模拟模型第一次提出工具调用
        order_call = {
            "id": "call_001",
            "name": "orders__get_order",
            "arguments": {
                "order_id": "O1001",
            },
        }

        order_message = await gateway.execute(
            order_call
        )

        print("\n=== 订单工具结果 ===")
        print(json.dumps(
            order_message,
            ensure_ascii=False,
            indent=2,
        ))

        # 模拟模型第二次提出工具调用
        knowledge_call = {
            "id": "call_002",
            "name": "knowledge__search",
            "arguments": {
                "query": "退款",
            },
        }

        knowledge_message = await gateway.execute(
            knowledge_call
        )

        print("\n=== 知识库工具结果 ===")
        print(json.dumps(
            knowledge_message,
            ensure_ascii=False,
            indent=2,
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--knowledge-url",
        default=None,
    )

    args = parser.parse_args()

    asyncio.run(main(args.knowledge_url))
