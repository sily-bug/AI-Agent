
import asyncio

from servers import orders_mcp, knowledge_mcp
from isolated_gateway import IsolatedMCPGateway


class BrokenTransport:
    """模拟连接失败的 MCP 传输。"""

    async def __aenter__(self):
        raise ConnectionError("模拟知识库不可用")

    async def __aexit__(self, exc_type, exc, tb):
        return False


async def main():
    sources = {
        "orders": orders_mcp,
        "knowledge": BrokenTransport(),
    }

    allowed = {
        "orders": {"get_order"},
        "knowledge": {"search_policy"},
    }

    async with IsolatedMCPGateway(
        sources,
        allowed,
        required_servers={"orders"},
    ) as gateway:

        print("=== 初始服务状态 ===")
        print(gateway.health)

        print("\n=== 可用工具 ===")
        print([
            tool["function"]["name"]
            for tool in gateway.model_tools()
        ])

        print("\n=== 订单查询 ===")
        result = await gateway.execute(
            "orders__get_order",
            {"order_id": "O1001"},
        )
        print(result)

        print("\n=== 知识库查询 ===")
        result = await gateway.execute(
            "knowledge__search_policy",
            {"query": "退款"},
        )
        print(result)

        print("\n=== 恢复知识库连接 ===")
        gateway.sources["knowledge"] = knowledge_mcp

        recovered = await gateway.recover("knowledge")
        print("恢复成功:", recovered)

        print("\n=== 重新查询知识库 ===")
        result = await gateway.execute(
            "knowledge__search_policy",
            {"query": "退款"},
        )
        print(result)

        print("\n=== 最终服务状态 ===")
        print(gateway.health)


if __name__ == "__main__":
    asyncio.run(main())
