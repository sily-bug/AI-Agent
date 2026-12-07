
"""Day 1～3 MCP Client 演示。"""

import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


SERVER_PATH = (
    Path(__file__).resolve().parent / "server.py"
)


async def main() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(
            read,
            write,
        ) as session:
            await session.initialize()

            # 1. 发现三个 MCP 工具
            tools = (await session.list_tools()).tools

            for tool in tools:
                print("工具:", tool.name)
                print("输入 Schema:", tool.inputSchema)
                print("输出 Schema:", tool.outputSchema)

            # 2. Day 1 订单模拟工具
            order = await session.call_tool(
                "get_order_status",
                arguments={"order_id": "O1001"},
            )

            print("订单工具错误:", order.isError)
            print("订单结果:", order.structuredContent)

            # 3. Day 2 文件检索工具
            search = await session.call_tool(
                "search_files",
                arguments={
                    "query": "蓝牙",
                    "folder": "products",
                    "max_results": 5,
                },
            )

            print("文件工具错误:", search.isError)
            print("文件结果:", search.structuredContent)

            # 4. Day 3 按订单编号查询数据库
            db_order = await session.call_tool(
                "query_database",
                arguments={
                    "query_type": "order_by_id",
                    "order_id": "O1001",
                },
            )

            print("数据库查询错误:", db_order.isError)
            print("数据库查询结果:", db_order.structuredContent)

            # 5. Day 3 按订单状态查询数据库
            db_status = await session.call_tool(
                "query_database",
                arguments={
                    "query_type": "orders_by_status",
                    "status": "待支付",
                    "limit": 1,
                },
            )

            print("状态查询错误:", db_status.isError)
            print("状态查询结果:", db_status.structuredContent)


if __name__ == "__main__":
    asyncio.run(main())
