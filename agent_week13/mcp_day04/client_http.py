
import asyncio

from mcp import Client


URL = "http://127.0.0.1:8765/mcp"


async def main():
    async with Client(URL) as client:
        print("通信方式: Streamable HTTP")
        print("协议版本:", client.protocol_version)

        tools = await client.list_tools()
        print("工具列表:", [t.name for t in tools.tools])

        result = await client.call_tool(
            "get_order",
            {"order_id": "O1001"},
        )

        print("执行失败:", result.is_error)
        print("查询结果:", result.structured_content)


if __name__ == "__main__":
    asyncio.run(main())
