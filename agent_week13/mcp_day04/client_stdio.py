
import asyncio
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters


SERVER_FILE = Path(__file__).resolve().with_name(
    "server.py"
)


async def main():
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            str(SERVER_FILE),
            "--transport",
            "stdio",
        ],
    )

    async with Client(params) as client:
        print("通信方式: stdio")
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
