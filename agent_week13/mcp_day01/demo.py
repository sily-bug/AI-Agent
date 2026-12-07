
import asyncio

from mcp import Client
from server import mcp


async def main():
    async with Client(mcp) as client:

        # 1. 发现工具
        result = await client.list_tools()

        print("可用工具：")

        for tool in result.tools:
            print("名称：", tool.name)
            print("描述：", tool.description)
            print("输入 Schema：", tool.input_schema)

        # 2. 调用工具
        response = await client.call_tool(
            "get_order",
            {"order_id": "O1001"},
        )

        print("调用是否出错：", response.is_error)
        print("工具结果：", response.structured_content)


if __name__ == "__main__":
    asyncio.run(main())
