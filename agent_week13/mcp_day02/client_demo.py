
import asyncio
from mcp.types import TextResourceContents
from mcp import Client

from server import mcp


async def main():
    async with Client(mcp) as client:

        # 1. 查看服务能力
        print("=== Server Capabilities ===")
        print(
            client.server_capabilities.model_dump(
                exclude_none=True
            )
        )

        # 2. 工具发现与调用
        print("\n=== Tools ===")
        tools = await client.list_tools()

        print([t.name for t in tools.tools])

        order = await client.call_tool(
            "get_order",
            {"order_id": "O1001"},
        )

        print("工具调用失败:", order.is_error)
        print("订单:", order.structured_content)

        # 3. Resource 发现与读取
        print("\n=== Resources ===")
        resources = await client.list_resources()

        print([str(r.uri) for r in resources.resources])

        policy = await client.read_resource(
            "policy://refund"
        )

        for item in policy.contents:
            if isinstance(item, TextResourceContents):
                print(item.text)

        # 4. Prompt 发现与获取
        print("\n=== Prompts ===")
        prompts = await client.list_prompts()

        print([p.name for p in prompts.prompts])

        result = await client.get_prompt(
            "draft_refund_reply",
            {"order_id": "O1001"},
        )

        for message in result.messages:
            if message.content.type == "text":
                print(message.content.text)


if __name__ == "__main__":
    asyncio.run(main())
