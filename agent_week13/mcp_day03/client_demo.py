
import asyncio
import json

from mcp import Client

from server import mcp
from bridge import MCPToolAdapter


async def main():
    async with Client(mcp) as client:

        print("=== 协议版本 ===")
        print(client.protocol_version)

        adapter = MCPToolAdapter(
            client=client,
            allowed_tools={"get_order"},
        )

        print("\n=== 工具发现 ===")
        tools = await adapter.refresh_tools()

        for name, tool in tools.items():
            print("工具名称:", name)
            print("工具描述:", tool.description)
            print(
                "输入 Schema:",
                json.dumps(
                    tool.input_schema,
                    ensure_ascii=False,
                ),
            )

        # 模拟 LLM Function Calling 响应
        model_call = {
            "id": "call_001",
            "name": "get_order",
            "arguments": {
                "order_id": "O1001",
            },
        }

        print("\n=== 模型工具调用意图 ===")
        print(model_call)

        # MCP 工具执行与消息回传
        tool_message = await adapter.execute(
            model_call
        )

        print("\n=== 返回模型的工具消息 ===")
        print(
            json.dumps(
                tool_message,
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    asyncio.run(main())
