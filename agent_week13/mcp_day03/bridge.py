
import json

from mcp.types import TextContent


class MCPToolAdapter:
    """将模型工具调用转换为 MCP 工具调用。"""

    def __init__(self, client, allowed_tools: set[str]):
        self.client = client
        self.allowed_tools = allowed_tools
        self.tool_specs = {}

    async def refresh_tools(self):
        """从 Server 发现工具，处理分页结果。"""
        self.tool_specs.clear()

        cursor = None

        while True:
            page = await self.client.list_tools(
                cursor=cursor
            )

            for tool in page.tools:
                self.tool_specs[tool.name] = tool

            cursor = page.next_cursor

            if cursor is None:
                break

        return {
            name: spec
            for name, spec in self.tool_specs.items()
            if name in self.allowed_tools
        }

    async def execute(self, model_call: dict) -> dict:
        """执行模型提出的工具调用。"""
        name = model_call["name"]
        arguments = model_call["arguments"]

        # Host 侧工具许可检查
        if name not in self.allowed_tools:
            raise PermissionError(
                f"不允许调用工具: {name}"
            )

        # 必须先经过工具发现
        if name not in self.tool_specs:
            raise LookupError(
                f"未发现工具: {name}"
            )

        if not isinstance(arguments, dict):
            raise ValueError("工具参数必须是对象")

        # 通过 MCP 执行工具
        result = await self.client.call_tool(
            name,
            arguments,
        )

        if result.is_error:
            error_text = "\n".join(
                block.text
                for block in result.content
                if isinstance(block, TextContent)
            )

            payload = {
                "ok": False,
                "error": error_text or "工具执行失败",
            }
        else:
            payload = {
                "ok": True,
                "data": result.structured_content,
            }

        # 转换为教学用 Agent 工具消息
        return {
            "role": "tool",
            "tool_call_id": model_call["id"],
            "content": json.dumps(
                payload,
                ensure_ascii=False,
            ),
        }
