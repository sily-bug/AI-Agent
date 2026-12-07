
import json
from contextlib import AsyncExitStack
from typing import Any

from mcp import Client
from mcp.types import TextContent


class MultiMCPGateway:
    """
    多 MCP Server 客户端适配层。

    功能：
    1. 管理多个 Client
    2. 动态发现工具
    3. 工具命名空间与路由
    4. 工具许可控制
    5. 将 MCP 结果转换为模型工具消息
    """

    def __init__(
        self,
        sources: dict[str, Any],
        allowed_tools: dict[str, set[str]],
        read_timeout: float = 5.0,
    ):
        if read_timeout <= 0:
            raise ValueError("超时时间必须大于0")

        if not set(allowed_tools).issubset(sources):
            raise ValueError("工具许可配置包含未知服务")

        for name in sources:
            if not name.isidentifier() or "__" in name:
                raise ValueError("服务名称不合法")

        self.sources = sources
        self.allowed_tools = allowed_tools
        self.read_timeout = read_timeout

        self.clients = {}
        self.discovered = {}
        self.routes = {}

        self._stack = None

    async def __aenter__(self):
        stack = AsyncExitStack()
        await stack.__aenter__()

        try:
            for name, source in self.sources.items():
                client = await stack.enter_async_context(
                    Client(
                        source,
                        read_timeout_seconds=self.read_timeout,
                    )
                )

                self.clients[name] = client

            self._stack = stack
            await self.refresh_tools()
            return self

        except BaseException:
            await stack.aclose()
            self._stack = None
            self.clients.clear()
            self.discovered.clear()
            self.routes.clear()
            raise

    async def __aexit__(self, exc_type, exc, tb):
        try:
            if self._stack is not None:
                await self._stack.__aexit__(
                    exc_type, exc, tb
                )
        finally:
            self._stack = None
            self.clients.clear()
            self.discovered.clear()
            self.routes.clear()

    async def refresh_tools(self):
        """重新发现所有已连接 Server 的工具。"""
        if self._stack is None:
            raise RuntimeError("MCP Gateway 尚未连接")

        discovered = {}
        routes = {}

        for server_name, client in self.clients.items():
            cursor = None

            while True:
                page = await client.list_tools(
                    cursor=cursor,
                    cache_mode="refresh",
                )

                for tool in page.tools:
                    alias = f"{server_name}__{tool.name}"

                    discovered[alias] = (
                        server_name,
                        tool,
                    )

                    if tool.name in self.allowed_tools.get(
                        server_name, set()
                    ):
                        routes[alias] = (
                            server_name,
                            tool,
                        )

                cursor = page.next_cursor

                if cursor is None:
                    break

        # 只有发现流程完整成功才替换路由表
        self.discovered = discovered
        self.routes = routes

    def model_tools(self) -> list[dict]:
        """生成教学用 Function Calling 工具定义。"""
        return [
            {
                "type": "function",
                "function": {
                    "name": alias,
                    "description": (
                        f"[{server_name}] "
                        f"{tool.description or tool.name}"
                    ),
                    "parameters": tool.input_schema,
                },
            }
            for alias, (server_name, tool)
            in sorted(self.routes.items())
        ]

    async def execute(self, model_call: dict) -> dict:
        """根据模型工具调用执行 MCP Tool。"""
        if self._stack is None:
            raise RuntimeError("MCP Gateway 尚未连接")

        alias = model_call["name"]
        call_id = model_call["id"]
        arguments = model_call["arguments"]

        if alias not in self.routes:
            if alias in self.discovered:
                raise PermissionError(
                    "当前工具未被 Host 授权"
                )

            raise LookupError("未知工具")

        if not isinstance(arguments, dict):
            raise ValueError("工具参数必须为对象")

        server_name, tool = self.routes[alias]
        client = self.clients[server_name]

        # 真实 MCP 调用；传入原始工具名
        result = await client.call_tool(
            tool.name,
            arguments,
            read_timeout_seconds=self.read_timeout,
        )

        if result.is_error:
            error_text = "\n".join(
                item.text
                for item in result.content
                if isinstance(item, TextContent)
            )

            payload = {
                "ok": False,
                "server": server_name,
                "error": (
                    error_text or "工具执行失败"
                ),
            }

        else:
            data = result.structured_content

            if data is None:
                data = [
                    item.text
                    for item in result.content
                    if isinstance(item, TextContent)
                ]

            payload = {
                "ok": True,
                "server": server_name,
                "data": data,
            }

        return {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps(
                payload,
                ensure_ascii=False,
            ),
        }
