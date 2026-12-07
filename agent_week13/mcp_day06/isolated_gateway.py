
import asyncio
import logging

from contextlib import AsyncExitStack

from mcp import Client, MCPError
from mcp.types import REQUEST_TIMEOUT, TextContent


logger = logging.getLogger(__name__)


class IsolatedMCPGateway:
    """
    多 MCP Server 故障隔离客户端。

    - 每个 Server 独立管理连接
    - 允许非关键 Server 失败
    - 按 Server 分配并发限制
    - 区分业务错误与通信异常
    - 支持显式恢复故障连接
    """

    def __init__(
        self,
        sources: dict,
        allowed_tools: dict[str, set[str]],
        required_servers: set[str] | None = None,
        timeout: float = 5.0,
        max_concurrency: int = 2,
    ):
        if timeout <= 0 or max_concurrency < 1:
            raise ValueError("无效的超时或并发配置")

        self.sources = sources
        self.allowed_tools = allowed_tools
        self.required_servers = required_servers or set()
        self.timeout = timeout

        if not set(allowed_tools).issubset(sources):
            raise ValueError("存在未知的工具许可服务")

        if not self.required_servers.issubset(sources):
            raise ValueError("存在未知的必要服务")

        if any(
            not name.isidentifier() or "__" in name
            for name in sources
        ):
            raise ValueError("服务名称不合法")

        self.clients = {}
        self.stacks = {}
        self.routes = {}

        self.health = {
            name: "unavailable"
            for name in sources
        }

        self.limits = {
            name: asyncio.Semaphore(max_concurrency)
            for name in sources
        }

    async def _connect_one(self, name: str) -> bool:
        """独立连接一个 Server，失败不影响其他连接。"""
        stack = AsyncExitStack()

        try:
            client = await stack.enter_async_context(
                Client(self.sources[name])
            )

            tools = {}
            cursor = None

            while True:
                page = await client.list_tools(
                    cursor=cursor,
                    cache_mode="refresh",
                )

                for tool in page.tools:
                    tools[tool.name] = tool

                cursor = page.next_cursor

                if cursor is None:
                    break

        except Exception:
            logger.warning(
                "MCP Server %s 连接或发现工具失败",
                name,
                exc_info=True,
            )

            await stack.aclose()
            self.health[name] = "unavailable"
            return False

        self.clients[name] = client
        self.stacks[name] = stack

        for tool_name, tool in tools.items():
            alias = f"{name}__{tool_name}"
            self.routes[alias] = (name, tool)

        self.health[name] = "healthy"
        return True

    async def __aenter__(self):
        for name in self.sources:
            await self._connect_one(name)

        unavailable_required = [
            name
            for name in self.required_servers
            if self.health[name] != "healthy"
        ]

        if unavailable_required:
            await self.close()
            raise RuntimeError(
                "必要的 MCP Server 不可用"
            )

        return self

    async def close(self):
        for name, stack in reversed(
            list(self.stacks.items())
        ):
            await stack.aclose()

        self.clients.clear()
        self.stacks.clear()
        self.routes.clear()

        for name in self.health:
            self.health[name] = "unavailable"

    async def __aexit__(self, exc_type, exc, tb):
        await self.close()

    def model_tools(self) -> list[dict]:
        """只向模型提供当前健康且被许可的工具。"""
        result = []

        for alias, (name, tool) in self.routes.items():
            if self.health[name] != "healthy":
                continue

            if tool.name not in self.allowed_tools.get(
                name, set()
            ):
                continue

            result.append({
                "type": "function",
                "function": {
                    "name": alias,
                    "description": tool.description or "",
                    "parameters": tool.input_schema,
                },
            })

        return result

    async def execute(
        self,
        alias: str,
        arguments: dict,
    ) -> dict:
        """执行工具，返回明确的调用状态。"""
        if not isinstance(arguments, dict):
            raise ValueError("工具参数必须是对象")

        server_name, sep, tool_name = alias.partition("__")

        if (
            not sep
            or server_name not in self.sources
        ):
            raise LookupError("未知工具")

        if tool_name not in self.allowed_tools.get(
            server_name, set()
        ):
            raise PermissionError("工具未被 Host 授权")

        if self.health[server_name] != "healthy":
            return {
                "status": "unavailable",
                "server": server_name,
            }

        if alias not in self.routes:
            raise LookupError("Server 未提供此工具")

        _, tool = self.routes[alias]
        client = self.clients[server_name]

        async with self.limits[server_name]:
            try:
                result = await client.call_tool(
                    tool.name,
                    arguments,
                    read_timeout_seconds=self.timeout,
                )

            except MCPError as exc:
                if exc.code == REQUEST_TIMEOUT:
                    # 超时不能证明写操作没有执行
                    self.health[server_name] = "unavailable"

                    return {
                        "status": "outcome_unknown",
                        "server": server_name,
                    }

                return {
                    "status": "protocol_error",
                    "server": server_name,
                }

            except Exception:
                logger.exception(
                    "MCP Server %s 调用异常",
                    server_name,
                )

                self.health[server_name] = "unavailable"

                return {
                    "status": "unavailable",
                    "server": server_name,
                }

        if result.is_error:
            error_message = "\n".join(
                item.text
                for item in result.content
                if isinstance(item, TextContent)
            )

            return {
                "status": "tool_error",
                "server": server_name,
                "message": (
                    error_message or "工具执行失败"
                ),
            }

        return {
            "status": "ok",
            "server": server_name,
            "data": result.structured_content,
        }

    async def recover(self, name: str) -> bool:
        """显式重新建立指定 Server 的连接。"""
        if name not in self.sources:
            raise KeyError("未知服务")

        old_stack = self.stacks.pop(name, None)

        if old_stack is not None:
            await old_stack.aclose()

        self.clients.pop(name, None)

        self.routes = {
            alias: value
            for alias, value in self.routes.items()
            if value[0] != name
        }

        self.health[name] = "unavailable"

        return await self._connect_one(name)
