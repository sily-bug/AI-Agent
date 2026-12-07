
"""Test-only MCP Server for reliable failure injection."""

import asyncio

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError


mcp = FastMCP("day4-diagnostics")


@mcp.tool()
def ping() -> dict[str, str]:
    """Return a deterministic health response."""
    return {"message": "pong"}


@mcp.tool()
def known_failure() -> dict[str, str]:
    """Simulate a controlled business execution failure."""
    raise ToolError("模拟业务规则拒绝")


@mcp.tool()
async def slow_echo(
    delay_seconds: float = 1.0,
) -> dict[str, str]:
    """Simulate an I/O-bound slow tool."""

    if not 0 <= delay_seconds <= 3:
        raise ToolError("delay_seconds 超出测试范围")

    await asyncio.sleep(delay_seconds)

    return {"message": "finished"}


if __name__ == "__main__":
    mcp.run(transport="stdio")
