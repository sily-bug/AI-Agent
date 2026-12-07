
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]
SERVER_PATH = ROOT / "server.py"


@pytest.mark.asyncio
async def test_discover_tool():
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools

            assert any(
                tool.name == "get_order_status"
                for tool in tools
            )


@pytest.mark.asyncio
async def test_tool_schema():
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools

            tool = next(
                t for t in tools
                if t.name == "get_order_status"
            )

            assert "order_id" in tool.inputSchema["required"]
            assert (
                tool.inputSchema["properties"]["order_id"]["type"]
                == "string"
            )


@pytest.mark.asyncio
async def test_valid_tool_call():
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            result = await session.call_tool(
                "get_order_status",
                arguments={"order_id": "O1001"},
            )

            assert result.isError is False
            assert result.structuredContent == {
                "order_id": "O1001",
                "status": "已发货",
            }


@pytest.mark.asyncio
async def test_nonexistent_order_returns_tool_error():
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            result = await session.call_tool(
                "get_order_status",
                arguments={"order_id": "O9999"},
            )

            assert result.isError is True


@pytest.mark.asyncio
async def test_wrong_argument_type_rejected():
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            result = await session.call_tool(
                "get_order_status",
                arguments={"order_id": 1001},
            )

            assert result.isError is True
