
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


SERVER_PATH = (
    Path(__file__).resolve().parents[1] / "server.py"
)


@pytest.mark.asyncio
async def test_server_exposes_search_tool_and_schemas():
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
                if t.name == "search_files"
            )

            assert "query" in tool.inputSchema["required"]

            assert (
                tool.inputSchema["properties"]["max_results"]["maximum"]
                == 10
            )

            assert tool.outputSchema is not None


@pytest.mark.asyncio
async def test_search_tool_end_to_end():
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            result = await session.call_tool(
                "search_files",
                arguments={
                    "query": "蓝牙",
                    "folder": "products",
                    "max_results": 5,
                },
            )

            assert result.isError is False
            assert result.structuredContent is not None

            matches = result.structuredContent["matches"]

            assert len(matches) >= 1
            assert (
                matches[0]["source"]
                == "products/keyboard.md"
            )
            assert matches[0]["line"] == 2
