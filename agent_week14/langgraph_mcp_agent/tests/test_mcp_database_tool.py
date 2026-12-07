
import sys
from pathlib import Path

import pytest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from seed_demo_db import (
    DB_PATH,
    initialize_demo_database,
)


SERVER_PATH = (
    Path(__file__).resolve().parents[1] / "server.py"
)


@pytest.fixture(
    scope="module",
    autouse=True,
)
def seed_demo_orders():
    initialize_demo_database(DB_PATH)


@pytest.mark.asyncio
async def test_database_tool_discovery_schema():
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
                if t.name == "query_database"
            )

            assert (
                "query_type"
                in tool.inputSchema["required"]
            )

            assert set(
                tool.inputSchema["properties"]
                ["query_type"]["enum"]
            ) == {
                "order_by_id",
                "orders_by_status",
            }

            assert tool.outputSchema is not None


@pytest.mark.asyncio
async def test_database_tool_end_to_end():
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            result = await session.call_tool(
                "query_database",
                arguments={
                    "query_type": "order_by_id",
                    "order_id": "O1001",
                },
            )

            assert result.isError is False
            assert result.structuredContent is not None

            assert (
                result.structuredContent
                ["rows"][0]["order_id"]
                == "O1001"
            )


@pytest.mark.asyncio
async def test_database_tool_rejects_invalid_query_type():
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            result = await session.call_tool(
                "query_database",
                arguments={
                    "query_type": "delete",
                },
            )

            assert result.isError is True
