
import pytest

from mcp import Client
from server import mcp


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_discover_tool():
    async with Client(mcp) as client:
        result = await client.list_tools()
        tools = {tool.name: tool for tool in result.tools}

        assert "get_order" in tools

        schema = tools["get_order"].input_schema
        assert "order_id" in schema["properties"]


@pytest.mark.anyio
async def test_call_tool_success():
    async with Client(mcp) as client:
        result = await client.call_tool(
            "get_order",
            {"order_id": "O1001"},
        )

        assert result.is_error is False
        assert result.structured_content["order_id"] == "O1001"
        assert result.structured_content["amount"] == 199


@pytest.mark.anyio
async def test_call_tool_business_error():
    async with Client(mcp) as client:
        result = await client.call_tool(
            "get_order",
            {"order_id": "UNKNOWN"},
        )

        assert result.is_error is True
