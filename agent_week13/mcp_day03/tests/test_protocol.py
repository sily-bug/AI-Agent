
import json

import pytest

from mcp import Client

from server import mcp
from bridge import MCPToolAdapter


@pytest.fixture
def anyio_backend():
    return "asyncio"


def make_call(
    name="get_order",
    order_id="O1001",
    call_id="call_001",
):
    return {
        "id": call_id,
        "name": name,
        "arguments": {
            "order_id": order_id,
        },
    }


@pytest.mark.anyio
async def test_protocol_negotiation():
    async with Client(mcp) as client:
        assert str(client.protocol_version) == "2026-07-28"
        assert client.server_capabilities.tools is not None


@pytest.mark.anyio
async def test_tool_discovery_and_schema():
    async with Client(mcp) as client:
        adapter = MCPToolAdapter(
            client,
            {"get_order"},
        )

        tools = await adapter.refresh_tools()

        assert "get_order" in tools
        schema = tools["get_order"].input_schema

        assert "order_id" in schema["properties"]
        assert "order_id" in schema["required"]


@pytest.mark.anyio
async def test_successful_tool_call():
    async with Client(mcp) as client:
        adapter = MCPToolAdapter(
            client,
            {"get_order"},
        )

        await adapter.refresh_tools()

        message = await adapter.execute(
            make_call()
        )

        data = json.loads(message["content"])

        assert message["role"] == "tool"
        assert message["tool_call_id"] == "call_001"
        assert data["ok"] is True
        assert data["data"]["status"] == "shipped"


@pytest.mark.anyio
async def test_business_error():
    async with Client(mcp) as client:
        adapter = MCPToolAdapter(
            client,
            {"get_order"},
        )

        await adapter.refresh_tools()

        message = await adapter.execute(
            make_call(order_id="UNKNOWN")
        )

        data = json.loads(message["content"])

        assert data["ok"] is False
        assert "订单不存在" in data["error"]


@pytest.mark.anyio
async def test_permission_denied():
    async with Client(mcp) as client:
        adapter = MCPToolAdapter(
            client,
            set(),
        )

        await adapter.refresh_tools()

        with pytest.raises(PermissionError):
            await adapter.execute(make_call())


@pytest.mark.anyio
async def test_unknown_tool():
    async with Client(mcp) as client:
        adapter = MCPToolAdapter(
            client,
            {"get_order", "missing_tool"},
        )

        await adapter.refresh_tools()

        with pytest.raises(LookupError):
            await adapter.execute(
                make_call(name="missing_tool")
            )
