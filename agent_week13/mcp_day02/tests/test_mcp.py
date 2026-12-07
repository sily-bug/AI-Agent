
import pytest
from mcp.types import TextResourceContents
from mcp import Client
from server import mcp


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_tool_discovery():
    async with Client(mcp) as client:
        result = await client.list_tools()

        names = {t.name for t in result.tools}
        assert "get_order" in names


@pytest.mark.anyio
async def test_tool_execution():
    async with Client(mcp) as client:
        result = await client.call_tool(
            "get_order",
            {"order_id": "O1001"},
        )

        assert result.is_error is False
        assert result.structured_content["status"] == "shipped"


@pytest.mark.anyio
async def test_tool_business_error():
    async with Client(mcp) as client:
        result = await client.call_tool(
            "get_order",
            {"order_id": "UNKNOWN"},
        )

        assert result.is_error is True


@pytest.mark.anyio
async def test_resource_reading():
    async with Client(mcp) as client:
        listed = await client.list_resources()

        uris = {str(r.uri) for r in listed.resources}
        assert "policy://refund" in uris

        result = await client.read_resource(
            "policy://refund"
        )

        texts = [
            x.text
            for x in result.contents
            if isinstance(x, TextResourceContents)
        ]

        assert any("未发货订单" in t for t in texts)


@pytest.mark.anyio
async def test_prompt_rendering():
    async with Client(mcp) as client:
        listed = await client.list_prompts()

        names = {p.name for p in listed.prompts}
        assert "draft_refund_reply" in names

        result = await client.get_prompt(
            "draft_refund_reply",
            {"order_id": "O1002"},
        )

        texts = [
            m.content.text
            for m in result.messages
            if m.content.type == "text"
        ]

        assert any("O1002" in t for t in texts)
