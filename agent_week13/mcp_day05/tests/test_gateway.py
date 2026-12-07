
import json
import sys
from pathlib import Path

import pytest

from mcp import StdioServerParameters

from gateway import MultiMCPGateway
from order_server import mcp as order_mcp
from knowledge_server import mcp as knowledge_mcp


ROOT = Path(__file__).resolve().parents[1]

ALLOWED = {
    "orders": {"get_order", "search"},
    "knowledge": {"search"},
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def gateway():
    # 进程内连接仍使用真实 MCP 协议接口
    sources = {
        "orders": order_mcp,
        "knowledge": knowledge_mcp,
    }

    async with MultiMCPGateway(
        sources,
        ALLOWED,
    ) as gw:
        yield gw


def make_call(
    name,
    arguments,
    call_id="call_test",
):
    return {
        "id": call_id,
        "name": name,
        "arguments": arguments,
    }


@pytest.mark.anyio
async def test_multi_server_discovery(gateway):
    names = {
        t["function"]["name"]
        for t in gateway.model_tools()
    }

    assert names == {
        "orders__get_order",
        "orders__search",
        "knowledge__search",
    }


@pytest.mark.anyio
async def test_tool_schema(gateway):
    tools = {
        t["function"]["name"]: t
        for t in gateway.model_tools()
    }

    schema = tools[
        "orders__get_order"
    ]["function"]["parameters"]

    assert "order_id" in schema["properties"]
    assert "order_id" in schema["required"]


@pytest.mark.anyio
async def test_order_call(gateway):
    result = await gateway.execute(
        make_call(
            "orders__get_order",
            {"order_id": "O1001"},
            "call_001",
        )
    )

    data = json.loads(result["content"])

    assert result["role"] == "tool"
    assert result["tool_call_id"] == "call_001"
    assert data["ok"] is True
    assert data["server"] == "orders"
    assert data["data"]["status"] == "shipped"


@pytest.mark.anyio
async def test_knowledge_call(gateway):
    result = await gateway.execute(
        make_call(
            "knowledge__search",
            {"query": "退款"},
        )
    )

    data = json.loads(result["content"])

    assert data["ok"] is True
    assert data["server"] == "knowledge"
    assert len(data["data"]["matches"]) == 1


@pytest.mark.anyio
async def test_same_tool_name_routing(gateway):
    order_result = await gateway.execute(
        make_call(
            "orders__search",
            {"query": "O1001"},
        )
    )

    knowledge_result = await gateway.execute(
        make_call(
            "knowledge__search",
            {"query": "退款"},
        )
    )

    order_data = json.loads(
        order_result["content"]
    )
    knowledge_data = json.loads(
        knowledge_result["content"]
    )

    assert order_data["server"] == "orders"
    assert knowledge_data["server"] == "knowledge"


@pytest.mark.anyio
async def test_business_error(gateway):
    result = await gateway.execute(
        make_call(
            "orders__get_order",
            {"order_id": "UNKNOWN"},
        )
    )

    data = json.loads(result["content"])

    assert data["ok"] is False
    assert "订单不存在" in data["error"]


@pytest.mark.anyio
async def test_permission_denied():
    restricted = {
        "orders": {"get_order"},
        "knowledge": {"search"},
    }

    async with MultiMCPGateway(
        {
            "orders": order_mcp,
            "knowledge": knowledge_mcp,
        },
        restricted,
    ) as gw:

        names = {
            t["function"]["name"]
            for t in gw.model_tools()
        }

        assert "orders__search" not in names

        with pytest.raises(PermissionError):
            await gw.execute(
                make_call(
                    "orders__search",
                    {"query": "O1001"},
                )
            )


@pytest.mark.anyio
async def test_unknown_tool(gateway):
    with pytest.raises(LookupError):
        await gateway.execute(
            make_call(
                "orders__unknown",
                {},
            )
        )


@pytest.mark.anyio
async def test_invalid_arguments(gateway):
    with pytest.raises(ValueError):
        await gateway.execute(
            make_call(
                "orders__get_order",
                ["O1001"],
            )
        )


@pytest.mark.anyio
async def test_refresh_tools(gateway):
    await gateway.refresh_tools()

    assert len(gateway.model_tools()) == 3


@pytest.mark.anyio
async def test_real_stdio_connections():
    def source(filename):
        return StdioServerParameters(
            command=sys.executable,
            args=[str(ROOT / filename)],
        )

    sources = {
        "orders": source("order_server.py"),
        "knowledge": source("knowledge_server.py"),
    }

    async with MultiMCPGateway(
        sources,
        ALLOWED,
    ) as gw:

        result = await gw.execute(
            make_call(
                "orders__get_order",
                {"order_id": "O1002"},
            )
        )

        data = json.loads(result["content"])

        assert data["ok"] is True
        assert data["data"]["status"] == "pending"
