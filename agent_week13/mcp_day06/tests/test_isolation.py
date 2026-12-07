
import pytest

from mcp import MCPError
from mcp.types import REQUEST_TIMEOUT

from servers import orders_mcp, knowledge_mcp
from isolated_gateway import IsolatedMCPGateway


class BrokenTransport:
    async def __aenter__(self):
        raise ConnectionError("模拟连接失败")

    async def __aexit__(self, exc_type, exc, tb):
        return False


class TimeoutClient:
    async def call_tool(self, *args, **kwargs):
        raise MCPError(
            code=REQUEST_TIMEOUT,
            message="模拟请求超时",
        )


@pytest.fixture
def anyio_backend():
    return "asyncio"


def create_gateway(
    knowledge_source=None,
    required=None,
):
    sources = {
        "orders": orders_mcp,
        "knowledge": (
            knowledge_mcp
            if knowledge_source is None
            else knowledge_source
        ),
    }

    return IsolatedMCPGateway(
        sources,
        {
            "orders": {"get_order"},
            "knowledge": {"search_policy"},
        },
        required_servers=required or {"orders"},
    )


@pytest.mark.anyio
async def test_both_servers_healthy():
    async with create_gateway() as gateway:
        assert gateway.health["orders"] == "healthy"
        assert gateway.health["knowledge"] == "healthy"


@pytest.mark.anyio
async def test_failure_isolation():
    async with create_gateway(
        knowledge_source=BrokenTransport()
    ) as gateway:

        assert gateway.health["orders"] == "healthy"
        assert gateway.health["knowledge"] == "unavailable"

        result = await gateway.execute(
            "orders__get_order",
            {"order_id": "O1001"},
        )

        assert result["status"] == "ok"
        assert result["data"]["status"] == "shipped"


@pytest.mark.anyio
async def test_unavailable_server_returns_status():
    async with create_gateway(
        knowledge_source=BrokenTransport()
    ) as gateway:

        result = await gateway.execute(
            "knowledge__search_policy",
            {"query": "退款"},
        )

        assert result["status"] == "unavailable"


@pytest.mark.anyio
async def test_tool_business_error_is_not_outage():
    async with create_gateway() as gateway:
        result = await gateway.execute(
            "orders__get_order",
            {"order_id": "UNKNOWN"},
        )

        assert result["status"] == "tool_error"
        assert gateway.health["orders"] == "healthy"


@pytest.mark.anyio
async def test_permission_denied():
    gateway = IsolatedMCPGateway(
        {"orders": orders_mcp},
        {"orders": set()},
    )

    async with gateway:
        with pytest.raises(PermissionError):
            await gateway.execute(
                "orders__get_order",
                {"order_id": "O1001"},
            )


@pytest.mark.anyio
async def test_required_server_failure():
    with pytest.raises(RuntimeError):
        async with create_gateway(
            knowledge_source=BrokenTransport(),
            required={"knowledge"},
        ):
            pass


@pytest.mark.anyio
async def test_recover_only_failed_server():
    async with create_gateway(
        knowledge_source=BrokenTransport()
    ) as gateway:

        order_client = gateway.clients["orders"]

        gateway.sources["knowledge"] = knowledge_mcp

        success = await gateway.recover("knowledge")

        assert success is True
        assert gateway.health["knowledge"] == "healthy"
        assert gateway.clients["orders"] is order_client

        result = await gateway.execute(
            "knowledge__search_policy",
            {"query": "退款"},
        )

        assert result["status"] == "ok"


@pytest.mark.anyio
async def test_offline_tools_not_exposed():
    async with create_gateway(
        knowledge_source=BrokenTransport()
    ) as gateway:

        tool_names = {
            tool["function"]["name"]
            for tool in gateway.model_tools()
        }

        assert "orders__get_order" in tool_names
        assert "knowledge__search_policy" not in tool_names


@pytest.mark.anyio
async def test_timeout_is_not_business_failure():
    async with create_gateway() as gateway:

        gateway.clients["orders"] = TimeoutClient()

        result = await gateway.execute(
            "orders__get_order",
            {"order_id": "O1001"},
        )

        assert result["status"] == "outcome_unknown"
        assert gateway.health["orders"] == "unavailable"
