
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mcp import Client, StdioServerParameters


ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "server.py"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def stdio_params():
    return StdioServerParameters(
        command=sys.executable,
        args=[
            str(SERVER),
            "--transport",
            "stdio",
        ],
    )


@pytest.fixture(scope="module")
def http_url():
    # 为测试选择一个可用的本地端口
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    process = subprocess.Popen(
        [
            sys.executable,
            str(SERVER),
            "--transport",
            "http",
            "--port",
            str(port),
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        deadline = time.monotonic() + 10

        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    "HTTP MCP Server 启动失败"
                )

            try:
                with socket.create_connection(
                    ("127.0.0.1", port),
                    timeout=0.2,
                ):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            raise TimeoutError(
                "HTTP MCP Server 启动超时"
            )

        yield f"http://127.0.0.1:{port}/mcp"

    finally:
        if process.poll() is None:
            process.terminate()

            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@pytest.mark.anyio
async def test_stdio_discovery():
    async with Client(stdio_params()) as client:
        tools = await client.list_tools()

        names = {t.name for t in tools.tools}
        assert "get_order" in names


@pytest.mark.anyio
async def test_stdio_call():
    async with Client(stdio_params()) as client:
        result = await client.call_tool(
            "get_order",
            {"order_id": "O1001"},
        )

        assert result.is_error is False
        assert result.structured_content["status"] == "shipped"


@pytest.mark.anyio
async def test_http_discovery(http_url):
    async with Client(http_url) as client:
        tools = await client.list_tools()

        names = {t.name for t in tools.tools}
        assert "get_order" in names


@pytest.mark.anyio
async def test_http_call(http_url):
    async with Client(http_url) as client:
        result = await client.call_tool(
            "get_order",
            {"order_id": "O1001"},
        )

        assert result.is_error is False
        assert result.structured_content["status"] == "shipped"


@pytest.mark.anyio
async def test_same_business_result(http_url):
    async with Client(stdio_params()) as stdio_client:
        stdio_result = await stdio_client.call_tool(
            "get_order",
            {"order_id": "O1002"},
        )

    async with Client(http_url) as http_client:
        http_result = await http_client.call_tool(
            "get_order",
            {"order_id": "O1002"},
        )

    assert (
        stdio_result.structured_content
        == http_result.structured_content
    )


@pytest.mark.anyio
async def test_http_business_error(http_url):
    async with Client(http_url) as client:
        result = await client.call_tool(
            "get_order",
            {"order_id": "UNKNOWN"},
        )

        assert result.is_error is True
