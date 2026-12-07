
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp_reliability import (
    ServerSpec,
    call_one,
    discover_all,
)


ROOT = Path(__file__).resolve().parents[1]

MAIN = ServerSpec(
    "enterprise",
    ROOT / "server.py",
)

DIAGNOSTIC = ServerSpec(
    "diagnostics",
    ROOT / "diagnostic_server.py",
)

DOWN = ServerSpec(
    "offline",
    ROOT / "missing_server_for_test.py",
)


@pytest.mark.asyncio
async def test_one_broken_server_does_not_hide_healthy_tools():
    results = await discover_all(
        [MAIN, DOWN, DIAGNOSTIC]
    )

    by_name = {
        item.server: item
        for item in results
    }

    assert by_name["enterprise"].status == "ready"

    assert (
        "search_files"
        in by_name["enterprise"].tool_names
    )

    assert by_name["diagnostics"].status == "ready"

    assert by_name["offline"].status != "ready"


@pytest.mark.asyncio
async def test_business_success_is_not_error():
    result = await call_one(
        MAIN,
        "get_order_status",
        {"order_id": "O1001"},
    )

    assert result.status == "ok"
    assert result.data["status"] == "已发货"


@pytest.mark.asyncio
async def test_tool_failure_is_not_connection_failure():
    result = await call_one(
        DIAGNOSTIC,
        "known_failure",
        {},
    )

    assert result.status == "tool_error"
    assert result.error_code == "TOOL_EXECUTION_FAILED"


@pytest.mark.asyncio
async def test_slow_tool_is_classified_as_timeout():
    result = await call_one(
        DIAGNOSTIC,
        "slow_echo",
        {"delay_seconds": 1.0},
        call_seconds=0.2,
    )

    assert result.status == "timeout"


@pytest.mark.asyncio
async def test_missing_server_is_unavailable():
    result = await call_one(
        DOWN,
        "ping",
        {},
    )

    assert result.status == "unavailable"
