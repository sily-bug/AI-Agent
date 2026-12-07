
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from secure_orders import (
    count_cancel_events,
    get_order,
    initialize_security_db,
    request_cancellation,
    review_cancellation,
)


ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "secure_mcp_server.py"


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "mcp_auth.db"
    initialize_security_db(path)
    return path


def parameters(
    db: Path,
    actor: str | None = "alice",
) -> StdioServerParameters:
    env = {
        "DAY5_DB_PATH": str(db),
        "PYTHONIOENCODING": "utf-8",
    }

    if actor is not None:
        env["DAY5_TRUSTED_ACTOR"] = actor

    return StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER)],
        env=env,
    )


@pytest.mark.asyncio
async def test_tool_discovery(db):
    async with stdio_client(
        parameters(db)
    ) as (read, write):
        async with ClientSession(
            read, write
        ) as session:
            await session.initialize()

            tools = (
                await session.list_tools()
            ).tools

            names = {t.name for t in tools}

            assert {
                "secure_get_order",
                "secure_cancel_order",
            } <= names

            assert "review_cancellation" not in names


@pytest.mark.asyncio
async def test_authenticated_user_can_read_own_order(db):
    async with stdio_client(
        parameters(db, "alice")
    ) as (read, write):
        async with ClientSession(
            read, write
        ) as session:
            await session.initialize()

            result = await session.call_tool(
                "secure_get_order",
                arguments={"order_id": "O1001"},
            )

            assert result.isError is False
            assert (
                result.structuredContent["order_id"]
                == "O1001"
            )


@pytest.mark.asyncio
async def test_unauthorized_user_cannot_read_other_order(db):
    async with stdio_client(
        parameters(db, "alice")
    ) as (read, write):
        async with ClientSession(
            read, write
        ) as session:
            await session.initialize()

            result = await session.call_tool(
                "secure_get_order",
                arguments={"order_id": "O2001"},
            )

            assert result.isError is True
            assert result.structuredContent is None


@pytest.mark.asyncio
async def test_missing_trusted_identity_is_denied(db):
    async with stdio_client(
        parameters(db, None)
    ) as (read, write):
        async with ClientSession(
            read, write
        ) as session:
            await session.initialize()

            result = await session.call_tool(
                "secure_get_order",
                arguments={"order_id": "O1001"},
            )

            assert result.isError is True


@pytest.mark.asyncio
async def test_cancel_requires_approved_matching_request(db):
    approval = request_cancellation(
        db, "alice", "O1001"
    )

    async with stdio_client(
        parameters(db, "alice")
    ) as (read, write):
        async with ClientSession(
            read, write
        ) as session:
            await session.initialize()

            pending = await session.call_tool(
                "secure_cancel_order",
                arguments={
                    "order_id": "O1001",
                    "approval_id": approval,
                },
            )

            assert pending.isError is True

            review_cancellation(
                db,
                approval,
                "reviewer",
                approve=True,
            )

            done = await session.call_tool(
                "secure_cancel_order",
                arguments={
                    "order_id": "O1001",
                    "approval_id": approval,
                },
            )

            assert done.isError is False
            assert (
                done.structuredContent["status"]
                == "已取消"
            )

            again = await session.call_tool(
                "secure_cancel_order",
                arguments={
                    "order_id": "O1001",
                    "approval_id": approval,
                },
            )

            assert again.isError is True
            assert count_cancel_events(db, "O1001") == 1


@pytest.mark.asyncio
async def test_approval_cannot_be_applied_to_other_order(db):
    approval = request_cancellation(
        db, "alice", "O1001"
    )

    review_cancellation(
        db,
        approval,
        "reviewer",
        approve=True,
    )

    async with stdio_client(
        parameters(db, "bob")
    ) as (read, write):
        async with ClientSession(
            read, write
        ) as session:
            await session.initialize()

            result = await session.call_tool(
                "secure_cancel_order",
                arguments={
                    "order_id": "O2001",
                    "approval_id": approval,
                },
            )

            assert result.isError is True

    assert get_order(
        db, "bob", "O2001"
    ).status == "待支付"
