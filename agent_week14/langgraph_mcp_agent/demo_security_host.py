
import asyncio
import sys
import tempfile

from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from secure_orders import (
    count_cancel_events,
    initialize_security_db,
    request_cancellation,
    review_cancellation,
)


ROOT = Path(__file__).resolve().parent


async def main() -> None:
    with tempfile.TemporaryDirectory(
        prefix="day5_secure_"
    ) as tmp:
        db_path = Path(tmp) / "security.db"
        initialize_security_db(db_path)

        params = StdioServerParameters(
            command=sys.executable,
            args=[
                str(ROOT / "secure_mcp_server.py")
            ],
            env={
                "PYTHONIOENCODING": "utf-8",
                "DAY5_TRUSTED_ACTOR": "alice",
                "DAY5_DB_PATH": str(db_path),
            },
        )

        async with stdio_client(
            params
        ) as (read, write):

            async with ClientSession(
                read, write
            ) as session:
                await session.initialize()

                tools = (
                    await session.list_tools()
                ).tools

                print(
                    "可用工具:",
                    [t.name for t in tools],
                )

                own = await session.call_tool(
                    "secure_get_order",
                    arguments={
                        "order_id": "O1001"
                    },
                )

                denied = await session.call_tool(
                    "secure_get_order",
                    arguments={
                        "order_id": "O2001"
                    },
                )

                print(
                    "Alice 查询本人订单:",
                    own.structuredContent,
                )

                print(
                    "Alice 越权读取被拒绝:",
                    denied.isError,
                )

                approval_id = request_cancellation(
                    db_path,
                    "alice",
                    "O1001",
                )

                print(
                    "申请状态: pending，订单尚未取消"
                )

                answer = input(
                    "模拟审批员：输入 APPROVE 批准，"
                    "其他内容拒绝："
                ).strip()

                approved = answer == "APPROVE"

                review_cancellation(
                    db_path,
                    approval_id,
                    "reviewer",
                    approve=approved,
                )

                if not approved:
                    print(
                        "审批拒绝：Host 不发送敏感"
                        " MCP 工具调用"
                    )
                    return

                result = await session.call_tool(
                    "secure_cancel_order",
                    arguments={
                        "order_id": "O1001",
                        "approval_id": approval_id,
                    },
                )

                print(
                    "批准后执行成功:",
                    not result.isError,
                    result.structuredContent,
                )

                repeated = await session.call_tool(
                    "secure_cancel_order",
                    arguments={
                        "order_id": "O1001",
                        "approval_id": approval_id,
                    },
                )

                print(
                    "重复调用被拒绝:",
                    repeated.isError,
                )

                print(
                    "取消操作审计记录数:",
                    count_cancel_events(
                        db_path,
                        "O1001",
                    ),
                )


if __name__ == "__main__":
    asyncio.run(main())
