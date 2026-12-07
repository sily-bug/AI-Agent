
import os
import sqlite3

from pathlib import Path
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import Field

from secure_orders import (
    CancelResult,
    OrderView,
    SecurityError,
    cancel_order,
    get_order,
)


mcp = FastMCP("day5-secure-orders")


def _trusted_context() -> tuple[Path, str]:
    actor = os.environ.get(
        "DAY5_TRUSTED_ACTOR", ""
    ).strip()

    db_raw = os.environ.get(
        "DAY5_DB_PATH", ""
    ).strip()

    if not actor or not db_raw:
        raise ToolError(
            "缺少可信身份或数据库配置"
        )

    return Path(db_raw), actor


@mcp.tool()
def secure_get_order(
    order_id: Annotated[
        str,
        Field(
            min_length=1,
            max_length=64,
            description="要查询的订单编号",
        ),
    ],
) -> OrderView:
    """查询当前受信任用户有权访问的订单。"""

    path, actor = _trusted_context()

    try:
        return get_order(path, actor, order_id)

    except SecurityError as exc:
        raise ToolError(str(exc)) from exc

    except (OSError, sqlite3.Error) as exc:
        raise ToolError(
            "订单数据服务不可用"
        ) from exc


@mcp.tool()
def secure_cancel_order(
    order_id: Annotated[
        str,
        Field(
            min_length=1,
            max_length=64,
            description="拟取消的订单编号",
        ),
    ],
    approval_id: Annotated[
        str,
        Field(
            min_length=10,
            description="由可信Host审批流程注入的审批标识",
        ),
    ],
) -> CancelResult:
    """需有效人工批准才能取消本人待支付订单。"""

    path, actor = _trusted_context()

    try:
        return cancel_order(
            path,
            actor,
            order_id,
            approval_id,
        )

    except SecurityError as exc:
        raise ToolError(str(exc)) from exc

    except (OSError, sqlite3.Error) as exc:
        raise ToolError(
            "订单数据服务不可用"
        ) from exc


if __name__ == "__main__":
    mcp.run(transport="stdio")
