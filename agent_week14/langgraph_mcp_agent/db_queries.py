
"""受控、参数化、只读 SQLite 查询。"""

import sqlite3
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

QueryType = Literal[
    "order_by_id",
    "orders_by_status",
]

OrderStatus = Literal[
    "待支付",
    "已发货",
    "已完成",
]

ALLOWED_STATUSES = {
    "待支付",
    "已发货",
    "已完成",
}


class OrderRow(BaseModel):
    order_id: str
    product_id: str
    status: str
    total_cents: int = Field(ge=0)


class DBQueryResult(BaseModel):
    query_type: QueryType
    rows: list[OrderRow]
    row_count: int = Field(ge=0)
    has_more: bool


def query_orders(
    *,
    db_path: Path,
    query_type: QueryType,
    order_id: str | None = None,
    status: OrderStatus | None = None,
    limit: int = 5,
) -> DBQueryResult:
    # 1. 限定允许执行的查询类型
    if query_type not in (
        "order_by_id",
        "orders_by_status",
    ):
        raise ValueError("不支持的查询类型")

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= 10
    ):
        raise ValueError("limit 必须为 1～10 的整数")

    # 2. 校验每种查询所需的业务参数
    if query_type == "order_by_id":
        if (
            not isinstance(order_id, str)
            or not order_id.strip()
            or len(order_id) > 64
        ):
            raise ValueError(
                "order_id 必须为 1～64 字符的非空字符串"
            )
    else:
        if status not in ALLOWED_STATUSES:
            raise ValueError(
                "status 必须是允许的订单状态"
            )

    # 3. 确认数据库文件存在
    path = Path(db_path).resolve()

    if not path.is_file():
        raise FileNotFoundError(
            "数据库不存在，请先运行初始化脚本："
            + path.name
        )

    # 4. 通过 SQLite URI 使用只读模式
    uri = path.as_uri() + "?mode=ro"

    conn: sqlite3.Connection | None = None

    try:
        conn = sqlite3.connect(
            uri,
            uri=True,
            timeout=2.0,
        )

        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")

        # 5. 使用服务端固定的 SQL 模板
        if query_type == "order_by_id":
            cursor = conn.execute(
                """
                SELECT
                    order_id,
                    product_id,
                    status,
                    total_cents
                FROM orders
                WHERE order_id = ?
                """,
                (order_id,),
            )
            records = cursor.fetchall()

        else:
            cursor = conn.execute(
                """
                SELECT
                    order_id,
                    product_id,
                    status,
                    total_cents
                FROM orders
                WHERE status = ?
                ORDER BY order_id
                LIMIT ?
                """,
                (status, limit + 1),
            )
            records = cursor.fetchall()

    except sqlite3.Error as exc:
        raise RuntimeError(
            "数据库只读查询失败，请检查数据库文件及表结构"
        ) from exc

    finally:
        if conn is not None:
            conn.close()

    # 6. 封装结构化结果
    visible = records[:limit]

    rows = [
        OrderRow(**dict(row))
        for row in visible
    ]

    return DBQueryResult(
        query_type=query_type,
        rows=rows,
        row_count=len(rows),
        has_more=len(records) > limit,
    )
