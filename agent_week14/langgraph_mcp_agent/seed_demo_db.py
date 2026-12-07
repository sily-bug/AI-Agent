
"""初始化模拟订单数据库。"""

import sqlite3
from pathlib import Path

DB_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "demo_orders.db"
)

SAMPLE_ORDERS = [
    ("O1001", "P100", "已发货", 19900),
    ("O1002", "P200", "待支付", 29900),
    ("O1003", "P100", "已完成", 19900),
    ("O1004", "P300", "已发货", 39900),
    ("O1005", "P200", "待支付", 29900),
]


def initialize_demo_database(
    path: Path = DB_PATH,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                product_id TEXT NOT NULL,
                status TEXT NOT NULL,
                total_cents INTEGER NOT NULL
                    CHECK(total_cents >= 0)
            )
            """
        )

        conn.executemany(
            """
            INSERT OR IGNORE INTO orders
                (order_id, product_id, status, total_cents)
            VALUES (?, ?, ?, ?)
            """,
            SAMPLE_ORDERS,
        )


if __name__ == "__main__":
    initialize_demo_database()
    print(f"模拟订单数据库已就绪：{DB_PATH}")
