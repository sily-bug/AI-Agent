
from __future__ import annotations

import secrets
import sqlite3
import time

from contextlib import contextmanager, closing
from pathlib import Path
from typing import Iterator

from pydantic import BaseModel, Field


class SecurityError(Exception):
    """预期的业务授权或审批错误。"""


class OrderView(BaseModel):
    order_id: str
    status: str
    amount_cents: int = Field(ge=0)


class CancelResult(BaseModel):
    order_id: str
    status: str
    executed: bool


@contextmanager
def _write_connection(
    path: Path,
) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(path, timeout=3.0)
    conn.row_factory = sqlite3.Row

    try:
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize_security_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with _write_connection(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS principals (
                actor_id TEXT PRIMARY KEY,
                role TEXT NOT NULL
                    CHECK(role IN ('customer','reviewer'))
            );

            CREATE TABLE IF NOT EXISTS secure_orders (
                order_id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL
                    REFERENCES principals(actor_id),
                status TEXT NOT NULL,
                amount_cents INTEGER NOT NULL
                    CHECK(amount_cents >= 0)
            );

            CREATE TABLE IF NOT EXISTS approvals (
                approval_id TEXT PRIMARY KEY,
                requester_id TEXT NOT NULL,
                action TEXT NOT NULL,
                target_order_id TEXT NOT NULL,
                decision TEXT NOT NULL
                    CHECK(decision IN (
                        'pending','approved','rejected'
                    )),
                reviewer_id TEXT,
                expires_at INTEGER NOT NULL,
                used_at INTEGER
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor_id TEXT NOT NULL,
                action TEXT NOT NULL,
                order_id TEXT NOT NULL,
                approval_id TEXT NOT NULL,
                executed_at INTEGER NOT NULL
            );
            """
        )

        conn.executemany(
            """
            INSERT OR IGNORE INTO principals(
                actor_id, role
            ) VALUES (?,?)
            """,
            [
                ("alice", "customer"),
                ("bob", "customer"),
                ("reviewer", "reviewer"),
            ],
        )

        conn.executemany(
            """
            INSERT OR IGNORE INTO secure_orders(
                order_id, owner_id, status, amount_cents
            ) VALUES (?,?,?,?)
            """,
            [
                ("O1001", "alice", "待支付", 19900),
                ("O1003", "alice", "已发货", 29900),
                ("O2001", "bob", "待支付", 39900),
            ],
        )


def _require_role(
    conn: sqlite3.Connection,
    actor_id: str,
    role: str,
) -> None:
    record = conn.execute(
        "SELECT role FROM principals WHERE actor_id=?",
        (actor_id,),
    ).fetchone()

    if record is None or record["role"] != role:
        raise SecurityError("未通过身份或角色授权检查")


def _owned_order(
    conn: sqlite3.Connection,
    actor_id: str,
    order_id: str,
) -> sqlite3.Row:
    record = conn.execute(
        """
        SELECT order_id, status, amount_cents
        FROM secure_orders
        WHERE order_id=? AND owner_id=?
        """,
        (order_id, actor_id),
    ).fetchone()

    if record is None:
        raise SecurityError("订单不存在或无权访问")

    return record


def get_order(
    path: Path,
    actor_id: str,
    order_id: str,
) -> OrderView:
    uri = path.resolve().as_uri() + "?mode=ro"

    with closing(
        sqlite3.connect(uri, uri=True)
    ) as conn:
        conn.row_factory = sqlite3.Row
        _require_role(conn, actor_id, "customer")

        record = _owned_order(
            conn, actor_id, order_id
        )

        return OrderView(**dict(record))


def request_cancellation(
    path: Path,
    actor_id: str,
    order_id: str,
    *,
    ttl_seconds: int = 600,
) -> str:
    """仅由受信任 Host 调用：创建待审批申请。"""

    if not 1 <= ttl_seconds <= 3600:
        raise ValueError("ttl_seconds 必须为 1～3600")

    approval_id = secrets.token_urlsafe(24)

    with _write_connection(path) as conn:
        _require_role(conn, actor_id, "customer")

        order = _owned_order(
            conn, actor_id, order_id
        )

        if order["status"] != "待支付":
            raise SecurityError(
                "当前订单状态不允许取消"
            )

        conn.execute(
            """
            INSERT INTO approvals(
                approval_id, requester_id, action,
                target_order_id, decision, expires_at
            ) VALUES (?,?,?,?,?,?)
            """,
            (
                approval_id,
                actor_id,
                "cancel_order",
                order_id,
                "pending",
                int(time.time()) + ttl_seconds,
            ),
        )

    return approval_id


def review_cancellation(
    path: Path,
    approval_id: str,
    reviewer_id: str,
    *,
    approve: bool,
) -> None:
    """仅由可信审批入口调用，不暴露为 MCP Tool。"""

    with _write_connection(path) as conn:
        _require_role(conn, reviewer_id, "reviewer")

        request = conn.execute(
            """
            SELECT requester_id, decision, expires_at
            FROM approvals
            WHERE approval_id=?
            """,
            (approval_id,),
        ).fetchone()

        if request is None or request["decision"] != "pending":
            raise SecurityError(
                "审批请求不存在或已被处理"
            )

        if request["requester_id"] == reviewer_id:
            raise SecurityError(
                "不能自行审批本人的操作"
            )

        if request["expires_at"] <= int(time.time()):
            raise SecurityError("审批请求已过期")

        conn.execute(
            """
            UPDATE approvals
            SET decision=?, reviewer_id=?
            WHERE approval_id=? AND decision='pending'
            """,
            (
                "approved" if approve else "rejected",
                reviewer_id,
                approval_id,
            ),
        )


def cancel_order(
    path: Path,
    actor_id: str,
    order_id: str,
    approval_id: str,
) -> CancelResult:
    """在同一事务中验证并消费审批、更新订单。"""

    with _write_connection(path) as conn:
        conn.execute("BEGIN IMMEDIATE")

        _require_role(conn, actor_id, "customer")

        order = _owned_order(
            conn, actor_id, order_id
        )

        if order["status"] != "待支付":
            raise SecurityError(
                "当前订单状态不允许取消"
            )

        approval = conn.execute(
            """
            SELECT approval_id
            FROM approvals
            WHERE approval_id=?
              AND requester_id=?
              AND action='cancel_order'
              AND target_order_id=?
              AND decision='approved'
              AND used_at IS NULL
              AND expires_at>?
            """,
            (
                approval_id,
                actor_id,
                order_id,
                int(time.time()),
            ),
        ).fetchone()

        if approval is None:
            raise SecurityError(
                "审批未通过、已过期、已使用或与操作不匹配"
            )

        updated = conn.execute(
            """
            UPDATE secure_orders
            SET status='已取消'
            WHERE order_id=?
              AND owner_id=?
              AND status='待支付'
            """,
            (order_id, actor_id),
        )

        if updated.rowcount != 1:
            raise SecurityError("订单状态已发生变化")

        used = conn.execute(
            """
            UPDATE approvals SET used_at=?
            WHERE approval_id=? AND used_at IS NULL
            """,
            (int(time.time()), approval_id),
        )

        if used.rowcount != 1:
            raise SecurityError("审批不能重复使用")

        conn.execute(
            """
            INSERT INTO audit_log(
                actor_id, action, order_id,
                approval_id, executed_at
            ) VALUES (?,?,?,?,?)
            """,
            (
                actor_id,
                "cancel_order",
                order_id,
                approval_id,
                int(time.time()),
            ),
        )

    return CancelResult(
        order_id=order_id,
        status="已取消",
        executed=True,
    )


def count_cancel_events(
    path: Path,
    order_id: str,
) -> int:
    uri = path.resolve().as_uri() + "?mode=ro"

    with closing(
        sqlite3.connect(uri, uri=True)
    ) as conn:
        return conn.execute(
            """
            SELECT COUNT(*)
            FROM audit_log
            WHERE action='cancel_order'
              AND order_id=?
            """,
            (order_id,),
        ).fetchone()[0]
