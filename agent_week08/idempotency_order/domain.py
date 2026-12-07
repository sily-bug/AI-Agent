
from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


class IdempotencyConflict(ValueError):
    pass


class ApprovalRequired(PermissionError):
    pass


@dataclass(frozen=True)
class ApplyResult:
    outcome: str
    revision: int


# ============================================================
# 1. 数据库表结构
# ============================================================

def initialize(db: Path) -> None:
    db = Path(db)
    db.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(db, timeout=15)) as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY NOT NULL,
            address TEXT NOT NULL,
            revision INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS approvals (
            operation_id TEXT PRIMARY KEY NOT NULL,
            thread_id TEXT NOT NULL,
            order_id TEXT NOT NULL,
            new_address TEXT NOT NULL,
            reviewer_id TEXT NOT NULL,
            decision TEXT NOT NULL
                CHECK(decision IN ('approve', 'reject'))
        );

        CREATE TABLE IF NOT EXISTS applied_operations (
            operation_id TEXT PRIMARY KEY NOT NULL,
            thread_id TEXT NOT NULL,
            order_id TEXT NOT NULL,
            new_address TEXT NOT NULL,
            resulting_revision INTEGER NOT NULL
        );
        """)


# ============================================================
# 2. 模拟 Day 4 已经完成可信人工审批
#
# 仅用于本地教学数据准备。
# 不得将此函数直接暴露为生产审批 API。
# ============================================================

def seed_demo_approval(
    db: Path,
    operation_id: str,
    thread_id: str,
    order_id: str,
    new_address: str,
) -> None:

    if not all((
        operation_id,
        thread_id,
        order_id,
        new_address,
    )):
        raise ValueError("empty_business_identifier")

    initialize(db)

    with closing(sqlite3.connect(db, timeout=15)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO orders(
                    order_id, address, revision
                )
                VALUES (?, ?, 0)
                ON CONFLICT(order_id) DO NOTHING
                """,
                (order_id, "原地址"),
            )

            conn.execute(
                """
                INSERT INTO approvals(
                    operation_id,
                    thread_id,
                    order_id,
                    new_address,
                    reviewer_id,
                    decision
                )
                VALUES (?, ?, ?, ?, 'demo-reviewer', 'approve')
                """,
                (
                    operation_id,
                    thread_id,
                    order_id,
                    new_address,
                ),
            )


def get_approved_intent(
    db: Path,
    operation_id: str,
):
    with closing(sqlite3.connect(db, timeout=15)) as conn:
        return conn.execute(
            """
            SELECT thread_id, order_id, new_address, decision
            FROM approvals
            WHERE operation_id = ?
            """,
            (operation_id,),
        ).fetchone()


# ============================================================
# 3. 核心：具备幂等保护的订单写入
# ============================================================

def apply_approved_change(
    db: Path,
    *,
    operation_id: str,
    thread_id: str,
    order_id: str,
    new_address: str,
    fail_before_commit: bool = False,
) -> ApplyResult:

    if not all((
        operation_id,
        thread_id,
        order_id,
        new_address,
    )):
        raise ValueError("empty_business_identifier")

    with closing(
        sqlite3.connect(
            db,
            timeout=15,
            isolation_level=None,
        )
    ) as conn:

        # 提前获取写事务，避免查询与修改之间出现竞争
        conn.execute("BEGIN IMMEDIATE")

        try:
            # 第一步：检查该业务操作是否已经执行过
            old = conn.execute(
                """
                SELECT
                    thread_id,
                    order_id,
                    new_address,
                    resulting_revision
                FROM applied_operations
                WHERE operation_id = ?
                """,
                (operation_id,),
            ).fetchone()

            if old is not None:
                # 同一幂等键不得对应另一笔业务操作
                if old[:3] != (
                    thread_id,
                    order_id,
                    new_address,
                ):
                    raise IdempotencyConflict(
                        "same_key_different_operation"
                    )

                conn.commit()

                # 返回之前的业务结果，不再次修改订单
                return ApplyResult(
                    "already_applied",
                    old[3],
                )

            # 第二步：校验可信审批记录
            approval = conn.execute(
                """
                SELECT
                    thread_id,
                    order_id,
                    new_address,
                    decision
                FROM approvals
                WHERE operation_id = ?
                """,
                (operation_id,),
            ).fetchone()

            if approval != (
                thread_id,
                order_id,
                new_address,
                "approve",
            ):
                raise ApprovalRequired(
                    "approval_missing_or_mismatched"
                )

            # 第三步：执行真实的业务修改
            updated = conn.execute(
                """
                UPDATE orders
                SET address = ?,
                    revision = revision + 1
                WHERE order_id = ?
                """,
                (new_address, order_id),
            )

            if updated.rowcount != 1:
                raise ValueError("order_not_found")

            revision = conn.execute(
                """
                SELECT revision
                FROM orders
                WHERE order_id = ?
                """,
                (order_id,),
            ).fetchone()[0]

            # 模拟事务尚未提交时发生异常
            if fail_before_commit:
                raise RuntimeError(
                    "simulated_failure_before_commit"
                )

            # 第四步：保存已经执行的业务操作记录
            conn.execute(
                """
                INSERT INTO applied_operations(
                    operation_id,
                    thread_id,
                    order_id,
                    new_address,
                    resulting_revision
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    operation_id,
                    thread_id,
                    order_id,
                    new_address,
                    revision,
                ),
            )

            # 第五步：统一提交订单修改和操作记录
            conn.commit()

            return ApplyResult(
                "applied",
                revision,
            )

        except BaseException:
            conn.rollback()
            raise


# ============================================================
# 4. 查询业务数据库结果
# ============================================================

def get_business_view(
    db: Path,
    operation_id: str,
) -> dict:

    with closing(sqlite3.connect(db, timeout=15)) as conn:
        approval = conn.execute(
            """
            SELECT order_id
            FROM approvals
            WHERE operation_id = ?
            """,
            (operation_id,),
        ).fetchone()

        if approval is None:
            raise ValueError("unknown_operation")

        order = conn.execute(
            """
            SELECT address, revision
            FROM orders
            WHERE order_id = ?
            """,
            approval,
        ).fetchone()

        count = conn.execute(
            """
            SELECT COUNT(*)
            FROM applied_operations
            WHERE operation_id = ?
            """,
            (operation_id,),
        ).fetchone()[0]

    return {
        "address": order[0],
        "revision": order[1],
        "operation_records": count,
    }
