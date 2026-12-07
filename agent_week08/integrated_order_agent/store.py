
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


class BusinessConflict(Exception):
    pass


class AccessDenied(Exception):
    pass


@contextmanager
def transaction(db: Path, immediate=False):
    conn = sqlite3.connect(db, timeout=15)

    try:
        if immediate:
            conn.execute("BEGIN IMMEDIATE")

        yield conn
        conn.commit()

    except BaseException:
        conn.rollback()
        raise

    finally:
        conn.close()


class Store:
    def __init__(self, root: str | Path):
        root = Path(root).resolve()
        root.mkdir(parents=True, exist_ok=True)

        self.business = root / "business.sqlite3"
        self.checkpoints = root / "checkpoints.sqlite3"
        self.notifications = root / "notifications.sqlite3"

        self.setup()

    def setup(self):
        with transaction(self.business) as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY NOT NULL,
                role TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY NOT NULL,
                address TEXT NOT NULL,
                revision INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS tasks (
                thread_id TEXT PRIMARY KEY NOT NULL,
                operation_id TEXT UNIQUE NOT NULL,
                owner_id TEXT NOT NULL,
                approver_id TEXT NOT NULL,
                order_id TEXT NOT NULL,
                new_address TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS approvals (
                thread_id TEXT PRIMARY KEY NOT NULL,
                reviewer_id TEXT NOT NULL,
                decision TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS applied_operations (
                operation_id TEXT PRIMARY KEY NOT NULL,
                thread_id TEXT UNIQUE NOT NULL,
                order_id TEXT NOT NULL,
                new_address TEXT NOT NULL,
                revision INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS outbox (
                event_id TEXT PRIMARY KEY NOT NULL,
                thread_id TEXT UNIQUE NOT NULL,
                payload TEXT NOT NULL,
                status TEXT NOT NULL
            );
            """)

            conn.executemany(
                "INSERT OR IGNORE INTO users VALUES (?, ?)",
                [
                    ("alice", "customer"),
                    ("bob", "customer"),
                    ("reviewer1", "reviewer"),
                    ("reviewer2", "reviewer"),
                ],
            )

        with transaction(self.notifications) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS deliveries (
                    event_id TEXT PRIMARY KEY NOT NULL,
                    payload TEXT NOT NULL
                )
            """)

    def role(self, user_id):
        with transaction(self.business) as conn:
            row = conn.execute(
                "SELECT role FROM users WHERE user_id=?",
                (user_id,),
            ).fetchone()

        return row[0] if row else None

    def task(self, thread_id):
        with transaction(self.business) as conn:
            return conn.execute(
                """
                SELECT owner_id, approver_id,
                       operation_id, order_id, new_address
                FROM tasks WHERE thread_id=?
                """,
                (thread_id,),
            ).fetchone()

    def create_task(self, owner, order_id, address):
        thread_id = str(uuid4())
        operation_id = str(uuid4())

        with transaction(self.business, immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO orders(order_id, address, revision)
                VALUES (?, '原地址', 0)
                ON CONFLICT(order_id) DO NOTHING
                """,
                (order_id,),
            )

            conn.execute(
                """
                INSERT INTO tasks
                (thread_id, operation_id, owner_id,
                 approver_id, order_id, new_address)
                VALUES (?, ?, ?, 'reviewer1', ?, ?)
                """,
                (
                    thread_id,
                    operation_id,
                    owner,
                    order_id,
                    address,
                ),
            )

        return thread_id, operation_id

    def approval(self, thread_id):
        with transaction(self.business) as conn:
            return conn.execute(
                """
                SELECT reviewer_id, decision
                FROM approvals WHERE thread_id=?
                """,
                (thread_id,),
            ).fetchone()

    def save_approval(self, thread_id, reviewer, decision):
        with transaction(self.business, immediate=True) as conn:
            task = conn.execute(
                "SELECT approver_id FROM tasks WHERE thread_id=?",
                (thread_id,),
            ).fetchone()

            if task is None or task[0] != reviewer:
                raise AccessDenied("not_assigned_reviewer")

            old = conn.execute(
                """
                SELECT reviewer_id, decision
                FROM approvals WHERE thread_id=?
                """,
                (thread_id,),
            ).fetchone()

            if old is not None:
                if old != (reviewer, decision):
                    raise BusinessConflict("approval_conflict")
                return

            conn.execute(
                """
                INSERT INTO approvals VALUES (?, ?, ?)
                """,
                (thread_id, reviewer, decision),
            )

    def apply_change(self, thread_id, state):
        """
        同一事务内完成：
        1. 审批验证
        2. 幂等操作检查
        3. 订单修改
        4. 操作记录
        5. Outbox 事件
        """
        with transaction(self.business, immediate=True) as conn:
            task = conn.execute(
                """
                SELECT operation_id, approver_id,
                       order_id, new_address
                FROM tasks WHERE thread_id=?
                """,
                (thread_id,),
            ).fetchone()

            if task is None:
                raise AccessDenied("unknown_task")

            op_id, reviewer, order_id, address = task

            if (
                state["operation_id"] != op_id
                or state["order_id"] != order_id
                or state["new_address"] != address
                or state["decision"] != "approve"
            ):
                raise AccessDenied("state_mismatch")

            approval = conn.execute(
                """
                SELECT reviewer_id, decision
                FROM approvals WHERE thread_id=?
                """,
                (thread_id,),
            ).fetchone()

            if approval != (reviewer, "approve"):
                raise AccessDenied("approval_required")

            role = conn.execute(
                "SELECT role FROM users WHERE user_id=?",
                (reviewer,),
            ).fetchone()

            if role != ("reviewer",):
                raise AccessDenied("reviewer_role_required")

            old = conn.execute(
                """
                SELECT thread_id, order_id,
                       new_address, revision
                FROM applied_operations
                WHERE operation_id=?
                """,
                (op_id,),
            ).fetchone()

            if old is not None:
                if old[:3] != (
                    thread_id, order_id, address
                ):
                    raise BusinessConflict(
                        "idempotency_conflict"
                    )
                return old[3], "already_applied"

            conn.execute(
                """
                UPDATE orders
                SET address=?, revision=revision+1
                WHERE order_id=?
                """,
                (address, order_id),
            )

            revision = conn.execute(
                "SELECT revision FROM orders WHERE order_id=?",
                (order_id,),
            ).fetchone()[0]

            conn.execute(
                """
                INSERT INTO applied_operations
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    op_id, thread_id,
                    order_id, address, revision,
                ),
            )

            event_id = "notify:" + op_id
            payload = json.dumps(
                {
                    "event_id": event_id,
                    "order_id": order_id,
                    "address": address,
                },
                ensure_ascii=False,
                sort_keys=True,
            )

            conn.execute(
                """
                INSERT INTO outbox
                VALUES (?, ?, ?, 'pending')
                """,
                (event_id, thread_id, payload),
            )

            return revision, "applied"

    def business_view(self, thread_id):
        task = self.task(thread_id)
        if task is None:
            raise ValueError("unknown_task")

        op_id = task[2]
        order_id = task[3]

        with transaction(self.business) as conn:
            order = conn.execute(
                """
                SELECT address, revision
                FROM orders WHERE order_id=?
                """,
                (order_id,),
            ).fetchone()

            count = conn.execute(
                """
                SELECT COUNT(*) FROM applied_operations
                WHERE operation_id=?
                """,
                (op_id,),
            ).fetchone()[0]

            outbox = conn.execute(
                """
                SELECT status FROM outbox WHERE thread_id=?
                """,
                (thread_id,),
            ).fetchone()

        return {
            "address": order[0],
            "revision": order[1],
            "operation_records": count,
            "notification_status": (
                outbox[0] if outbox else "none"
            ),
        }

    def provider_count(self, thread_id):
        task = self.task(thread_id)
        event_id = "notify:" + task[2]

        with transaction(self.notifications) as conn:
            return conn.execute(
                """
                SELECT COUNT(*) FROM deliveries
                WHERE event_id=?
                """,
                (event_id,),
            ).fetchone()[0]

    def dispatch(self, thread_id, fail_after_send=False):
        with transaction(self.business) as conn:
            row = conn.execute(
                """
                SELECT event_id, payload, status
                FROM outbox WHERE thread_id=?
                """,
                (thread_id,),
            ).fetchone()

        if row is None:
            raise BusinessConflict("no_notification_event")

        event_id, payload, status = row

        if status == "sent":
            return "already_sent"

        # 模拟独立的外部通知服务
        # 它有自己的 SQLite 数据库与事务
        with transaction(self.notifications, immediate=True) as conn:
            old = conn.execute(
                """
                SELECT payload FROM deliveries
                WHERE event_id=?
                """,
                (event_id,),
            ).fetchone()

            if old is None:
                conn.execute(
                    "INSERT INTO deliveries VALUES (?, ?)",
                    (event_id, payload),
                )
            elif old[0] != payload:
                raise BusinessConflict(
                    "notification_payload_conflict"
                )

        # 模拟：通知服务已收到，但本地没有收到确认
        if fail_after_send:
            raise RuntimeError(
                "simulated_lost_notification_ack"
            )

        with transaction(self.business, immediate=True) as conn:
            conn.execute(
                """
                UPDATE outbox SET status='sent'
                WHERE event_id=? AND status='pending'
                """,
                (event_id,),
            )

        return "sent"
