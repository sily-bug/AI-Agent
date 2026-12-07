
from __future__ import annotations
from langchain_core.runnables import RunnableConfig

import argparse
import json
import sqlite3
import sys

from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, END, StateGraph
from langgraph.types import Command, interrupt


# ============================================================
# 1. State
# ============================================================

class OrderState(TypedDict):
    order_id: str
    new_address: str
    status: str
    decision: str | None


def make_config(thread_id: str) -> dict:
    return {
        "configurable": {
            "thread_id": thread_id
        }
    }


# ============================================================
# 2. 模拟业务数据库
# ============================================================

def init_database(db_path: Path) -> None:
    db_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS task_owners (
                thread_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS order_changes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id TEXT NOT NULL,
                order_id TEXT NOT NULL,
                new_address TEXT NOT NULL
            )
            """
        )


def register_task(
    db_path: Path,
    user_id: str,
    thread_id: str,
) -> None:
    with sqlite3.connect(db_path) as conn:
        try:
            conn.execute(
                """
                INSERT INTO task_owners(thread_id, user_id)
                VALUES (?, ?)
                """,
                (thread_id, user_id),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(
                "task_already_exists"
            ) from exc


def require_owner(
    db_path: Path,
    user_id: str,
    thread_id: str,
) -> None:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT user_id FROM task_owners
            WHERE thread_id = ?
            """,
            (thread_id,),
        ).fetchone()

    if row is None:
        raise ValueError("unknown_task")

    if row[0] != user_id:
        raise PermissionError("access_denied")


def get_changes(
    db_path: Path,
    thread_id: str,
) -> list[dict]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT order_id, new_address
            FROM order_changes
            WHERE thread_id = ?
            ORDER BY id
            """,
            (thread_id,),
        ).fetchall()

    return [
        {
            "order_id": row[0],
            "new_address": row[1],
        }
        for row in rows
    ]


# ============================================================
# 3. LangGraph 工作流
# ============================================================

def build_graph(
    checkpointer: SqliteSaver,
    db_path: Path,
    trace=None,
):
    def draft(state: OrderState) -> dict:
        if trace:
            trace("draft")

        return {
            "status": "drafted"
        }

    def human_approval(state: OrderState) -> dict:
        if trace:
            trace("human_approval")

        # 关键：暂停前不执行任何订单写操作
        decision = interrupt({
            "type": "order_change_approval",
            "order_id": state["order_id"],
            "new_address": state["new_address"],
            "question": "是否批准修改订单？",
        })

        if decision not in ("approve", "reject"):
            raise ValueError("invalid_decision")

        return {
            "decision": decision,
            "status": (
                "approved"
                if decision == "approve"
                else "rejected"
            ),
        }

    def route_decision(state: OrderState) -> str:
        if state["decision"] == "approve":
            return "apply_change"

        return "cancel"

    
    def apply_change(
        state: OrderState,
        config: RunnableConfig,
    ) -> dict:
        if trace:
            trace("apply_change")

        if state["decision"] != "approve":
            raise PermissionError("approval_required")

        thread_id = config["configurable"]["thread_id"]

        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """
                INSERT INTO order_changes(
                    thread_id,
                    order_id,
                    new_address
                )
                VALUES (?, ?, ?)
                """,
                (
                    thread_id,
                    state["order_id"],
                    state["new_address"],
                ),
            )

        return {"status": "completed"}


    def cancel(state: OrderState) -> dict:
        if trace:
            trace("cancel")

        return {
            "status": "rejected"
        }

    builder = StateGraph(OrderState)

    builder.add_node("draft", draft)
    builder.add_node(
        "human_approval",
        human_approval,
    )
    builder.add_node(
        "apply_change",
        apply_change,
    )
    builder.add_node("cancel", cancel)

    builder.add_edge(START, "draft")
    builder.add_edge("draft", "human_approval")

    builder.add_conditional_edges(
        "human_approval",
        route_decision,
        {
            "apply_change": "apply_change",
            "cancel": "cancel",
        },
    )

    builder.add_edge("apply_change", END)
    builder.add_edge("cancel", END)

    return builder.compile(
        checkpointer=checkpointer
    )


# ============================================================
# 4. 查询状态及待审批中断
# ============================================================

def read_snapshot(graph, config) -> dict:
    snapshot = graph.get_state(config)

    if snapshot is None or not snapshot.values:
        raise ValueError("checkpoint_not_found")

    requests = [
        item.value
        for task in snapshot.tasks
        for item in task.interrupts
    ]

    return {
        "status": snapshot.values["status"],
        "order_id": snapshot.values["order_id"],
        "new_address": snapshot.values["new_address"],
        "decision": snapshot.values["decision"],
        "next": list(snapshot.next),
        "pending_approval": bool(requests),
        "approval_requests": requests,
    }


# ============================================================
# 5. 应用入口
# ============================================================

def run(args) -> dict:
    db_path = Path(args.db).resolve()

    if (
        not args.user_id.strip()
        or not args.thread_id.strip()
    ):
        raise ValueError("empty_identity_or_thread")

    init_database(db_path)

    config = make_config(args.thread_id)

    if args.action == "start":
        if not args.order_id or not args.address:
            raise ValueError("missing_order_data")

        register_task(
            db_path,
            args.user_id,
            args.thread_id,
        )

    else:
        require_owner(
            db_path,
            args.user_id,
            args.thread_id,
        )

    with SqliteSaver.from_conn_string(
        str(db_path)
    ) as checkpointer:

        graph = build_graph(
            checkpointer,
            db_path,
        )

        if args.action == "start":
            initial_state = {
                "order_id": args.order_id,
                "new_address": args.address,
                "status": "received",
                "decision": None,
            }

            graph.invoke(
                initial_state,
                config=config,
                durability="sync",
            )

        elif args.action in ("approve", "reject"):
            before = read_snapshot(
                graph, config
            )

            if not before["pending_approval"]:
                raise ValueError(
                    "not_waiting_for_approval"
                )

            graph.invoke(
                Command(resume=args.action),
                config=config,
                durability="sync",
            )

        elif args.action != "inspect":
            raise ValueError("unknown_action")

        state = read_snapshot(
            graph, config
        )

        state["action"] = args.action

        # 演示版写入记录按订单号关联
        # 生产实现应改为稳定的业务操作 ID
        state["changes"] = get_changes(
            db_path,
            args.thread_id,
        )

        return state


# ============================================================
# 6. CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--db",
        default="state/orders.sqlite3",
    )
    parser.add_argument(
        "--user-id",
        required=True,
    )
    parser.add_argument(
        "--thread-id",
        required=True,
    )

    subs = parser.add_subparsers(
        dest="action",
        required=True,
    )

    start = subs.add_parser("start")
    start.add_argument(
        "--order-id",
        required=True,
    )
    start.add_argument(
        "--address",
        required=True,
    )

    subs.add_parser("inspect")
    subs.add_parser("approve")
    subs.add_parser("reject")

    args = parser.parse_args()

    try:
        result = run(args)

        print(
            json.dumps(
                result,
                ensure_ascii=False,
            )
        )

    except (ValueError, PermissionError) as exc:
        print(
            json.dumps(
                {"error": str(exc)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
