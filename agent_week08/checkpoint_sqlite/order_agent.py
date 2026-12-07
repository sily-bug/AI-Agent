
from __future__ import annotations

import argparse
import json
import operator
import sqlite3
import sys

from contextlib import closing
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, END, StateGraph


# ============================================================
# 1. 业务状态
# ============================================================

class OrderState(TypedDict):
    order_id: str
    new_address: str
    status: str
    events: Annotated[list[str], operator.add]


def config_for(thread_id: str) -> dict:
    return {
        "configurable": {
            "thread_id": thread_id
        }
    }


# ============================================================
# 2. 工作流定义
# ============================================================

def build_graph(
    checkpointer: SqliteSaver,
    *,
    simulate_failure: bool = False,
):
    def create_draft(state: OrderState) -> dict:
        return {
            "status": "drafted",
            "events": [
                f"draft_created:{state['order_id']}"
            ],
        }

    def prepare_review(state: OrderState) -> dict:
        if simulate_failure:
            raise RuntimeError(
                "simulated_review_failure"
            )

        return {
            "status": "review_pending",
            "events": ["review_prepared"],
        }

    builder = StateGraph(OrderState)

    builder.add_node("create_draft", create_draft)
    builder.add_node("prepare_review", prepare_review)

    builder.add_edge(START, "create_draft")
    builder.add_edge("create_draft", "prepare_review")
    builder.add_edge("prepare_review", END)

    return builder.compile(
        checkpointer=checkpointer
    )


# ============================================================
# 3. 应用层任务归属表
#    注意：这不是身份认证系统
# ============================================================

def init_owner_table(db_path: Path) -> None:
    db_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS task_owners ("
            "thread_id TEXT PRIMARY KEY, "
            "user_id TEXT NOT NULL)"
        )
        conn.commit()


def register_owner(
    db_path: Path,
    user_id: str,
    thread_id: str,
) -> None:
    init_owner_table(db_path)

    with closing(sqlite3.connect(db_path)) as conn:
        try:
            conn.execute(
                "INSERT INTO task_owners "
                "(thread_id, user_id) VALUES (?, ?)",
                (thread_id, user_id),
            )
            conn.commit()
        except sqlite3.IntegrityError as exc:
            raise ValueError(
                "task_already_exists"
            ) from exc


def require_owner(
    db_path: Path,
    user_id: str,
    thread_id: str,
) -> None:
    init_owner_table(db_path)

    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute(
            "SELECT user_id FROM task_owners "
            "WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()

    if row is None:
        raise ValueError("unknown_thread_id")

    if row[0] != user_id:
        raise PermissionError("not_task_owner")


# ============================================================
# 4. Checkpoint 查询与展示
# ============================================================

def snapshot_data(snapshot) -> dict:
    if snapshot is None or not snapshot.values:
        raise ValueError("checkpoint_not_found")

    return {
        "status": snapshot.values.get("status"),
        "order_id": snapshot.values.get("order_id"),
        "new_address": snapshot.values.get(
            "new_address"
        ),
        "events": snapshot.values.get(
            "events", []
        ),
        "next": list(snapshot.next),
    }


# ============================================================
# 5. 应用层执行入口
# ============================================================

def run(args) -> dict:
    db_path = Path(args.db).resolve()

    thread_id = args.thread_id
    user_id = args.user_id

    if not thread_id.strip() or not user_id.strip():
        raise ValueError(
            "user_id_and_thread_id_must_be_nonempty"
        )

    # 新任务：注册任务归属
    if args.action == "start":
        if (
            not args.order_id.strip()
            or not args.address.strip()
        ):
            raise ValueError(
                "order_id_and_address_must_be_nonempty"
            )

        register_owner(
            db_path, user_id, thread_id
        )

    # 已有任务：查询前必须检查归属
    else:
        require_owner(
            db_path, user_id, thread_id
        )

    with SqliteSaver.from_conn_string(
        str(db_path)
    ) as saver:

        graph = build_graph(
            saver,
            simulate_failure=(
                args.action == "start"
                and args.fail_review
            ),
        )

        config = config_for(thread_id)

        # ------------------------
        # 创建任务
        # ------------------------
        if args.action == "start":
            initial_state = {
                "order_id": args.order_id,
                "new_address": args.address,
                "status": "received",
                "events": [],
            }

            outcome = "completed"

            try:
                graph.invoke(
                    initial_state,
                    config=config,
                    durability="sync",
                )
            except RuntimeError as exc:
                if str(exc) != "simulated_review_failure":
                    raise

                outcome = "failed_pending_resume"

            result = snapshot_data(
                graph.get_state(config)
            )

            return {
                "action": "start",
                "outcome": outcome,
                **result,
            }

        # ------------------------
        # 查询当前任务
        # ------------------------
        if args.action == "inspect":
            return {
                "action": "inspect",
                **snapshot_data(
                    graph.get_state(config)
                ),
            }

        # ------------------------
        # 恢复任务
        # ------------------------
        if args.action == "resume":
            previous = graph.get_state(config)

            snapshot_data(previous)

            if not previous.next:
                return {
                    "action": "resume",
                    "outcome": "already_completed",
                    **snapshot_data(previous),
                }

            graph.invoke(
                None,
                config=config,
                durability="sync",
            )

            return {
                "action": "resume",
                "outcome": "resumed",
                **snapshot_data(
                    graph.get_state(config)
                ),
            }

        # ------------------------
        # 查询历史快照
        # ------------------------
        if args.action == "history":
            items = list(
                graph.get_state_history(config)
            )

            return {
                "action": "history",
                "count": len(items),
                "states": [
                    {
                        "status": item.values.get(
                            "status"
                        ),
                        "next": list(item.next),
                    }
                    for item in items
                ],
            }

    raise ValueError("unknown_action")


# ============================================================
# 6. CLI 命令行入口
# ============================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Week08 Day2 SQLite checkpoint demo"
    )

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

    commands = parser.add_subparsers(
        dest="action",
        required=True,
    )

    start = commands.add_parser("start")

    start.add_argument(
        "--order-id",
        required=True,
    )
    start.add_argument(
        "--address",
        required=True,
    )
    start.add_argument(
        "--fail-review",
        action="store_true",
    )

    commands.add_parser("inspect")
    commands.add_parser("resume")
    commands.add_parser("history")

    args = parser.parse_args()

    try:
        print(
            json.dumps(
                run(args),
                ensure_ascii=False,
            )
        )
        return 0

    except (ValueError, PermissionError) as exc:
        print(
            json.dumps(
                {"error": str(exc)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
