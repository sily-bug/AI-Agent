
from __future__ import annotations

import argparse
import json
import sqlite3
import sys

from pathlib import Path
from typing import TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, END, StateGraph

from domain import (
    IdempotencyConflict,
    apply_approved_change,
    get_approved_intent,
    get_business_view,
    initialize,
    seed_demo_approval,
)


# ============================================================
# 1. LangGraph 状态
# ============================================================

class OrderState(TypedDict):
    operation_id: str
    order_id: str
    new_address: str
    status: str
    revision: int | None
    application_outcome: str | None


def config_for(thread_id: str) -> dict:
    return {
        "configurable": {
            "thread_id": thread_id
        }
    }


# ============================================================
# 2. 工作流
# ============================================================

def build_graph(
    saver: SqliteSaver,
    db: Path,
    *,
    fail_after_commit=False,
):

    def prepare(state: OrderState) -> dict:
        return {
            "status": "prepared"
        }

    def apply_change(
        state: OrderState,
        config: RunnableConfig,
    ) -> dict:

        result = apply_approved_change(
            db,
            operation_id=state["operation_id"],
            thread_id=config["configurable"]["thread_id"],
            order_id=state["order_id"],
            new_address=state["new_address"],
        )

        # 关键故障：
        # 业务数据库已提交，但 Graph 节点还未成功返回
        if fail_after_commit:
            raise RuntimeError(
                "simulated_failure_after_commit"
            )

        return {
            "status": "completed",
            "revision": result.revision,
            "application_outcome": result.outcome,
        }

    builder = StateGraph(OrderState)

    builder.add_node("prepare", prepare)
    builder.add_node("apply_change", apply_change)

    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "apply_change")
    builder.add_edge("apply_change", END)

    return builder.compile(
        checkpointer=saver
    )


# ============================================================
# 3. 状态与业务结果查询
# ============================================================

def report(
    graph,
    db: Path,
    thread_id: str,
    action: str,
    outcome: str,
) -> dict:

    snapshot = graph.get_state(
        config_for(thread_id)
    )

    if snapshot is None or not snapshot.values:
        raise ValueError("checkpoint_not_found")

    state = snapshot.values

    return {
        "action": action,
        "outcome": outcome,
        "thread_id": thread_id,
        "operation_id": state["operation_id"],
        "status": state["status"],
        "next": list(snapshot.next),
        "application_outcome": state.get(
            "application_outcome"
        ),
        "business": get_business_view(
            db,
            state["operation_id"],
        ),
    }


# ============================================================
# 4. 命令行执行入口
# ============================================================

def run(args) -> dict:
    db = Path(args.db).resolve()

    if not args.thread_id.strip():
        raise ValueError("empty_thread_id")

    initialize(db)

    # 本地演示：模拟 Day 4 已通过人工审批
    # 仅用于教学初始化，不是可公开访问的审批入口
    if args.action == "seed":
        seed_demo_approval(
            db,
            args.operation_id,
            args.thread_id,
            args.order_id,
            args.new_address,
        )

        return {
            "action": "seed",
            "operation_id": args.operation_id,
            "outcome": "demo_approval_inserted",
        }

    with SqliteSaver.from_conn_string(
        str(db)
    ) as saver:

        graph = build_graph(
            saver,
            db,
            fail_after_commit=(
                args.action == "start"
                and args.fail_after_commit
            ),
        )

        config = config_for(args.thread_id)

        # ----------------------------------------
        # 首次启动任务
        # ----------------------------------------
        if args.action == "start":
            before = graph.get_state(config)

            if before is not None and before.values:
                raise ValueError(
                    "thread_already_started"
                )

            intent = get_approved_intent(
                db,
                args.operation_id,
            )

            if (
                intent is None
                or intent[0] != args.thread_id
                or intent[3] != "approve"
            ):
                raise PermissionError(
                    "approval_missing_or_mismatched"
                )

            initial_state = {
                "operation_id": args.operation_id,
                "order_id": intent[1],
                "new_address": intent[2],
                "status": "received",
                "revision": None,
                "application_outcome": None,
            }

            outcome = "completed"

            try:
                graph.invoke(
                    initial_state,
                    config=config,
                    durability="sync",
                )

            except RuntimeError as exc:
                if str(exc) != (
                    "simulated_failure_after_commit"
                ):
                    raise

                outcome = "failed_after_business_commit"

            return report(
                graph,
                db,
                args.thread_id,
                "start",
                outcome,
            )

        # ----------------------------------------
        # 继续未完成任务
        # ----------------------------------------
        if args.action == "resume":
            snapshot = graph.get_state(config)

            if snapshot is None or not snapshot.values:
                raise ValueError(
                    "checkpoint_not_found"
                )

            if not snapshot.next:
                return report(
                    graph,
                    db,
                    args.thread_id,
                    "resume",
                    "already_completed",
                )

            graph.invoke(
                None,
                config=config,
                durability="sync",
            )

            return report(
                graph,
                db,
                args.thread_id,
                "resume",
                "resumed",
            )

        # ----------------------------------------
        # 只读查询任务
        # ----------------------------------------
        if args.action == "inspect":
            return report(
                graph,
                db,
                args.thread_id,
                "inspect",
                "read_only",
            )

    raise ValueError("unknown_action")


# ============================================================
# 5. CLI
# ============================================================

def main() -> int:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--db",
        default="state/orders.sqlite3",
    )
    parser.add_argument(
        "--thread-id",
        required=True,
    )

    subs = parser.add_subparsers(
        dest="action",
        required=True,
    )

    seed = subs.add_parser("seed")
    seed.add_argument(
        "--operation-id",
        required=True,
    )
    seed.add_argument(
        "--order-id",
        required=True,
    )
    seed.add_argument(
        "--new-address",
        required=True,
    )

    start = subs.add_parser("start")
    start.add_argument(
        "--operation-id",
        required=True,
    )
    start.add_argument(
        "--fail-after-commit",
        action="store_true",
    )

    subs.add_parser("inspect")
    subs.add_parser("resume")

    args = parser.parse_args()

    try:
        print(
            json.dumps(
                run(args),
                ensure_ascii=False,
            )
        )
        return 0

    except (
        ValueError,
        PermissionError,
        sqlite3.IntegrityError,
    ) as exc:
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
