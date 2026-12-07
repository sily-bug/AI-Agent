
import operator
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver


class OrderState(TypedDict):
    order_id: str
    new_address: str
    status: str
    events: Annotated[list[str], operator.add]


def make_initial_state(
    order_id: str,
    new_address: str,
) -> OrderState:
    return {
        "order_id": order_id,
        "new_address": new_address,
        "status": "received",
        "events": [],
    }


def build_graph(
    checkpointer: InMemorySaver,
    *,
    fail_review_once: bool = False,
    calls: dict | None = None,
):
    # 仅用于模拟一次临时故障
    failure = {"pending": fail_review_once}

    def create_draft(state: OrderState):
        if calls is not None:
            calls["create_draft"] += 1

        if not state["order_id"] or not state["new_address"]:
            raise ValueError("订单号和新地址不能为空")

        return {
            "status": "drafted",
            "events": [
                f"draft_created:{state['order_id']}"
            ],
        }

    def prepare_review(state: OrderState):
        if calls is not None:
            calls["prepare_review"] += 1

        if failure["pending"]:
            failure["pending"] = False
            raise RuntimeError(
                "simulated_review_failure"
            )

        return {
            "status": "review_pending",
            "events": ["review_prepared"],
        }

    builder = StateGraph(OrderState)

    builder.add_node(
        "create_draft",
        create_draft,
    )
    builder.add_node(
        "prepare_review",
        prepare_review,
    )

    builder.add_edge(START, "create_draft")
    builder.add_edge("create_draft", "prepare_review")
    builder.add_edge("prepare_review", END)

    return builder.compile(
        checkpointer=checkpointer
    )


def main():
    checkpointer = InMemorySaver()

    calls = {
        "create_draft": 0,
        "prepare_review": 0,
    }

    graph = build_graph(
        checkpointer,
        fail_review_once=True,
        calls=calls,
    )

    config = {
        "configurable": {
            "thread_id": "order-task-001"
        }
    }

    initial_state = make_initial_state(
        "A1001",
        "北京市海淀区",
    )

    print("=== 第一次执行 ===")

    try:
        graph.invoke(
            initial_state,
            config=config,
            durability="sync",
        )
    except RuntimeError as exc:
        print("第一次执行失败:", exc)

    snapshot = graph.get_state(config)

    print("已保存状态:", snapshot.values)
    print("下一个节点:", snapshot.next)
    print("节点调用次数:", calls)

    print("\n=== 恢复执行 ===")

    result = graph.invoke(
        None,
        config=config,
        durability="sync",
    )

    print("恢复后的状态:", result)
    print("节点调用次数:", calls)

    print("\n=== Checkpoint 历史 ===")

    history = list(
        graph.get_state_history(config)
    )

    for index, item in enumerate(history):
        print(
            index,
            "status =", item.values.get("status"),
            "next =", item.next,
        )


if __name__ == "__main__":
    main()
