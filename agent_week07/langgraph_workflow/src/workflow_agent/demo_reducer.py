
from .graph_reducer import create_reducer_graph


def main():
    graph = create_reducer_graph()

    initial_state = {
        "request": "  查询 商品详情 和 退货政策  ",
        "events": [],
    }

    result = graph.invoke(initial_state)

    print("\n===== 最终 State =====")
    for key, value in result.items():
        print(f"{key}: {value}")

    print("\n===== 节点更新记录 =====")

    for update in graph.stream(
        initial_state,
        stream_mode="updates",
    ):
        print(update)

    print("\n===== Mermaid 状态图 =====")
    print(graph.get_graph().draw_mermaid())


if __name__ == "__main__":
    main()
