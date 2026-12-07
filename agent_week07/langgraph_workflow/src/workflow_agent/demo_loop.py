
from .graph_loop import create_loop_graph
from .state_loop import make_initial_state


def run_case(mode, name, results, max_attempts=3):
    graph = create_loop_graph(mode)

    initial = make_initial_state(
        mock_results=results,
        max_attempts=max_attempts,
    )

    result = graph.invoke(
        initial,
        config={"recursion_limit": 30},
    )

    print("=" * 60)
    print("模式：", mode)
    print("场景：", name)
    print("执行次数：", result["attempts"])
    print("最终状态：", result["status"])
    print("执行路径：", result["events"])
    print("最终回复：", result["final_answer"])


def main():
    scenarios = [
        ("首次成功", ["OK:售后政策资料"]),
        ("第三次成功", ["PENDING", None, "OK:售后政策资料"]),
        ("全部失败", [None, "PENDING", None]),
    ]

    for mode in ("command", "edges"):
        for name, results in scenarios:
            run_case(mode, name, results)

    graph = create_loop_graph("command")

    print("\n===== Command 状态图 =====")
    print(graph.get_graph().draw_mermaid())


if __name__ == "__main__":
    main()
