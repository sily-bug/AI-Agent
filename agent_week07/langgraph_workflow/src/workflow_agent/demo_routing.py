
from .graph_routing import create_routing_graph


def main():
    graph = create_routing_graph()

    requests = [
        "查询商品信息",
        "查询我的订单",
        "你好",
        "帮我预订机票",
        "查询订单和商品信息",
    ]

    for request in requests:
        print("=" * 60)

        result = graph.invoke({
            "request": request,
            "events": [],
        })

        print("用户请求：", request)
        print("识别意图：", result["intent"])
        print("执行路径：", result["events"])
        print("最终回复：", result["answer"])

    print("\n===== Mermaid 状态图 =====")
    print(graph.get_graph().draw_mermaid())


if __name__ == "__main__":
    main()
