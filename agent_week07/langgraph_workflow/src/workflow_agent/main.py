
from .graph import create_graph


def main():
    graph = create_graph()

    requests = [
        "  如何 查询 我的订单？  ",
        "商品如何退货？",
    ]

    for request in requests:
        print("=" * 60)
        print("原始输入：", request)

        result = graph.invoke({
            "request": request,
        })

        print("规范化输入：", result["normalized_request"])
        print("执行路径：", result["visited"])
        print("最终回答：", result["answer"])

    print("\n状态图 Mermaid 定义：")
    print(graph.get_graph().draw_mermaid())


if __name__ == "__main__":
    main()
