
import argparse

from mcp.server import MCPServer


mcp = MCPServer("Knowledge")

DOCUMENTS = [
    {
        "id": "policy-001",
        "title": "退款与售后政策",
        "content": (
            "退款政策：未发货订单可以申请取消；"
            "已发货订单需要进入退货流程。"
        ),
    }
]


@mcp.tool()
def search(query: str) -> dict[str, list[dict[str, str]]]:
    """查询企业售后知识库。"""
    matches = [
        doc
        for doc in DOCUMENTS
        if query in doc["title"]
        or query in doc["content"]
    ]

    return {"matches": matches}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--http",
        action="store_true",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8766,
    )

    args = parser.parse_args()

    if args.http:
        mcp.run(
            transport="streamable-http",
            host="127.0.0.1",
            port=args.port,
            json_response=True,
        )
    else:
        mcp.run(transport="stdio")
