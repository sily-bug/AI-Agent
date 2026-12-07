
import argparse

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError


mcp = MCPServer("OrderTransportDemo")

ORDERS = {
    "O1001": "shipped",
    "O1002": "pending",
}


@mcp.tool()
def get_order(order_id: str) -> dict[str, str]:
    """根据订单编号查询订单状态。"""
    status = ORDERS.get(order_id)

    if status is None:
        raise ToolError("订单不存在")

    return {
        "order_id": order_id,
        "status": status,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default="stdio",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
    )

    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(
            transport="streamable-http",
            host="127.0.0.1",
            port=args.port,
            streamable_http_path="/mcp",
            json_response=True,
        )
