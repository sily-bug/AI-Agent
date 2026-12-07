
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError


mcp = MCPServer("Orders")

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


@mcp.tool()
def search(query: str) -> dict[str, list[dict[str, str]]]:
    """按订单编号搜索订单。"""
    matches = [
        {"order_id": oid, "status": status}
        for oid, status in ORDERS.items()
        if query.lower() in oid.lower()
    ]

    return {"matches": matches}


if __name__ == "__main__":
    mcp.run(transport="stdio")
