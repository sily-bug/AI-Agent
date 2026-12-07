
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError


mcp = MCPServer("OrderService")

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
