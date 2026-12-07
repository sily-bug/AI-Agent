
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

mcp = MCPServer("OrderService")

ORDERS = {
    "O1001": {
        "status": "shipped",
        "amount": 199,
    },
    "O1002": {
        "status": "pending",
        "amount": 299,
    },
}


@mcp.tool()
def get_order(order_id: str) -> dict[str, str | int]:
    """根据订单编号查询订单状态与金额，只读操作。"""
    order = ORDERS.get(order_id)

    if order is None:
        raise ToolError("订单不存在")

    return {
        "order_id": order_id,
        **order,
    }
