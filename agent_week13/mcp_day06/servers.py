
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError


orders_mcp = MCPServer("Orders")
knowledge_mcp = MCPServer("Knowledge")


@orders_mcp.tool()
def get_order(order_id: str) -> dict[str, str]:
    """查询订单状态。"""
    orders = {
        "O1001": "shipped",
        "O1002": "pending",
    }

    if order_id not in orders:
        raise ToolError("订单不存在")

    return {
        "order_id": order_id,
        "status": orders[order_id],
    }


@knowledge_mcp.tool()
def search_policy(query: str) -> dict:
    """检索教学用售后政策。"""
    if not query.strip():
        raise ToolError("查询内容不能为空")

    if "退款" not in query:
        raise ToolError("未找到相关政策")

    return {
        "policy_version": "v1",
        "content": (
            "未发货订单可申请取消；"
            "已发货订单应进入退货流程。"
        ),
    }
