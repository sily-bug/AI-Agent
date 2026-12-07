
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

mcp = MCPServer("AfterSalesService")

ORDERS = {
    "O1001": "shipped",
    "O1002": "pending",
}


# 1. Tool：执行订单查询
@mcp.tool()
def get_order(order_id: str) -> dict[str, str]:
    """查询订单当前状态。"""
    if order_id not in ORDERS:
        raise ToolError("订单不存在")

    return {
        "order_id": order_id,
        "status": ORDERS[order_id],
    }


# 2. Resource：提供退款政策
@mcp.resource(
    "policy://refund",
    mime_type="text/plain",
)
def refund_policy() -> str:
    """企业当前教学用退款政策。"""
    return (
        "政策版本：v1\n"
        "未发货订单可以申请取消。\n"
        "已发货订单需要进入退货流程。"
    )


# 3. Prompt：生成售后回复任务模板
@mcp.prompt()
def draft_refund_reply(order_id: str) -> str:
    """生成标准售后回复任务模板。"""
    return (
        f"请处理订单 {order_id} 的售后咨询。\n"
        "结合已提供的有效退款政策与真实订单状态，"
        "生成专业、准确的客服回复。\n"
        "不得编造订单状态或承诺未经批准的退款。"
    )
