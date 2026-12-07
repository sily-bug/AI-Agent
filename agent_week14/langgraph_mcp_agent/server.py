
"""第十四周 Day 1～3 MCP Server。"""

from pathlib import Path
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import Field

from db_queries import DBQueryResult, query_orders
from file_search import SearchResult, search_documents


ROOT = Path(__file__).resolve().parent
KNOWLEDGE_ROOT = ROOT / "data" / "knowledge_base"
DB_PATH = ROOT / "data" / "demo_orders.db"

mcp = FastMCP("enterprise-demo-server")

ORDERS: dict[str, str] = {
    "O1001": "已发货",
    "O1002": "待支付",
    "O1003": "已完成",
}


@mcp.tool()
def get_order_status(
    order_id: str,
) -> dict[str, str]:
    """根据订单编号查询模拟订单状态。"""

    if not order_id.strip():
        raise ToolError("order_id 不能为空")

    status = ORDERS.get(order_id)

    if status is None:
        raise ToolError("订单不存在")

    return {
        "order_id": order_id,
        "status": status,
    }


@mcp.tool()
def search_files(
    query: Annotated[
        str,
        Field(
            min_length=1,
            max_length=100,
            description="检索关键词",
        ),
    ],
    folder: Annotated[
        str,
        Field(
            description="知识库内的相对子目录，如 products"
        ),
    ] = ".",
    max_results: Annotated[
        int,
        Field(
            ge=1,
            le=10,
            description="最多返回 1～10 条结果",
        ),
    ] = 5,
) -> SearchResult:
    """在知识库中检索 Markdown/TXT 文档；只读。"""

    try:
        return search_documents(
            query,
            folder,
            max_results,
            root=KNOWLEDGE_ROOT,
        )

    except (
        ValueError,
        PermissionError,
        FileNotFoundError,
    ) as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool()
def query_database(
    query_type: Annotated[
        Literal["order_by_id", "orders_by_status"],
        Field(
            description="预定义查询：按订单编号或按订单状态"
        ),
    ],
    order_id: Annotated[
        str | None,
        Field(
            description="按编号查询时填写，如 O1001"
        ),
    ] = None,
    status: Annotated[
        Literal["待支付", "已发货", "已完成"] | None,
        Field(
            description="按状态查询时填写"
        ),
    ] = None,
    limit: Annotated[
        int,
        Field(
            ge=1,
            le=10,
            description="最多返回 1～10 行"
        ),
    ] = 5,
) -> DBQueryResult:
    """只读查询订单数据库，不接受原始 SQL。"""

    try:
        return query_orders(
            db_path=DB_PATH,
            query_type=query_type,
            order_id=order_id,
            status=status,
            limit=limit,
        )

    except (
        ValueError,
        FileNotFoundError,
        RuntimeError,
    ) as exc:
        raise ToolError(str(exc)) from exc


if __name__ == "__main__":
    mcp.run(transport="stdio")
