
from langchain_core.tools import tool


# 教学使用的本地模拟数据
PRODUCTS = {
    "P100": {
        "name": "无线键盘",
        "price": 199,
        "return_policy": "符合条件可在收货后7天内申请退货",
    },
    "P200": {
        "name": "无线鼠标",
        "price": 99,
        "return_policy": "符合条件可在收货后7天内申请退货",
    },
}


@tool
def lookup_product(product_id: str) -> str:
    """根据商品编号查询公开商品资料。

    Args:
        product_id: 商品编号，例如 P100 或 P200。
    """
    item = PRODUCTS.get(product_id)

    if item is None:
        return f"未找到商品 {product_id}"

    return (
        f"商品编号：{product_id}；"
        f"名称：{item['name']}；"
        f"价格：{item['price']}元"
    )


@tool
def lookup_return_policy(product_id: str) -> str:
    """根据商品编号查询模拟退货政策。

    Args:
        product_id: 商品编号，例如 P100 或 P200。
    """
    item = PRODUCTS.get(product_id)

    if item is None:
        return f"未找到商品 {product_id} 的退货政策"

    return (
        f"商品 {product_id} 的退货政策："
        f"{item['return_policy']}"
        "（教学模拟数据）"
    )


AGENT_TOOLS = [
    lookup_product,
    lookup_return_policy,
]
    