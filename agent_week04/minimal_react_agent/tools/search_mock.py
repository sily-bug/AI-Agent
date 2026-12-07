from schemas.tool import SearchArgs

MOCK_PRODUCTS = {
    "a商品": 120,
    "b商品": 80,
}


async def search_mock(args: SearchArgs) -> dict:
    query = args.query.replace(" ", "").lower()

    items = [
        {"product": name, "stock": stock}
        for name, stock in MOCK_PRODUCTS.items()
        if name in query or query in name
    ]

    return {
        "found": bool(items),
        "items": items
    }