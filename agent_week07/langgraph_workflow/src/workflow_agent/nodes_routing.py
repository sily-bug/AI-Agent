
from .state_routing import Intent, RoutingState


# ============================================================
# 节点一：规范化输入
# ============================================================

def normalize_request(state: RoutingState) -> dict:
    raw = state["request"]

    if not isinstance(raw, str):
        raise TypeError("request 必须是字符串")

    normalized = " ".join(raw.split())

    if not normalized:
        raise ValueError("request 不能为空")

    return {
        "normalized_request": normalized,
        "events": ["normalize_request"],
    }


# ============================================================
# 节点二：识别用户意图
# ============================================================

def classify_intent(state: RoutingState) -> dict:
    request = state["normalized_request"]

    has_product = "商品" in request
    has_order = "订单" in request

    if has_product and has_order:
        intent = "unsupported"
        reason = "请求包含多个业务意图，请分别提问"

    elif has_product:
        intent = "product"
        reason = ""

    elif has_order:
        intent = "order"
        reason = ""

    elif any(word in request for word in ("你好", "您好", "帮助")):
        intent = "general"
        reason = ""

    else:
        intent = "unsupported"
        reason = "当前仅支持商品咨询和订单查询"

    return {
        "intent": intent,
        "reason": reason,
        "events": ["classify_intent"],
    }


# ============================================================
# 条件路由函数：读取 State，返回路径标识
# ============================================================

def route_request(state: RoutingState) -> Intent:
    intent = state["intent"]

    allowed = {
        "product",
        "order",
        "general",
        "unsupported",
    }

    if intent not in allowed:
        raise ValueError(
            f"非法路由标识: {intent}"
        )

    return intent


# ============================================================
# 商品查询节点
# ============================================================

def lookup_product(state: RoutingState) -> dict:
    return {
        "tool_result": (
            "模拟商品资料："
            "可查询商品规格、介绍和售后说明"
        ),
        "events": ["lookup_product"],
    }


# ============================================================
# 订单查询节点
# ============================================================

def lookup_order(state: RoutingState) -> dict:
    return {
        "tool_result": (
            "模拟订单查询说明："
            "请先完成身份验证，再查询实际订单"
        ),
        "events": ["lookup_order"],
    }


# ============================================================
# 工具结果整理节点
# ============================================================

def format_answer(state: RoutingState) -> dict:
    result = state["tool_result"]

    return {
        "answer": f"查询结果：{result}",
        "events": ["format_answer"],
    }


# ============================================================
# 普通问候分支
# ============================================================

def direct_reply(state: RoutingState) -> dict:
    return {
        "answer": "你好，我可以提供商品和订单相关的咨询说明。",
        "events": ["direct_reply"],
    }


# ============================================================
# 不支持的请求分支
# ============================================================

def unsupported_reply(state: RoutingState) -> dict:
    return {
        "answer": state["reason"],
        "events": ["unsupported_reply"],
    }
