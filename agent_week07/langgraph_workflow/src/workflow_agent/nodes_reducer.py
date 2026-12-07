
from .state_reducer import ConsultationState


def normalize_request(state: ConsultationState) -> dict:
    """节点一：规范化用户输入。"""

    request = state["request"]

    if not isinstance(request, str):
        raise TypeError("request 必须是字符串")

    normalized = " ".join(request.split())

    if not normalized:
        raise ValueError("request 不能为空")

    return {
        "normalized_request": normalized,
        "events": ["normalize_request"],
    }


def lookup_product(state: ConsultationState) -> dict:
    """节点二：模拟查询商品信息。"""

    request = state["normalized_request"]

    product_info = (
        f"已检索到与「{request}」相关的商品信息"
    )

    return {
        "product_info": product_info,
        "events": ["lookup_product"],
    }


def lookup_policy(state: ConsultationState) -> dict:
    """节点三：模拟查询退货政策。"""

    return {
        "policy_info": "退换货需符合售后政策",
        "events": ["lookup_policy"],
    }


def generate_answer(state: ConsultationState) -> dict:
    """节点四：整合两个查询结果。"""

    answer = (
        f"{state['product_info']}；"
        f"{state['policy_info']}"
    )

    return {
        "answer": answer,
        "events": ["generate_answer"],
    }
