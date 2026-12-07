
"""Week 15 Day 1: Single Agent 采购核验基线。"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Protocol


# 模拟业务数据，所有工具均为只读
ORDERS = {
    "PO-1024": {
        "quantity": 10,
        "unit_price": 120,
    }
}

QUOTES = {
    "PO-1024": {
        "unit_price": 110,
    }
}

HISTORY = {
    "PO-1024": {
        "average_price": 115,
    }
}

TOOL_DATA = {
    "get_order": ORDERS,
    "get_quote": QUOTES,
    "get_history": HISTORY,
}

# 模型可见的工具定义
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"}
                },
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    }
    for name, description in (
        ("get_order", "Read a purchase order"),
        ("get_quote", "Read the supplier quote"),
        ("get_history", "Read historical purchase prices"),
    )
]


class Model(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        ...


def tool_call(
    name: str,
    order_id: str,
    call_id: str,
) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps({
                "order_id": order_id
            }),
        },
    }


class MockModel:
    """仅模拟模型决策，用于离线测试。"""

    def complete(self, messages):
        user_text = next(
            m["content"]
            for m in messages
            if m["role"] == "user"
        )

        match = re.search(r"PO-\d+", user_text)

        if match is None:
            return {
                "role": "assistant",
                "content": "请提供采购单号。",
            }

        order_id = match.group(0)

        responses = {
            m["name"]: json.loads(m["content"])
            for m in messages
            if m["role"] == "tool"
        }

        if "get_order" not in responses:
            calls = [
                tool_call("get_order", order_id, "c1")
            ]

        elif "get_quote" not in responses:
            calls = [
                tool_call("get_quote", order_id, "c2"),
                tool_call("get_history", order_id, "c3"),
            ]

        else:
            if any(
                "error" in result
                for result in responses.values()
            ):
                return {
                    "role": "assistant",
                    "content": (
                        "查询不完整，无法出具核验结论。"
                    ),
                }

            order_price = responses[
                "get_order"
            ]["unit_price"]

            quote_price = responses[
                "get_quote"
            ]["unit_price"]

            historical_price = responses[
                "get_history"
            ]["average_price"]

            if quote_price <= 0:
                return {
                    "role": "assistant",
                    "content": (
                        "报价无效，无法计算差异率。"
                    ),
                }

            difference = (
                (order_price - quote_price)
                / quote_price * 100
            )

            judgment = (
                "异常" if difference > 5 else "正常"
            )

            return {
                "role": "assistant",
                "content": (
                    f"订单 {order_id}："
                    f"订单单价 {order_price} 元；"
                    f"供应商报价 {quote_price} 元；"
                    f"历史均价 {historical_price} 元。"
                    f"高于报价 {difference:.2f}%，"
                    f"价格核验结果：{judgment}。"
                ),
            }

        return {
            "role": "assistant",
            "content": None,
            "tool_calls": calls,
        }


class OpenAICompatibleModel:
    """可选的真实模型 API 适配器。"""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model_name: str,
    ):
        from openai import OpenAI

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        self.model_name = model_name

    def complete(self, messages):
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=0,
        )

        message = response.choices[0].message

        result = {
            "role": "assistant",
            "content": message.content,
        }

        if message.tool_calls:
            result["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": (
                            call.function.arguments
                        ),
                    },
                }
                for call in message.tool_calls
            ]

        return result


class SingleAgent:
    def __init__(
        self,
        model: Model,
        max_rounds: int = 5,
    ):
        self.model = model
        self.max_rounds = max_rounds

    def run(self, order_id: str):
        messages = [
            {
                "role": "system",
                "content": (
                    "你是只读采购核验 Agent。"
                    "使用工具查询订单、报价和历史价格。"
                    "报价差异率=(订单价-报价)/报价*100%。"
                    "当订单价高于报价超过5%时标记异常。"
                    "无证据时不得编造。"
                    "不得执行任何修改操作。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"核查采购单 {order_id} 并输出结果"
                ),
            },
        ]

        trace = []

        for round_number in range(
            1,
            self.max_rounds + 1,
        ):
            response = self.model.complete(messages)
            messages.append(response)

            calls = response.get("tool_calls") or []

            if not calls:
                content = response.get("content")

                succeeded = {
                    x["tool"]
                    for x in trace
                    if x["status"] == "ok"
                }

                required = set(TOOL_DATA)

                status = (
                    "completed"
                    if content and required <= succeeded
                    else "incomplete"
                )

                return {
                    "status": status,
                    "answer": (
                        content or "模型未返回结果"
                    ),
                    "model_calls": round_number,
                    "trace": trace,
                }

            for call in calls:
                name = call["function"]["name"]

                try:
                    arguments = json.loads(
                        call["function"]["arguments"]
                    )

                    if (
                        not isinstance(arguments, dict)
                        or set(arguments) != {"order_id"}
                    ):
                        raise ValueError(
                            "invalid_arguments"
                        )

                    if arguments["order_id"] != order_id:
                        raise PermissionError(
                            "order_scope_mismatch"
                        )

                    if name not in TOOL_DATA:
                        raise PermissionError(
                            "tool_not_allowed"
                        )

                    payload = TOOL_DATA[name].get(
                        order_id
                    )

                    result = (
                        payload
                        if payload is not None
                        else {"error": "not_found"}
                    )

                    status = (
                        "ok"
                        if payload is not None
                        else "error"
                    )

                except (
                    ValueError,
                    TypeError,
                    KeyError,
                    PermissionError,
                ) as exc:
                    result = {"error": str(exc)}
                    status = "error"

                trace.append({
                    "tool": name,
                    "status": status,
                })

                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": name,
                    "content": json.dumps(
                        result,
                        ensure_ascii=False,
                    ),
                })

        return {
            "status": "max_rounds_exceeded",
            "answer": None,
            "model_calls": self.max_rounds,
            "trace": trace,
        }


if __name__ == "__main__":
    key = os.getenv("LLM_API_KEY")
    url = os.getenv("OPENAI_BASE_URL")
    name = os.getenv("MODEL_NAME")

    if key and url and name:
        model = OpenAICompatibleModel(
            key,
            url,
            name,
        )
    else:
        model = MockModel()

    agent = SingleAgent(model)

    result = agent.run("PO-1024")

    print(json.dumps(
        result,
        ensure_ascii=False,
        indent=2,
    ))
