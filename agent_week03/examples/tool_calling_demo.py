"""第三周第4天：真实 DeepSeek Tool Calling 完整闭环（非流式）。

使用方法：将文件放入 agent_week03/examples/，从项目根目录运行：
    python -m examples.tool_calling_demo

需要已有的 llm_client.client.UnifiedLLMClient、LLMConfig，以及 .env 中的
DEEPSEEK_API_KEY。使用真实 API，会产生少量 Token 消耗。
"""

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, ValidationError

from llm_client.client import LLMConfig, UnifiedLLMClient


class MultiplyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    a: int
    b: int


class AddArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    a: int
    b: int


def multiply(a: int, b: int) -> int:
    return a * b


def add(a: int, b: int) -> int:
    return a + b


# 只有注册在这里的函数才允许被模型调用。
TOOL_REGISTRY = {
    "multiply": (MultiplyArgs, multiply),
    "add": (AddArgs, add),
}

# 发送给模型的只是工具说明，并非真正的 Python 函数。
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "计算两个整数的乘积。要计算乘法时调用此函数。",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "计算两个整数的和。要计算加法时调用此函数。",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        },
    },
]

EXPECTED_TOOLS = {"multiply", "add"}


def execute_tool_sync(call: Any) -> dict[str, Any]:
    """在受限注册表中查找工具、解析并校验参数，返回结构化结果。"""
    name = call.function.name
    entry = TOOL_REGISTRY.get(name)
    if entry is None:
        return {"success": False, "error_type": "ToolNotFound", "message": f"未知工具: {name}"}

    schema, func = entry
    try:
        raw = json.loads(call.function.arguments)  # JSON 字符串 -> Python 对象
        validated = schema.model_validate(raw)      # Pydantic 校验
        result = func(**validated.model_dump())     # 真正执行 Python 函数
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
        return {"success": False, "error_type": type(exc).__name__, "message": str(exc)}

    return {"success": True, "result": result}


async def run_one_tool_call(call: Any) -> tuple[str, bool, dict[str, str]]:
    """执行一个 Tool Call，返回(工具名, 是否成功, 标准 Tool 消息)。"""
    result = await asyncio.to_thread(execute_tool_sync, call)
    name = call.function.name

    print(f"[Python 工具] {name}({call.function.arguments}) -> {result}", flush=True)

    # 注意：role 固定为 tool；tool_call_id 必须是原始调用 ID；content 必须是字符串。
    message = {
        "role": "tool",
        "tool_call_id": call.id,
        "content": json.dumps(result, ensure_ascii=False),
    }
    return name, result["success"], message


async def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env")
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("缺少 DEEPSEEK_API_KEY；请检查项目根目录的 .env")

    llm = UnifiedLLMClient(
        api_key=api_key,
        config=LLMConfig(max_tokens=512),
    )
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "你是计算助手。需要真实调用提供的工具，不要自行心算。"
                       "用户要求乘法和加法时，要分别使用 multiply 与 add 工具，"
                       "等待两项工具结果后再回答。",
        },
        {
            "role": "user",
            "content": "请分别调用 multiply 计算 12×8、调用 add 计算 35+17，"
                       "然后用中文告诉我两项结果。",
        },
    ]
    completed: set[str] = set()
    total_tokens = 0

    try:
        # 最多允许 6 轮模型调用，避免意外的无限调用循环。
        for round_number in range(1, 7):
            # 在两个要求的工具都执行成功前，必须要求模型至少调用一个工具。
            tool_choice = "required" if not EXPECTED_TOOLS.issubset(completed) else "auto"
            print(f"\n===== 第 {round_number} 轮模型请求 (tool_choice={tool_choice}) =====")

            response = await llm.acreate_completion(
                model=llm.config.model,
                messages=messages,
                tools=TOOLS,
                tool_choice=tool_choice,
                temperature=0.2,
                max_tokens=512,
                extra_body={"thinking": {"type": "disabled"}},
            )

            if response.usage is not None:
                total_tokens += response.usage.total_tokens
            if not response.choices:
                raise RuntimeError("模型没有返回 choice")
            choice = response.choices[0]
            assistant = choice.message
            print("[DeepSeek] finish_reason =", choice.finish_reason)

            if choice.finish_reason == "length":
                raise RuntimeError("模型输出被长度限制截断，不能执行不完整的工具参数")

            if choice.finish_reason == "tool_calls":
                calls = assistant.tool_calls or []
                if not calls:
                    raise RuntimeError("停止原因为 tool_calls，但未收到工具请求")

                # 保留完整 Assistant 工具调用消息及各项调用 ID。
                messages.append({
                    "role": "assistant",
                    "content": assistant.content,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": call.type,
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments,
                            },
                        }
                        for call in calls
                    ],
                })

                # 独立工具并发执行，结果次序与 calls 输入次序一致。
                tool_results = await asyncio.gather(
                    *(run_one_tool_call(call) for call in calls)
                )
                for name, success, tool_message in tool_results:
                    messages.append(tool_message)
                    if success:
                        completed.add(name)
                continue

            if choice.finish_reason == "stop":
                if not EXPECTED_TOOLS.issubset(completed):
                    raise RuntimeError(f"模型提前停止，缺少工具执行: {EXPECTED_TOOLS - completed}")
                print("\n===== 最终回答 =====")
                print(assistant.content or "（模型没有返回文本）")
                print(f"\n本次全部模型请求合计 Token: {total_tokens}")
                print("工具执行成功:", ", ".join(sorted(completed)))
                return

            raise RuntimeError(f"当前版本未处理的停止原因: {choice.finish_reason}")

        raise RuntimeError("达到最多 6 轮模型请求，仍未生成最终答案")
    finally:
        llm.close()
        await llm.aclose()


if __name__ == "__main__":
    asyncio.run(main())
