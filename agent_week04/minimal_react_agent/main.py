
import argparse
import asyncio
import json
import logging
import os
import sys

from pathlib import Path
from dotenv import load_dotenv

from agent.runtime import run_agent_safely
from llm.client import Week3ToolCallingAdapter
from prompts.system import SYSTEM_PROMPT
from tools.registry import build_registry


# ============================================
# 1. 日志配置
# ============================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)


# ============================================
# 2. 第三周客户端路径
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parent

STUDY_ROOT = PROJECT_ROOT.parent.parent

WEEK3_ROOT = STUDY_ROOT / "agent_week03"

WEEK3_CLIENT_FILE = (
    WEEK3_ROOT / "llm_client" / "client.py"
)

if not WEEK3_CLIENT_FILE.is_file():
    raise FileNotFoundError(
        f"找不到第三周客户端：{WEEK3_CLIENT_FILE}"
    )

if str(WEEK3_ROOT) not in sys.path:
    sys.path.insert(0, str(WEEK3_ROOT))

from llm_client.client import (
    LLMConfig,
    UnifiedLLMClient,
)


load_dotenv(WEEK3_ROOT / ".env")


DEFAULT_QUESTION = (
    "请先使用 search_mock 查询 a商品 的库存。"
    "查询成功后，使用 calculator 把实际库存乘以2。"
    "计算参数必须来自查询结果。"
)


# ============================================
# 3. 演示执行轨迹
# ============================================

def print_execution_trace(messages):

    print("\n========== Agent 执行轨迹 ==========")

    for index, message in enumerate(messages, start=1):

        role = message["role"]

        if role == "assistant" and message.get("tool_calls"):

            for call in message["tool_calls"]:

                fn = call["function"]

                print(
                    f"[{index}] Assistant 请求工具："
                    f"{fn['name']}"
                )

                print(f"  id: {call['id']}")

                # 本地教学演示使用，可能包含业务数据
                print(f"  arguments: {fn['arguments']}")

        elif role == "tool":

            data = json.loads(message["content"])

            print(
                f"[{index}] Tool 返回："
                f"call_id={message['tool_call_id']}"
            )

            print(f"  ok: {data.get('ok')}")

            if data.get("ok"):
                print(f"  data: {data.get('data')}")
            else:
                print(f"  error: {data.get('error')}")

        elif role == "assistant":

            print(
                f"[{index}] Assistant 最终回答："
                f"{message.get('content')}"
            )


# ============================================
# 4. 真实 Agent 执行
# ============================================

async def run_real_agent(
    question: str,
    max_rounds: int = 6,
    repeat_limit: int = 3,
):

    api_key = os.getenv("DEEPSEEK_API_KEY")

    if not api_key:
        raise RuntimeError(
            "未配置 DEEPSEEK_API_KEY"
        )

    week3_client = UnifiedLLMClient(
        api_key=api_key,
        config=LLMConfig(),
    )

    llm = Week3ToolCallingAdapter(
        week3_client,
        max_tokens=512,
    )

    registry = build_registry()

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": question,
        },
    ]

    try:

        outcome = await run_agent_safely(
            llm=llm,
            registry=registry,
            messages=messages,
            allowed_tools={
                "calculator",
                "search_mock",
                "time_mock",
            },
            max_rounds=max_rounds,
            repeat_limit=repeat_limit,
        )

        print("\n========== Agent 运行结果 ==========")

        print(f"status: {outcome.status}")

        print(
            f"duration_ms: {outcome.duration_ms:.2f}"
        )

        if outcome.status == "completed":

            result = outcome.result

            print_execution_trace(result.messages)

            print("\n最终答案：")
            print(result.answer)

            print(
                f"LLM 调用次数：{result.model_calls}"
            )

            print(
                f"工具调用次数：{result.tool_requests}"
            )

            return outcome

        print(f"error_type: {outcome.error_type}")
        print(f"message: {outcome.message}")

        return outcome

    finally:
        await week3_client.async_client.close()


# ============================================
# 5. 命令行入口
# ============================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--question",
        type=str,
        default=DEFAULT_QUESTION,
    )

    parser.add_argument(
        "--max-rounds",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--repeat-limit",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    asyncio.run(
        run_real_agent(
            question=args.question,
            max_rounds=args.max_rounds,
            repeat_limit=args.repeat_limit,
        )
    )


if __name__ == "__main__":
    main()
