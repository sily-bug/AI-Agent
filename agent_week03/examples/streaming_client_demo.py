
import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

from llm_client.client import LLMConfig, UnifiedLLMClient


project_root = Path(__file__).resolve().parents[1]
load_dotenv(project_root / ".env")

api_key = os.environ["DEEPSEEK_API_KEY"]


def print_result(result):
    print("\n停止原因：", result.finish_reason)
    print("输入Token：", result.prompt_tokens)
    print("输出Token：", result.completion_tokens)
    print("总Token：", result.total_tokens)
    print("完整文本长度：", len(result.content or ""))

    if result.finish_reason != "stop":
        print("注意：本次回答不是普通文本正常停止")


async def main():
    llm = UnifiedLLMClient(
        api_key=api_key,
        config=LLMConfig(
            max_tokens=120,
        ),
    )

    try:
        # 测试1：同步流式输出
        print("===== 测试1：同步流式输出 =====")

        messages = [
            {
                "role": "user",
                "content": "请用两句话介绍Python语言。"
            }
        ]

        result = await asyncio.to_thread(
            llm.stream,
            messages,
            lambda text: print(text, end="", flush=True),
        )

        print_result(result)

        # 测试2：两个异步流式请求并发执行
        print("\n===== 测试2：异步并发流式输出 =====")

        async def run_request(name, question):
            async def on_token(text):
                print(f"[{name}] {text}", flush=True)

            result = await llm.astream(
                messages=[
                    {"role": "user", "content": question}
                ],
                on_token=on_token,
            )

            print(f"\n[{name}] 请求完成")
            print_result(result)

            return result

        results = await asyncio.gather(
            run_request(
                "A",
                "请用两句话介绍FastAPI。"
            ),
            run_request(
                "B",
                "请用两句话介绍asyncio。"
            ),
        )

        print("\n===== 最终聚合结果 =====")

        for name, result in zip(["A", "B"], results):
            print(f"{name} 完整回答：{result.content}")

    finally:
        llm.close()
        await llm.aclose()


if __name__ == "__main__":
    asyncio.run(main())
