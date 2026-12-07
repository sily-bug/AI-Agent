
import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

from llm_client.client import LLMConfig, UnifiedLLMClient


project_root = Path(__file__).resolve().parents[1]
load_dotenv(project_root / ".env")

api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise RuntimeError("缺少 DEEPSEEK_API_KEY")


async def main():
    llm = UnifiedLLMClient(
        api_key=api_key,
        config=LLMConfig(),
    )

    try:
        # 测试1：同步调用
        print("===== 同步调用 =====")

        sync_result = await asyncio.to_thread(
            llm.complete,
            [{"role": "user", "content": "一句话介绍Python"}],
        )

        print("回答：", sync_result.content)
        print("停止原因：", sync_result.finish_reason)
        print("总Token：", sync_result.total_tokens)
        print("工具调用：", sync_result.tool_calls)

        # 测试2：异步并发调用
        print("\n===== 异步并发调用 =====")

        questions = [
            "一句话介绍FastAPI",
            "一句话介绍asyncio",
            "一句话介绍Pydantic",
        ]

        results = await asyncio.gather(
            *(
                llm.acomplete(
                    [{"role": "user", "content": question}]
                )
                for question in questions
            )
        )

        for question, result in zip(questions, results):
            print("\n问题：", question)
            print("回答：", result.content)
            print("输入Token：", result.prompt_tokens)
            print("输出Token：", result.completion_tokens)
            print("总Token：", result.total_tokens)
            print("停止原因：", result.finish_reason)

    finally:
        llm.close()
        await llm.aclose()


if __name__ == "__main__":
    asyncio.run(main())
