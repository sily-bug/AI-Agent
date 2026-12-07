import asyncio
import os
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from openai import AsyncOpenAI

# 1. 加载 API Key
project_root = Path(__file__).resolve().parents[1]
load_dotenv(project_root / ".env")

api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise RuntimeError("缺少 DEEPSEEK_API_KEY")


# 2. 定义异步模型调用函数
async def ask_llm(client, question: str):
    start = perf_counter()

    response = await client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {"role": "user", "content": question}
        ],
        temperature=0.2,
        max_tokens=100,
        extra_body={
            "thinking": {"type": "disabled"}
        },
    )

    elapsed = perf_counter() - start

    return {
        "question": question,
        "answer": response.choices[0].message.content,
        "elapsed": round(elapsed, 3),
        "tokens": (
            response.usage.total_tokens
            if response.usage is not None
            else None
        ),
    }


# 3. 并发发送三个独立的问题
async def main():
    questions = [
        "请用一句话介绍Python。",
        "请用一句话介绍FastAPI。",
        "请用一句话介绍asyncio。",
    ]

    async with AsyncOpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com",
        timeout=30.0,
        max_retries=0,
    ) as client:

        start = perf_counter()

        results = await asyncio.gather(
            *(ask_llm(client, q) for q in questions)
        )

        total_elapsed = perf_counter() - start

    # 4. 打印所有结果
    for result in results:
        print("\n问题：", result["question"])
        print("回答：", result["answer"])
        print("单次耗时：", result["elapsed"], "秒")
        print("Token：", result["tokens"])

    print("\n总耗时：", round(total_elapsed, 3), "秒")


if __name__ == "__main__":
    asyncio.run(main())