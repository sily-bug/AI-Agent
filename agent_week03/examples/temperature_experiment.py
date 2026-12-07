import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# 1. 加载环境变量
project_root = Path(__file__).resolve().parents[1]
load_dotenv(project_root / ".env")

api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise RuntimeError("缺少 DEEPSEEK_API_KEY")

# 2. 初始化客户端
client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com",
    timeout=30.0,
    max_retries=0,
)

# 3. 固定实验输入
messages = [
    {
        "role": "system",
        "content": "你是一名富有创意的产品命名专家。"
    },
    {
        "role": "user",
        "content": (
            "请为一个帮助程序员排查Bug的AI助手"
            "起一个简洁有辨识度的中文名字。"
            "只输出一个名字，不要解释。"
        )
    }
]


def run_experiment(temperature: float, n: int = 8):
    print(f"\n===== Temperature = {temperature} =====")

    results = []
    total_tokens = 0

    for i in range(n):
        response = client.chat.completions.create(
            model="deepseek-flash",
            messages=messages,
            temperature=temperature,
            max_tokens=100,
            extra_body={
                "thinking": {"type": "disabled"}
            }
        )

        choice = response.choices[0]
        content = choice.message.content or ""

        results.append(content)

        if response.usage is not None:
            total_tokens += response.usage.total_tokens

        print(
            f"第{i + 1}次：{content} "
            f"(finish_reason={choice.finish_reason})"
        )

    unique_count = len(set(results))

    print("\n===== 本组统计 =====")
    print("请求次数：", n)
    print("不同回答数：", unique_count)
    print("总Token消耗：", total_tokens)

    return results


if __name__ == "__main__":
    low_results = run_experiment(0.2)
    high_results = run_experiment(1.5)

    print("\n===== 最终对比 =====")
    print("低温不同回答数：", len(set(low_results)))
    print("高温不同回答数：", len(set(high_results)))