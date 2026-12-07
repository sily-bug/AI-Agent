import os
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from openai import OpenAI

# 1. 加载 API Key
project_root = Path(__file__).resolve().parents[1]
load_dotenv(project_root / ".env")

api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise RuntimeError("缺少 DEEPSEEK_API_KEY")

client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com",
    timeout=60.0,
    max_retries=0,
)

# 2. 固定实验文本
base_text = "这是一段用于测试大模型上下文长度的文本。"

# 三组输入，逐渐增加文本长度
experiments = [
    ("短输入", 1),
    ("中等输入", 30),
    ("长输入", 100),
]


def run_experiment(name: str, repeat_count: int):
    # 3. 生成不同长度的输入
    user_content = base_text * repeat_count

    messages = [
        {
            "role": "system",
            "content": (
                "你是一个响应测试程序。"
                "无论用户输入什么内容，"
                "都只回复'收到'两个字，不要解释。"
            )
        },
        {
            "role": "user",
            "content": user_content
        }
    ]

    # 4. 记录请求时间
    start = perf_counter()

    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=messages,
        temperature=0.2,
        max_tokens=80,
        extra_body={
            "thinking": {"type": "disabled"}
        },
    )

    elapsed = perf_counter() - start

    choice = response.choices[0]
    usage = response.usage

    # 5. 打印实验结果
    print(f"\n===== {name} =====")
    print("输入字符数：", len(user_content))
    print("模型回答：", choice.message.content)
    print("停止原因：", choice.finish_reason)
    print("请求耗时：", round(elapsed, 3), "秒")

    if usage:
        print("输入Token：", usage.prompt_tokens)
        print("输出Token：", usage.completion_tokens)
        print("总Token：", usage.total_tokens)


if __name__ == "__main__":
    for name, repeat_count in experiments:
        run_experiment(name, repeat_count)