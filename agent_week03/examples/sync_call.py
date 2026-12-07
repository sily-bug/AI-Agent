import os
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from openai import OpenAI

# 加载 API Key
project_root = Path(__file__).resolve().parents[1]
load_dotenv(project_root / ".env")

api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise RuntimeError("缺少 DEEPSEEK_API_KEY")

# 创建同步客户端
client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com",
    timeout=30.0,
    max_retries=0,
)

print("1. 开始调用模型")

start = perf_counter()

response = client.chat.completions.create(
    model="deepseek-flash",
    messages=[
        {
            "role": "user",
            "content": "请用一句话解释什么是同步调用。"
        }
    ],
    temperature=0.2,
    max_tokens=120,
    extra_body={
        "thinking": {"type": "disabled"}
    }
)

elapsed = perf_counter() - start

print("2. 已收到模型响应")

choice = response.choices[0]

print("3. 模型回答：", choice.message.content)
print("4. 请求耗时：", round(elapsed, 3), "秒")
print("5. 停止原因：", choice.finish_reason)