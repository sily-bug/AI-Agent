import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# 1. 加载项目根目录下的 .env
project_root = Path(__file__).resolve().parents[1]
load_dotenv(project_root / ".env")

api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise RuntimeError("缺少 DEEPSEEK_API_KEY")

# 2. 创建客户端
client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com",
    timeout=30.0,
    max_retries=0,
)

# 3. 向 DeepSeek 发送真实请求
response = client.chat.completions.create(
    model="deepseek-flash",
    messages=[
        {
            "role": "system",
            "content": "你是一名Python编程导师。"
        },
        {
            "role": "user",
            "content": "请用一句话介绍Python语言。"
        }
    ],
    temperature=0.2,
    max_tokens=120,
    extra_body={
        "thinking": {"type": "disabled"}
    },
)

# 4. 提取模型响应
choice = response.choices[0]

print("模型回答：")
print(choice.message.content)

print("\n===== 响应信息 =====")
print("模型名称：", response.model)
print("消息角色：", choice.message.role)
print("停止原因：", choice.finish_reason)

if response.usage is not None:
    print("输入Token：", response.usage.prompt_tokens)
    print("输出Token：", response.usage.completion_tokens)
    print("总Token：", response.usage.total_tokens)