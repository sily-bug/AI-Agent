
import os

from langchain_deepseek import ChatDeepSeek

import os

from pathlib import Path
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek


# 获取项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 加载项目根目录的 .env 文件
load_dotenv(
    dotenv_path=PROJECT_ROOT / ".env",
    override=False,
)

SYSTEM_PROMPT = """
你是企业商品咨询助手。

你可以通过已提供的工具查询商品资料和退货政策。

规则：
1. 如果用户需要具体商品资料，优先调用相应工具。
2. 如果用户同时询问商品资料和退货政策，可以调用两个工具。
3. 只能根据工具提供的数据回答具体商品事实。
4. 不允许编造商品价格、政策或库存信息。
5. 普通问候可以直接回答，不需要调用工具。
6. 工具无法查询到数据时，应明确说明。
7. 不要声称已经执行未实际执行的工具操作。

请用简洁、准确的中文回复。
""".strip()


def create_real_model():
    api_key = os.getenv("DEEPSEEK_API_KEY")

    if not api_key:
        raise RuntimeError(
            "缺少 DEEPSEEK_API_KEY 环境变量"
        )

    return ChatDeepSeek(
        model=os.getenv(
            "DEEPSEEK_MODEL",
            "deepseek-flash",
        ),
        api_key=api_key,
        timeout=30,
        max_retries=1,
        extra_body={
            "thinking": {
                "type": "disabled",
            }
        },
    )
