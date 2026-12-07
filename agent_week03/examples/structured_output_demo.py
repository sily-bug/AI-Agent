
import asyncio
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

from llm_client.client import (
    LLMConfig,
    UnifiedLLMClient,
    StructuredOutputError,
)


class Issue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Literal[
        "performance", "login", "other"
    ]
    description: str = Field(min_length=1)


class FeedbackAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sentiment: Literal[
        "positive", "neutral", "negative"
    ]

    confidence: float = Field(ge=0.0, le=1.0)

    issues: list[Issue]

    needs_follow_up: bool


async def main():
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env")

    llm = UnifiedLLMClient(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        config=LLMConfig(
            model="deepseek-flash",
            max_tokens=600,
        ),
    )

    try:
        result = await llm.acomplete_structured(
            messages=[
                {
                    "role": "user",
                    "content": (
                        "分析下面的用户反馈："
                        "软件最近打开页面非常慢，"
                        "昨天晚上还无法登录，"
                        "希望尽快处理。"
                    ),
                }
            ],
            response_model=FeedbackAnalysis,
        )

        print("===== Pydantic 结构化结果 =====")

        print(
            result.data.model_dump_json(indent=2)
        )

        print("\n===== 元信息 =====")
        print("finish_reason:", result.finish_reason)
        print("total_tokens:", result.total_tokens)

        print("\n===== 业务字段访问 =====")
        print("sentiment:", result.data.sentiment)
        print(
            "needs_follow_up:",
            result.data.needs_follow_up
        )

        for issue in result.data.issues:
            print(issue.category, ":", issue.description)

    except StructuredOutputError as exc:
        print("结构化输出失败：", exc)

    finally:
        llm.close()
        await llm.aclose()


if __name__ == "__main__":
    asyncio.run(main())
