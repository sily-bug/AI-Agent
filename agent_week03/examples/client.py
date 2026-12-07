from dataclasses import dataclass
from typing import Any

from openai import OpenAI, AsyncOpenAI
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessageParam,
)


# 1. 统一配置
@dataclass(frozen=True)
class LLMConfig:
    model: str = "deepseek-flash"
    base_url: str = "https://api.deepseek.com"
    timeout: float = 30.0
    max_tokens: int = 120


# 2. 统一响应
@dataclass
class LLMResult:
    content: str | None
    finish_reason: str | None
    total_tokens: int | None
    tool_calls: list[dict[str, Any]]


# 3. 统一响应解析
def parse_response(response: ChatCompletion) -> LLMResult:

    if not response.choices:
        raise ValueError("模型没有返回任何 choice")

    choice = response.choices[0]
    message = choice.message

    return LLMResult(
        content=message.content,
        finish_reason=choice.finish_reason,
        total_tokens=(
            response.usage.total_tokens
            if response.usage is not None
            else None
        ),
        tool_calls=[
            call.model_dump()
            for call in (message.tool_calls or [])
        ],
    )


# 4. 统一客户端
class UnifiedLLMClient:

    def __init__(self, api_key: str, config: LLMConfig):
        self.config = config

        self.sync_client = OpenAI(
            api_key=api_key,
            base_url=config.base_url,
            timeout=config.timeout,
            max_retries=0,
        )

        self.async_client = AsyncOpenAI(
            api_key=api_key,
            base_url=config.base_url,
            timeout=config.timeout,
            max_retries=0,
        )

    # 同步调用
    def complete(
        self,
        messages: list[ChatCompletionMessageParam],
    ) -> LLMResult:

        response = self.sync_client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            max_tokens=self.config.max_tokens,
            temperature=0.2,
            extra_body={"thinking": {"type": "disabled"}},
        )

        return parse_response(response)

    # 异步调用
    async def acomplete(
        self,
        messages: list[ChatCompletionMessageParam],
    ) -> LLMResult:

        response = await self.async_client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            max_tokens=self.config.max_tokens,
            temperature=0.2,
            extra_body={"thinking": {"type": "disabled"}},
        )

        return parse_response(response)

    # 释放同步客户端资源
    def close(self):
        self.sync_client.close()

    # 释放异步客户端资源
    async def aclose(self):
        await self.async_client.close()