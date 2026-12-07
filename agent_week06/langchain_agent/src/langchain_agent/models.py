
import os

from dotenv import load_dotenv

from langchain_core.language_models.chat_models import (
    BaseChatModel,
)
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
)

from langchain_deepseek import ChatDeepSeek

from .messages import (
    append_successful_turn,
    build_messages,
)


def create_chat_model() -> BaseChatModel:
    """初始化真实 DeepSeek ChatModel。"""

    load_dotenv()

    if not os.getenv("DEEPSEEK_API_KEY"):
        raise RuntimeError("缺少 DEEPSEEK_API_KEY")

    model_name = os.getenv(
        "DEEPSEEK_MODEL",
        "deepseek-flash",
    )

    return ChatDeepSeek(
        model=model_name,
        temperature=0,
        timeout=30,
        max_retries=1,
    )


def ask_sync(
    model: BaseChatModel,
    question: str,
    history: list[BaseMessage] | None = None,
) -> AIMessage:

    messages = build_messages(question, history)

    response = model.invoke(messages)

    if not isinstance(response, AIMessage):
        raise TypeError("模型未返回 AIMessage")

    if history is not None:
        append_successful_turn(
            history,
            question,
            response,
        )

    return response


async def ask_async(
    model: BaseChatModel,
    question: str,
    history: list[BaseMessage] | None = None,
) -> AIMessage:

    messages = build_messages(question, history)

    response = await model.ainvoke(messages)

    if not isinstance(response, AIMessage):
        raise TypeError("模型未返回 AIMessage")

    if history is not None:
        append_successful_turn(
            history,
            question,
            response,
        )

    return response


def summarize_response(
    response: AIMessage,
) -> dict:

    return {
        "content": response.content,
        "tool_calls": response.tool_calls,
        "usage_metadata": response.usage_metadata,
        "finish_reason": (
            response.response_metadata or {}
        ).get("finish_reason"),
    }
