
from langchain_core.output_parsers import (
    StrOutputParser,
)
from langchain_core.runnables import Runnable

from .prompts import create_issue_prompt


def build_message_chain(model: Runnable) -> Runnable:
    """
    返回完整模型消息的 Chain。

    输入：
        工单问题参数字典

    输出：
        模型原始输出，ChatModel 通常为 AIMessage
    """

    prompt = create_issue_prompt()

    return prompt | model


def build_text_chain(model: Runnable) -> Runnable:
    """
    返回纯文本的 Chain。

    适合只需要文本内容的普通问答。
    不适合依赖 tool_calls 或模型元数据的场景。
    """

    return (
        build_message_chain(model)
        | StrOutputParser()
    )
