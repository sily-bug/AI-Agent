
import argparse

from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from .chains import (
    build_message_chain,
    build_text_chain,
)
from .models import create_chat_model
from .prompts import create_issue_prompt


# 教学演示数据，不代表真实工单记录
SAMPLE_INPUT = {
    "issue_id": "BUG-102",
    "facts": (
        "模拟记录：BUG-102 已修复，"
        "修复版本为 v2.3.1。"
    ),
    "question": "该工单是否已修复？修复版本是什么？",
}


def mock_model(prompt_value):
    """代替真实 LLM，返回固定回答。"""
    return AIMessage(
        content=(
            "根据模拟记录，BUG-102 已修复，"
            "修复版本为 v2.3.1。"
        )
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["mock", "real"],
        default="mock",
    )

    args = parser.parse_args()

    if args.mode == "mock":
        model = RunnableLambda(mock_model)
    else:
        model = create_chat_model()

    # 第一步：单独执行 Prompt
    prompt = create_issue_prompt()

    prompt_value = prompt.invoke(SAMPLE_INPUT)

    print("\n========== Prompt 输出 ==========")

    for message in prompt_value.to_messages():
        print(type(message).__name__)
        print(message.content)
        print()

    # 第二步：执行 Prompt → Model
    message_chain = build_message_chain(model)

    result = message_chain.invoke(SAMPLE_INPUT)

    print("\n========== 模型输出 ==========")
    print("类型:", type(result).__name__)
    print("内容:", result.content)

    if isinstance(result, AIMessage):
        print("工具调用:", result.tool_calls)
        print("Token 用量:", result.usage_metadata)

    # 第三步：单独展示文本解析
    text = StrOutputParser().invoke(result)

    print("\n========== 文本解析 ==========")
    print("类型:", type(text).__name__)
    print("结果:", text)

    # Mock 模式额外验证完整组合
    if args.mode == "mock":
        text_chain = build_text_chain(model)

        final_text = text_chain.invoke(SAMPLE_INPUT)

        print("\n========== LCEL 完整组合 ==========")
        print(final_text)


if __name__ == "__main__":
    main()
