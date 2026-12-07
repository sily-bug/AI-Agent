
import argparse
import asyncio

from .models import (
    ask_async,
    ask_sync,
    create_chat_model,
    summarize_response,
)


def show_response(response):
    info = summarize_response(response)

    print("\n========== 模型响应 ==========")
    print("内容:", info["content"])
    print("工具调用:", info["tool_calls"])
    print("Token 用量:", info["usage_metadata"])
    print("结束原因:", info["finish_reason"])


async def async_demo(model):
    response = await ask_async(
        model,
        "用一句话解释什么是 ChatModel。",
    )
    show_response(response)


def multi_turn_demo(model):
    history = []

    first = ask_sync(
        model,
        "请记住：我正在学习 LangChain。",
        history,
    )
    show_response(first)

    second = ask_sync(
        model,
        "我刚才说正在学习什么？",
        history,
    )
    show_response(second)

    print("\n历史消息数量:", len(history))

    for msg in history:
        print(
            type(msg).__name__,
            ":",
            str(msg.content)[:100],
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["sync", "async", "multi"],
        default="sync",
    )

    args = parser.parse_args()

    model = create_chat_model()

    if args.mode == "sync":
        response = ask_sync(
            model,
            "用一句话解释什么是 ChatModel。",
        )
        show_response(response)

    elif args.mode == "async":
        asyncio.run(async_demo(model))

    elif args.mode == "multi":
        multi_turn_demo(model)


if __name__ == "__main__":
    main()
