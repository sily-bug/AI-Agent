
import argparse
import asyncio
import json

from agents.testing import (
    ScriptedModel,
    assistant_message,
    function_call,
)

from .sdk_day6 import (
    build_sdk_agent,
    create_context,
    create_deepseek_model,
    execute_sdk_agent,
)


def make_mock_model():
    return ScriptedModel([
        [
            function_call(
                "query_issue",
                {"issue_id": "BUG-102"},
                call_id="call_001",
            ),
        ],
        [
            function_call(
                "query_release",
                {"version": "v2.3.1"},
                call_id="call_002",
            ),
        ],
        [
            assistant_message(
                "BUG-102 已修复，"
                "修复版本 v2.3.1 已发布。"
            ),
        ],
    ])


async def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["mock", "real"],
        default="mock",
    )

    args = parser.parse_args()

    if args.mode == "mock":
        model = make_mock_model()
    else:
        model = create_deepseek_model()

    agent = build_sdk_agent(model)

    context = create_context(
        user_id="dev-01"
    )

    question = (
        "BUG-102 是否已经修复？"
        "它对应的修复版本是否已经发布？"
    )

    result, report = await execute_sdk_agent(
        agent,
        question,
        context,
    )

    print("\n========== 最终回答 ==========")
    print(result.final_output)

    print("\n========== 执行记录 ==========")

    for item in result.new_items:
        print(item.type)

    print("\n========== 执行报告 ==========")

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )

    if args.mode == "mock":
        print("\n模型调用次数:", len(model.calls))
        model.assert_complete()


if __name__ == "__main__":
    asyncio.run(main())
