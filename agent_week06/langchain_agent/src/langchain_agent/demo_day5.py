
import argparse

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from langchain_core.language_models.fake_chat_models import (
    GenericFakeChatModel,
)

from .agent_day5 import (
    build_issue_agent,
    run_issue_agent,
)
from .issue_service import IssueService, Principal
from .models import create_chat_model


class FakeToolCallingModel(GenericFakeChatModel):
    """
    测试模型：
    按预设顺序返回 AIMessage。

    bind_tools 只用于适配 create_agent，
    不会真的调用远程模型。
    """

    def bind_tools(self, tools, **kwargs):
        return self


def create_mock_model():
    return FakeToolCallingModel(
        messages=iter([
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "query_issue",
                    "args": {
                        "issue_id": "BUG-102",
                    },
                    "id": "call_001",
                    "type": "tool_call",
                }],
            ),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "query_release",
                    "args": {
                        "version": "v2.3.1",
                    },
                    "id": "call_002",
                    "type": "tool_call",
                }],
            ),
            AIMessage(
                content=(
                    "BUG-102 已修复，"
                    "修复版本 v2.3.1 已发布。"
                )
            ),
        ])
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["mock", "real"],
        default="mock",
    )

    args = parser.parse_args()

    service = IssueService()

    principal = Principal(
        user_id="dev-01",
        department="研发",
    )

    if args.mode == "mock":
        model = create_mock_model()
    else:
        model = create_chat_model()

    agent = build_issue_agent(
        model,
        service,
        principal,
    )

    question = (
        "请查询 BUG-102 是否已修复，"
        "并确认其修复版本是否已经发布。"
    )

    state, report = run_issue_agent(
        agent,
        question,
    )

    print("\n========== Agent 执行轨迹 ==========")

    for index, message in enumerate(
        state["messages"], 1
    ):
        print(
            f"\n[{index}]",
            type(message).__name__,
        )

        if isinstance(message, AIMessage):
            if message.tool_calls:
                for call in message.tool_calls:
                    print(
                        "工具请求:",
                        call["name"],
                        call["args"],
                    )
            else:
                print("模型回答:", message.content)

        elif isinstance(message, ToolMessage):
            print("工具状态:", message.status)
            print("工具结果:", message.content)

        elif isinstance(message, HumanMessage):
            print("用户问题:", message.content)

    print("\n========== Agent 执行报告 ==========")

    print("Agent 已结束:", report["agent_finished"])
    print("工具执行状态:", report["tool_execution_status"])
    print("工具调用数:", len(report["tool_calls"]))
    print("最终回答:", report["final_answer"])
    print(
        "业务成功已独立核验:",
        report["task_success_verified"],
    )


if __name__ == "__main__":
    main()
