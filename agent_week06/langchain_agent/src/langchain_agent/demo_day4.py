
from langchain_core.messages import ToolMessage

from .issue_service import IssueService, Principal
from .tools import build_tools


def main():
    service = IssueService()

    principal = Principal(
        user_id="dev-01",
        department="研发",
    )

    tools = build_tools(
        service,
        principal,
        approved_updates=False,
    )

    print("\n========== 工具列表 ==========")

    for name, item in tools.items():
        print(name, ":", item.description)

    print("\n========== 工具 Schema ==========")

    print(
        tools["query_issue"].args_schema.model_json_schema()
    )

    print("\n========== 查询工单 ==========")

    result = tools["query_issue"].invoke({
        "issue_id": "BUG-102"
    })

    print(result)

    print("\n========== 查询版本 ==========")

    result = tools["query_release"].invoke({
        "version": "v2.3.1"
    })

    print(result)

    print("\n========== 模拟 ToolCall ==========")

    tool_call = {
        "name": "query_issue",
        "args": {
            "issue_id": "BUG-102",
        },
        "id": "call_001",
        "type": "tool_call",
    }

    tool_result = tools["query_issue"].invoke(
        tool_call
    )

    assert isinstance(tool_result, ToolMessage)

    print("返回类型:", type(tool_result).__name__)
    print("调用 ID:", tool_result.tool_call_id)
    print("执行结果:", tool_result.content)

    print("\n========== 写操作审批 ==========")

    try:
        tools["update_issue"].invoke({
            "issue_id": "BUG-102",
            "status": "closed",
        })
    except PermissionError as exc:
        print("写操作被拒绝:", str(exc))

    print(
        "当前工单状态:",
        service.issues["BUG-102"]["status"],
    )


if __name__ == "__main__":
    main()
