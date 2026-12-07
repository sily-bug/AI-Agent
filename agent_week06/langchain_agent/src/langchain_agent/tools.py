
from langchain.tools import tool

from .issue_service import (
    IssueService,
    Principal,
)
from .tool_schemas import (
    QueryIssueArgs,
    QueryReleaseArgs,
    UpdateIssueArgs,
)


def build_tools(
    service: IssueService,
    principal: Principal,
    *,
    approved_updates: bool = False,
) -> dict:
    """
    构建当前请求可使用的工具。

    principal 和 approved_updates
    必须来自可信服务端上下文，
    不能直接使用模型生成的参数。
    """

    @tool(args_schema=QueryIssueArgs)
    def query_issue(issue_id: str) -> str:
        """根据工单编号查询状态与修复版本。"""

        return service.query_issue(issue_id)

    @tool(args_schema=QueryReleaseArgs)
    def query_release(version: str) -> str:
        """根据版本编号查询发布情况。"""

        return service.query_release(version)

    @tool(args_schema=UpdateIssueArgs)
    def update_issue(
        issue_id: str,
        status: str,
    ) -> str:
        """在权限与审批满足后修改工单状态。"""

        return service.update_issue(
            issue_id=issue_id,
            status=status,
            principal=principal,
            approved=approved_updates,
        )

    return {
        "query_issue": query_issue,
        "query_release": query_release,
        "update_issue": update_issue,
    }
