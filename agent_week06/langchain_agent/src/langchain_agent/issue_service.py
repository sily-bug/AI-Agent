
from dataclasses import dataclass

from langchain_core.tools import ToolException


@dataclass(frozen=True)
class Principal:
    """模拟已经完成认证的用户身份。"""

    user_id: str
    department: str


class ApprovalRequired(PermissionError):
    """写操作缺少审批。"""


class IssueService:
    """教学用内存工单服务。"""

    def __init__(self):
        self.issues = {
            "BUG-102": {
                "status": "fixed",
                "version": "v2.3.1",
                "owner": "dev-01",
            },
            "BUG-203": {
                "status": "open",
                "version": None,
                "owner": "dev-02",
            },
        }

        self.releases = {
            "v2.3.1": "已发布",
            "v2.4.0": "计划发布",
        }

    def query_issue(self, issue_id: str) -> str:
        issue = self.issues.get(issue_id)

        if issue is None:
            raise ToolException(
                f"工单 {issue_id} 不存在"
            )

        return (
            f"工单 {issue_id}："
            f"状态={issue['status']}，"
            f"修复版本={issue['version']}"
        )

    def query_release(self, version: str) -> str:
        if version not in self.releases:
            raise ToolException(
                f"版本 {version} 不存在"
            )

        return (
            f"版本 {version}："
            f"{self.releases[version]}"
        )

    def update_issue(
        self,
        issue_id: str,
        status: str,
        principal: Principal,
        approved: bool,
    ) -> str:

        issue = self.issues.get(issue_id)

        if issue is None:
            raise ToolException(
                f"工单 {issue_id} 不存在"
            )

        # 业务授权：必须属于研发部门，
        # 且只能修改自己负责的工单。
        if (
            principal.department != "研发"
            or issue["owner"] != principal.user_id
        ):
            raise PermissionError(
                "当前用户无权修改该工单"
            )

        # 模拟审批结果：
        # 真实系统必须由可信审批服务提供。
        if not approved:
            raise ApprovalRequired(
                "修改工单需要审批"
            )

        # 所有检查通过后才执行写操作
        issue["status"] = status

        return (
            f"工单 {issue_id} "
            f"状态已更新为 {status}"
        )
