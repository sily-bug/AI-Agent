
import json
import os
import re

from dataclasses import dataclass

from dotenv import load_dotenv

from agents import (
    Agent,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
    RunConfig,
    RunContextWrapper,
    Runner,
    function_tool,
)
from agents.items import ToolCallItem, ToolCallOutputItem


# ==========================================================
# 1. 业务层：不依赖 LangChain 或 Agents SDK
# ==========================================================

@dataclass(frozen=True)
class Principal:
    user_id: str
    department: str


class IssueCatalog:
    """教学用内存业务数据。"""

    def __init__(self):
        self.issues = {
            "BUG-102": {
                "owner": "dev-01",
                "status": "fixed",
                "version": "v2.3.1",
            },
            "BUG-203": {
                "owner": "dev-02",
                "status": "open",
                "version": None,
            },
        }

        self.releases = {
            "v2.3.1": "已发布",
            "v2.4.0": "计划发布",
        }

    def query_issue(
        self,
        principal: Principal,
        issue_id: str,
    ) -> dict:

        if not re.fullmatch(r"BUG-[0-9]+", issue_id):
            return {
                "ok": False,
                "code": "INVALID_ID",
                "message": "工单编号格式不合法",
            }

        issue = self.issues.get(issue_id)

        # 将不存在和不可访问统一处理，
        # 避免向未授权用户泄露资源存在性。
        if issue is None or issue["owner"] != principal.user_id:
            return {
                "ok": False,
                "code": "NOT_ACCESSIBLE",
                "message": "未找到可访问的工单",
            }

        return {
            "ok": True,
            "issue_id": issue_id,
            "status": issue["status"],
            "version": issue["version"],
        }

    def query_release(
        self,
        version: str,
    ) -> dict:

        if version not in self.releases:
            return {
                "ok": False,
                "code": "NOT_FOUND",
                "message": "版本不存在",
            }

        return {
            "ok": True,
            "version": version,
            "release_status": self.releases[version],
        }


# ==========================================================
# 2. 运行上下文：由服务端提供可信身份
# ==========================================================

@dataclass
class AppContext:
    principal: Principal
    catalog: IssueCatalog


def create_context(user_id: str = "dev-01") -> AppContext:
    """模拟服务端已完成身份认证。"""

    return AppContext(
        principal=Principal(
            user_id=user_id,
            department="研发",
        ),
        catalog=IssueCatalog(),
    )


# ==========================================================
# 3. SDK Function Tools
# ==========================================================

@function_tool(failure_error_function=None)
def query_issue(
    ctx: RunContextWrapper[AppContext],
    issue_id: str,
) -> str:
    """查询当前用户有权访问的研发工单。"""

    payload = ctx.context.catalog.query_issue(
        principal=ctx.context.principal,
        issue_id=issue_id,
    )

    return json.dumps(
        payload,
        ensure_ascii=False,
    )


@function_tool(failure_error_function=None)
def query_release(
    ctx: RunContextWrapper[AppContext],
    version: str,
) -> str:
    """查询软件版本的发布状态。"""

    # 示例中版本发布状态为内部员工可查资料。
    # 私有版本信息需额外增加资源授权检查。
    if not ctx.context.principal.user_id:
        raise PermissionError("缺少可信用户身份")

    payload = ctx.context.catalog.query_release(version)

    return json.dumps(
        payload,
        ensure_ascii=False,
    )


# ==========================================================
# 4. 模型与 Agent
# ==========================================================

INSTRUCTIONS = """
你是企业研发工单查询助手。

1. 用户询问工单时，使用 query_issue。
2. 用户询问软件版本时，使用 query_release。
3. 如果版本号依赖工单查询结果，先查询工单。
4. 只能根据工具返回的真实数据回答。
5. 当工具返回 ok=false 时，不得声称查询成功。
6. 不得编造工单状态或发布信息。
7. 当前 Agent 只允许查询，不允许修改工单。
"""


def create_deepseek_model():
    """使用已有 DeepSeek API。"""

    load_dotenv()

    api_key = os.getenv("DEEPSEEK_API_KEY")

    if not api_key:
        raise RuntimeError("缺少 DEEPSEEK_API_KEY")

    client = AsyncOpenAI(
        api_key=api_key,
        base_url=os.getenv(
            "DEEPSEEK_BASE_URL",
            "https://api.deepseek.com",
        ),
        timeout=30.0,
    )

    return OpenAIChatCompletionsModel(
        model=os.getenv(
            "DEEPSEEK_MODEL",
            "deepseek-flash",
        ),
        openai_client=client,
    )


def build_sdk_agent(model) -> Agent[AppContext]:
    return Agent[AppContext](
        name="IssueQueryAssistant",
        instructions=INSTRUCTIONS,
        model=model,
        tools=[
            query_issue,
            query_release,
        ],
    )


# ==========================================================
# 5. 执行结果与报告
# ==========================================================

def summarize_run(result) -> dict:
    """从 SDK 执行记录中提取工具和业务状态。"""

    calls = []
    outputs = []

    for item in result.new_items:

        if isinstance(item, ToolCallItem):
            calls.append({
                "name": item.tool_name,
                "call_id": item.call_id,
            })

        elif isinstance(item, ToolCallOutputItem):
            raw = item.output

            try:
                data = json.loads(raw) if isinstance(
                    raw, str
                ) else raw

                if (
                    not isinstance(data, dict)
                    or not isinstance(data.get("ok"), bool)
                ):
                    raise ValueError("工具返回结构不合法")

            except (ValueError, TypeError):
                data = {
                    "ok": False,
                    "code": "UNPARSEABLE_OUTPUT",
                }

            outputs.append({
                "call_id": item.call_id,
                "data": data,
            })

    if not outputs:
        tool_status = "no_tool_result"
    elif any(
        item["data"].get("ok") is not True
        for item in outputs
    ):
        tool_status = "business_error"
    else:
        tool_status = "all_tools_ok"

    return {
        "runner_finished": result.final_output is not None,
        "final_output": result.final_output,
        "tool_calls": calls,
        "tool_outputs": outputs,
        "tool_status": tool_status,

        # 不因工具成功就自动认定模型最终回答正确。
        "task_status": "unverified",
    }


async def execute_sdk_agent(
    agent: Agent,
    question: str,
    context: AppContext,
    max_turns: int = 5,
):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("问题不能为空")

    result = await Runner.run(
        agent,
        question,
        context=context,
        max_turns=max_turns,
        run_config=RunConfig(
            tracing_disabled=True,
        ),
    )

    return result, summarize_run(result)
