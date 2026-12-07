
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
)


def create_issue_prompt() -> ChatPromptTemplate:
    """创建可复用的研发工单问答模板。"""

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "你是{department}助手。"
            "只能根据提供的已知事实回答问题。"
            "如果事实不足，应明确说明无法确定。"
            "不能编造工单状态或修复版本。"
        ),
        MessagesPlaceholder(
            variable_name="history",
            optional=True,
        ),
        (
            "human",
            "工单编号：{issue_id}\n"
            "已知事实：{facts}\n"
            "用户问题：{question}"
        ),
    ])

    # 固定业务部门，无需每次调用重复传入
    return prompt.partial(
        department="研发工单"
    )
