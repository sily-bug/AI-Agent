
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class QueryIssueArgs(BaseModel):
    """查询工单的输入参数。"""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    issue_id: str = Field(
        ...,
        pattern=r"^BUG-[0-9]+$",
        description="工单编号，例如 BUG-102",
    )


class QueryReleaseArgs(BaseModel):
    """查询发布版本的输入参数。"""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    version: str = Field(
        ...,
        pattern=r"^v[0-9]+\.[0-9]+\.[0-9]+$",
        description="版本编号，例如 v2.3.1",
    )


class UpdateIssueArgs(BaseModel):
    """修改工单的输入参数。"""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    issue_id: str = Field(
        ...,
        pattern=r"^BUG-[0-9]+$",
    )

    status: Literal[
        "open",
        "fixed",
        "closed",
    ] = Field(
        ...,
        description="要更新的工单状态",
    )
