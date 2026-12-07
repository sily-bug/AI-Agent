
from typing import Any, Literal

from pydantic import BaseModel, Field


# ==================================================
# 单个工具执行请求
# ==================================================

class ToolExecutionRequest(BaseModel):

    tool_name: str = Field(min_length=1)

    arguments: dict[str, Any] = Field(
        default_factory=dict
    )


# ==================================================
# 单个工具执行响应
# ==================================================

class ToolExecutionResponse(BaseModel):

    tool_name: str

    success: bool

    result: Any | None = None

    error: str | None = None

    error_type: str | None = None

    attempts: int = 0


# ==================================================
# 批量工具执行请求
# ==================================================

class BatchExecutionRequest(BaseModel):

    tasks: list[ToolExecutionRequest] = Field(
        min_length=1,
        max_length=10
    )


# ==================================================
# 普通批量工具执行响应
# ==================================================

class BatchExecutionResponse(BaseModel):

    mode: Literal["sequential", "concurrent"]

    duration_ms: float

    results: list[ToolExecutionResponse]


# ==================================================
# Day7：批量工具执行摘要响应
# ==================================================

class BatchSummaryResponse(BaseModel):

    # 本批次任务总数
    total_tasks: int = Field(ge=0)

    # 成功任务数量
    success_count: int = Field(ge=0)

    # 失败任务数量
    failed_count: int = Field(ge=0)

    # 成功率，范围 0~1
    success_rate: float = Field(ge=0, le=1)

    # 总执行时间，单位毫秒
    duration_ms: float = Field(ge=0)

    # 各任务的完整执行结果
    results: list[ToolExecutionResponse]
