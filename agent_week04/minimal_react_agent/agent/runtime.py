
import asyncio
import logging

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Literal

from agent.loop import (
    AgentRunResult,
    InvalidModelResponse,
    LLMCallFailed,
    MaxRoundsExceeded,
    RepeatedToolCall,
    agent_run,
)

from tools.registry import ToolRegistry


logger = logging.getLogger(__name__)


# 对外展示的安全错误信息
ERROR_MESSAGES = {
    "InvalidModelResponse": "模型返回了无效响应",
    "LLMCallFailed": "模型请求或响应适配失败",
    "MaxRoundsExceeded": "任务达到最大模型调用轮数",
    "RepeatedToolCall": "检测到无效的重复工具调用",
    "ValueError": "Agent 运行参数无效",
}


@dataclass
class RunOutcome:

    status: Literal["completed", "failed"]

    result: AgentRunResult | None

    error_type: str | None

    message: str | None

    duration_ms: float


async def run_agent_safely(
    *,
    llm: Any,
    registry: ToolRegistry,
    messages: list[dict[str, Any]],
    allowed_tools: set[str],
    max_rounds: int = 8,
    repeat_limit: int = 3,
) -> RunOutcome:

    start = perf_counter()

    try:

        result = await agent_run(
            llm=llm,
            registry=registry,
            messages=messages,
            allowed_tools=allowed_tools,
            max_rounds=max_rounds,
            repeat_limit=repeat_limit,
        )

    # 保留异步任务的取消语义
    except asyncio.CancelledError:

        logger.info("agent.cancelled")
        raise

    # 已知的 Agent 执行错误
    except (
        InvalidModelResponse,
        LLMCallFailed,
        MaxRoundsExceeded,
        RepeatedToolCall,
        ValueError,
    ) as exc:

        error_type = type(exc).__name__

        logger.warning(
            "agent.failed error_type=%s",
            error_type,
        )

        return RunOutcome(
            status="failed",
            result=None,
            error_type=error_type,
            message=ERROR_MESSAGES[error_type],
            duration_ms=(
                perf_counter() - start
            ) * 1000,
        )

    # 未预期的程序异常
    except Exception:

        logger.exception(
            "agent.failed_unexpected"
        )

        return RunOutcome(
            status="failed",
            result=None,
            error_type="InternalAgentError",
            message="Agent 内部执行异常",
            duration_ms=(
                perf_counter() - start
            ) * 1000,
        )

    # 正常完成
    return RunOutcome(
        status="completed",
        result=result,
        error_type=None,
        message=None,
        duration_ms=(
            perf_counter() - start
        ) * 1000,
    )
