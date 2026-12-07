
"""Day 4: Agent 执行可靠性控制模块，Python 3.11+。"""

import asyncio
import json
import random
import time

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, TypeVar


T = TypeVar("T")


class RetryableError(Exception):
    """已经分类为可重试的临时故障。"""

    def __init__(
        self,
        message: str,
        retry_after_s: float | None = None,
    ):
        super().__init__(message)
        self.retry_after_s = retry_after_s


class BusinessToolError(Exception):
    """
    可以安全告知模型的业务错误。
    该异常约定：操作未产生外部副作用。
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.public_message = message


class TotalBudgetExceeded(Exception):
    pass


class RetryExhausted(Exception):
    def __init__(self, last_error: Exception):
        self.last_error = last_error
        super().__init__(type(last_error).__name__)


class DuplicateToolCall(Exception):
    pass


class ToolBudgetExceeded(Exception):
    pass


@dataclass(frozen=True)
class ReliabilityPolicy:
    model_timeout_s: float = 8.0
    tool_timeout_s: float = 5.0
    total_timeout_s: float = 30.0

    model_max_attempts: int = 2
    read_tool_max_attempts: int = 2

    base_delay_s: float = 0.05
    max_delay_s: float = 1.0
    jitter_ratio: float = 0.2

    max_tool_calls: int = 8
    duplicate_limit: int = 2

    read_only_tools: frozenset[str] = field(
        default_factory=frozenset
    )

    repeat_exempt_tools: frozenset[str] = field(
        default_factory=frozenset
    )

    def __post_init__(self):
        for name in (
            "model_timeout_s",
            "tool_timeout_s",
            "total_timeout_s",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")

        for name in (
            "model_max_attempts",
            "read_tool_max_attempts",
            "max_tool_calls",
            "duplicate_limit",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(
                    f"{name} must be a positive integer"
                )

        if (
            self.base_delay_s < 0
            or self.max_delay_s < 0
        ):
            raise ValueError(
                "delays must be non-negative"
            )

        if not 0 <= self.jitter_ratio <= 1:
            raise ValueError(
                "jitter_ratio must be in [0, 1]"
            )


@dataclass(frozen=True)
class ToolExecutionResult:
    ok: bool
    content: str = ""
    error_code: str | None = None
    recoverable: bool = False
    uncertain_side_effect: bool = False

    def to_tool_message(self) -> str:
        if self.ok:
            return self.content

        return json.dumps(
            {
                "ok": False,
                "code": self.error_code,
                "message": self.content,
            },
            ensure_ascii=False,
        )


class ExecutionGuard:
    """
    每次 Agent.run 创建一个新的 Guard。
    不跨任务共享计数器。
    """

    def __init__(self, policy: ReliabilityPolicy):
        self.policy = policy

        self.deadline = (
            time.monotonic()
            + policy.total_timeout_s
        )

        self.model_api_attempts = 0
        self.tool_attempts = 0
        self.tool_requests = 0

        self._fingerprints: Counter[str] = Counter()

    def _remaining(self) -> float:
        remaining = (
            self.deadline - time.monotonic()
        )

        if remaining <= 0:
            raise TotalBudgetExceeded(
                "agent deadline exhausted"
            )

        return remaining

    async def _execute(
        self,
        factory: Callable[[], Awaitable[T]],
        *,
        timeout_s: float,
        max_attempts: int,
        kind: str,
    ) -> T:

        for attempt in range(
            1, max_attempts + 1
        ):
            limit = min(
                timeout_s,
                self._remaining(),
            )

            if kind == "model":
                self.model_api_attempts += 1
            else:
                self.tool_attempts += 1

            try:
                return await asyncio.wait_for(
                    factory(),
                    timeout=limit,
                )

            except (
                TimeoutError,
                RetryableError,
            ) as exc:

                # 判断是否已经耗尽整体预算。
                self._remaining()

                if attempt == max_attempts:
                    raise RetryExhausted(
                        exc
                    ) from exc

                # 指数退避。
                delay = min(
                    self.policy.max_delay_s,
                    self.policy.base_delay_s
                    * 2 ** (attempt - 1),
                )

                # 随机扰动。
                delay *= (
                    1 + random.uniform(
                        0,
                        self.policy.jitter_ratio,
                    )
                )

                # 服务端要求的最短等待时间。
                if (
                    isinstance(exc, RetryableError)
                    and exc.retry_after_s is not None
                ):
                    delay = max(
                        delay,
                        max(0.0, exc.retry_after_s),
                    )

                # 剩余时间不足，不继续重试。
                if delay >= self._remaining():
                    raise TotalBudgetExceeded(
                        "not enough time "
                        "for next attempt"
                    )

                await asyncio.sleep(delay)

        raise AssertionError("unreachable")

    async def call_model(
        self,
        factory: Callable[[], Awaitable[T]],
    ) -> T:

        return await self._execute(
            factory,
            timeout_s=self.policy.model_timeout_s,
            max_attempts=self.policy.model_max_attempts,
            kind="model",
        )

    def register_tool_call(
        self,
        call: Any,
    ) -> None:

        self._remaining()

        # 检查工具调用请求预算。
        if (
            self.tool_requests
            >= self.policy.max_tool_calls
        ):
            raise ToolBudgetExceeded(
                "tool request budget exhausted"
            )

        self.tool_requests += 1

        # 特定工具可配置重复调用例外。
        if (
            call.name
            in self.policy.repeat_exempt_tools
        ):
            return

        # 参数规范化，忽略字典字段顺序。
        fingerprint = json.dumps(
            [call.name, call.arguments],
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        self._fingerprints[fingerprint] += 1

        if (
            self._fingerprints[fingerprint]
            > self.policy.duplicate_limit
        ):
            raise DuplicateToolCall(
                "duplicate tool call "
                "threshold exceeded"
            )

    async def call_tool(
        self,
        call: Any,
        executor: Callable[
            [Any],
            Awaitable[str],
        ],
    ) -> ToolExecutionResult:

        read_only = (
            call.name
            in self.policy.read_only_tools
        )

        # 未声明为只读的工具，不自动重试。
        attempts = (
            self.policy.read_tool_max_attempts
            if read_only
            else 1
        )

        try:
            output = await self._execute(
                lambda: executor(call),
                timeout_s=self.policy.tool_timeout_s,
                max_attempts=attempts,
                kind="tool",
            )

            if not isinstance(output, str):
                raise TypeError(
                    "tool executor must return str"
                )

            return ToolExecutionResult(
                ok=True,
                content=output,
            )

        except BusinessToolError as exc:
            # 可由模型重新决策的业务错误。
            return ToolExecutionResult(
                ok=False,
                content=exc.public_message,
                error_code=exc.code,
                recoverable=True,
            )

        except RetryExhausted as exc:
            if read_only:
                # 只读工具重试耗尽：
                # 允许模型考虑其他方案。
                return ToolExecutionResult(
                    ok=False,
                    content=(
                        "查询暂时不可用，"
                        "请调整方案或说明无法完成。"
                    ),
                    error_code=(
                        "READ_TOOL_TEMPORARY_FAILURE"
                    ),
                    recoverable=True,
                )

            # 写操作不确定是否已经执行成功。
            return ToolExecutionResult(
                ok=False,
                content=(
                    "写操作结果未确认，"
                    "禁止自动重试；"
                    "需要通过业务请求 ID 核实。"
                ),
                error_code="WRITE_OUTCOME_UNCERTAIN",
                recoverable=False,
                uncertain_side_effect=True,
            )

        except TotalBudgetExceeded:
            if not read_only:
                return ToolExecutionResult(
                    ok=False,
                    content=(
                        "写操作超时且结果未确认；"
                        "需要核实业务执行状态。"
                    ),
                    error_code=(
                        "WRITE_OUTCOME_UNCERTAIN"
                    ),
                    recoverable=False,
                    uncertain_side_effect=True,
                )
            raise

        except Exception:
            return ToolExecutionResult(
                ok=False,
                content=(
                    "工具发生不可恢复的执行错误。"
                ),
                error_code="TOOL_FATAL_ERROR",
                recoverable=False,
            )
