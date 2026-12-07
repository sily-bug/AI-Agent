"""
执行可靠性。

HTTP/SDK 适配器识别技术错误；
ExecutionGuard 决定是否允许重试。
"""

from __future__ import annotations

import asyncio
import json
import random
import time

from collections import Counter
from dataclasses import dataclass
from typing import Awaitable, Callable, TypeVar

from ..domain.errors import (
    AgentError,
    TemporaryFailure,
    BusinessFailure,
    BudgetExceeded,
    RetryExhausted,
)

from ..domain.models import (
    ToolCall,
    ToolOutcome,
)


T = TypeVar("T")


@dataclass(frozen=True)
class ReliabilityPolicy:

    model_timeout_s: float = 8.0
    tool_timeout_s: float = 5.0
    active_budget_s: float = 30.0

    model_max_attempts: int = 2
    read_max_attempts: int = 3

    max_model_rounds: int = 7
    max_tool_calls: int = 8
    duplicate_limit: int = 2

    base_delay_s: float = 0.05
    max_delay_s: float = 0.5
    jitter_ratio: float = 0.2

    def __post_init__(self):

        for key in (
            "model_timeout_s",
            "tool_timeout_s",
            "active_budget_s",
        ):
            if getattr(self, key) <= 0:
                raise ValueError(
                    f"{key} must be > 0"
                )

        for key in (
            "model_max_attempts",
            "read_max_attempts",
            "max_model_rounds",
            "max_tool_calls",
            "duplicate_limit",
        ):
            value = getattr(self, key)

            if type(value) is not int or value < 1:
                raise ValueError(
                    f"{key} must be positive int"
                )

        if (
            min(
                self.base_delay_s,
                self.max_delay_s,
            ) < 0
            or not 0 <= self.jitter_ratio <= 1
        ):
            raise ValueError(
                "invalid retry delay"
            )


class ExecutionGuard:

    def __init__(
        self,
        policy: ReliabilityPolicy,
    ):

        self.policy = policy

        self.deadline = (
            time.monotonic()
            + policy.active_budget_s
        )

        self.model_attempts = 0
        self.tool_attempts = 0
        self.tool_requests = 0

        self._seen_call_ids: set[str] = set()

        self._fingerprints: Counter[str] = Counter()

    def new_active_segment(self):
        """
        审批恢复开启新的活跃执行段。

        不重置模型轮次、工具次数、
        重复调用指纹及实际尝试计数。
        """

        self.deadline = (
            time.monotonic()
            + self.policy.active_budget_s
        )

    def remaining(self) -> float:

        remaining = (
            self.deadline
            - time.monotonic()
        )

        if remaining <= 0:
            raise BudgetExceeded()

        return remaining

    def register_tool(
        self,
        call: ToolCall,
        *,
        repeat_exempt=False,
    ):

        self.remaining()

        if (
            self.tool_requests
            >= self.policy.max_tool_calls
        ):
            raise AgentError(
                "TOOL_BUDGET_EXCEEDED"
            )

        if call.call_id in self._seen_call_ids:
            raise AgentError(
                "DUPLICATE_TOOL_CALL_ID"
            )

        fingerprint = json.dumps(
            [
                call.name,
                call.arguments,
            ],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

        if (
            not repeat_exempt
            and self._fingerprints[fingerprint]
            >= self.policy.duplicate_limit
        ):
            raise AgentError(
                "DUPLICATE_TOOL_CALL"
            )

        self.tool_requests += 1

        self._seen_call_ids.add(
            call.call_id
        )

        if not repeat_exempt:
            self._fingerprints[fingerprint] += 1

    async def _run(
        self,
        factory: Callable[
            [], Awaitable[T]
        ],
        *,
        per_call_timeout: float,
        attempts: int,
        kind: str,
    ) -> T:

        for number in range(
            1,
            attempts + 1,
        ):

            limit = min(
                self.remaining(),
                per_call_timeout,
            )

            if kind == "model":
                self.model_attempts += 1
            else:
                self.tool_attempts += 1

            try:
                return await asyncio.wait_for(
                    factory(),
                    timeout=limit,
                )

            except (
                TemporaryFailure,
                TimeoutError,
            ) as exc:

                # 判断是单次超时，
                # 还是整体活跃预算耗尽。
                self.remaining()

                if number == attempts:
                    raise RetryExhausted(
                        exc
                    ) from exc

                # 指数退避：
                # base_delay * 2^(number-1)
                backoff = min(
                    self.policy.max_delay_s,
                    self.policy.base_delay_s
                    * 2 ** (number - 1),
                )

                # 随机抖动，降低同时重试的冲击。
                backoff *= 1 + random.uniform(
                    0,
                    self.policy.jitter_ratio,
                )

                # 外部服务建议的 Retry-After。
                if (
                    isinstance(
                        exc,
                        TemporaryFailure,
                    )
                    and exc.retry_after_s is not None
                ):
                    backoff = max(
                        backoff,
                        max(
                            0,
                            exc.retry_after_s,
                        ),
                    )

                if backoff >= self.remaining():
                    raise BudgetExceeded()

                await asyncio.sleep(
                    backoff
                )

        raise AssertionError(
            "unreachable"
        )

    async def model(
        self,
        factory: Callable[
            [], Awaitable[T]
        ],
    ) -> T:

        # 模型 API 调用允许对已识别的临时故障
        # 进行有限次重试。
        return await self._run(
            factory,
            per_call_timeout=(
                self.policy.model_timeout_s
            ),
            attempts=(
                self.policy.model_max_attempts
            ),
            kind="model",
        )

    async def tool(
        self,
        factory: Callable[
            [], Awaitable[str]
        ],
        *,
        read_only: bool,
    ) -> ToolOutcome:

        # 执行前预算已耗尽：
        # 不应启动新的工具请求。
        try:
            self.remaining()

        except BudgetExceeded:
            return ToolOutcome(
                False,
                code="ACTIVE_BUDGET_EXCEEDED",
            )

        try:
            output = await self._run(
                factory,
                per_call_timeout=(
                    self.policy.tool_timeout_s
                ),
                attempts=(
                    self.policy.read_max_attempts
                    if read_only
                    else 1
                ),
                kind="tool",
            )

            if not isinstance(output, str):
                raise TypeError(
                    "tool must return string"
                )

            return ToolOutcome(
                True,
                output,
            )

        except BusinessFailure as exc:
            # 明确无副作用的业务拒绝：
            # 可回传模型进行重新规划。
            return ToolOutcome(
                False,
                exc.public_message,
                exc.code,
                recoverable=True,
            )

        except (
            RetryExhausted,
            BudgetExceeded,
        ):

            if read_only:
                return ToolOutcome(
                    False,
                    "查询暂不可用",
                    "READ_UNAVAILABLE",
                    recoverable=True,
                )

            # 写入已经尝试，但未收到可信结果。
            # 不允许自动重复提交。
            return ToolOutcome(
                False,
                "写入结果未知，需要状态核实",
                "WRITE_OUTCOME_UNKNOWN",
                uncertain=True,
            )

        except Exception:

            if read_only:
                return ToolOutcome(
                    False,
                    "工具执行失败",
                    "TOOL_FAILED",
                )

            return ToolOutcome(
                False,
                "写入结果未知，需要状态核实",
                "WRITE_OUTCOME_UNKNOWN",
                uncertain=True,
            )

    async def inspect(
        self,
        factory: Callable[
            [], Awaitable[T]
        ],
    ) -> T | None:
        """
        查询外部业务状态。

        只读，允许有限重试；
        无法核实时返回 None。
        """

        try:
            return await self._run(
                factory,
                per_call_timeout=(
                    self.policy.tool_timeout_s
                ),
                attempts=(
                    self.policy.read_max_attempts
                ),
                kind="tool",
            )

        except (
            RetryExhausted,
            BudgetExceeded,
            TemporaryFailure,
            TimeoutError,
        ):
            return None