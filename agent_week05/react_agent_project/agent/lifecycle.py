
from __future__ import annotations

import json

from dataclasses import dataclass
from enum import Enum
from typing import Any, Awaitable, Callable

from .reliability import (
    DuplicateToolCall,
    ExecutionGuard,
    ReliabilityPolicy,
    RetryExhausted,
    ToolBudgetExceeded,
    TotalBudgetExceeded,
)


# ============================================================
# 1. Agent 运行状态
# ============================================================

class RunStatus(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"
    MAX_ROUNDS_EXCEEDED = "max_rounds_exceeded"
    TIMEOUT = "timeout"


# ============================================================
# 2. 模型工具调用与决策结构
# ============================================================

@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ModelDecision:
    final_text: str | None = None
    tool_call: ToolCall | None = None


# ============================================================
# 3. Agent 执行结果
# ============================================================

@dataclass(frozen=True)
class RunResult:
    status: RunStatus
    answer: str | None

    model_calls: int
    tool_calls: int

    trace: tuple[str, ...]
    error_type: str | None = None

    # Day 4 新增：
    # 区分 Agent 决策轮数与底层实际尝试次数。
    model_api_attempts: int = 0
    tool_attempts: int = 0


ToolExecutor = Callable[
    [ToolCall],
    Awaitable[str],
]


# ============================================================
# 4. Agent 生命周期控制
# ============================================================

class LifecycleAgent:

    def __init__(
        self,
        *,
        llm: Any,
        store: Any,
        tool_executor: ToolExecutor,
        context_manager: Any = None,
        max_model_calls: int = 3,
        reliability_policy: ReliabilityPolicy | None = None,
    ) -> None:

        if (
            type(max_model_calls) is not int
            or max_model_calls < 1
        ):
            raise ValueError(
                "max_model_calls 必须是正整数"
            )

        if (
            reliability_policy is not None
            and not isinstance(
                reliability_policy,
                ReliabilityPolicy,
            )
        ):
            raise TypeError(
                "reliability_policy 必须是 "
                "ReliabilityPolicy 或 None"
            )

        self.llm = llm
        self.store = store
        self.tool_executor = tool_executor
        self.context_manager = context_manager

        self.max_model_calls = max_model_calls

        # Day 4 新增：可选的执行保护策略。
        self.reliability_policy = reliability_policy

    # ========================================================
    # 5. Agent.run
    # ========================================================

    async def run(
        self,
        session_id: str,
        user_input: str,
        *,
        user_id: str | None = None,
    ) -> RunResult:

        if (
            not isinstance(session_id, str)
            or not session_id.strip()
        ):
            raise ValueError(
                "session_id 不能为空"
            )

        if (
            not isinstance(user_input, str)
            or not user_input.strip()
        ):
            raise ValueError(
                "user_input 不能为空"
            )

        state = self.store.get(session_id)

        # 同一 Session 内的执行串行化。
        async with state.lock:

            events = [
                "created",
                "running",
            ]

            model_calls = 0
            tool_calls = 0

            # 每次 run 单独创建 Guard，
            # 不在不同任务之间共享执行计数器。
            guard = (
                ExecutionGuard(
                    self.reliability_policy
                )
                if self.reliability_policy is not None
                else None
            )

            # ------------------------------------------------
            # 5.1 统一执行结束函数
            # ------------------------------------------------

            def finish(
                status: RunStatus,
                *,
                answer: str | None = None,
                error_type: str | None = None,
            ) -> RunResult:

                events.append(status.value)

                return RunResult(
                    status=status,
                    answer=answer,
                    model_calls=model_calls,
                    tool_calls=tool_calls,
                    trace=tuple(events),
                    error_type=error_type,

                    model_api_attempts=(
                        guard.model_api_attempts
                        if guard is not None
                        else model_calls
                    ),

                    tool_attempts=(
                        guard.tool_attempts
                        if guard is not None
                        else tool_calls
                    ),
                )

            # ------------------------------------------------
            # 5.2 构造模型上下文
            # ------------------------------------------------

            try:

                if self.context_manager is None:

                    messages = [
                        *state.messages,
                        {
                            "role": "user",
                            "content": user_input,
                        },
                    ]

                else:

                    messages = self.context_manager.build(
                        history=state.messages,
                        user_input=user_input,
                        user_id=user_id,
                    )

                # 使用临时工作上下文。
                messages = list(messages)

            except Exception as exc:

                events.append(
                    "context_build_failed"
                )

                return finish(
                    RunStatus.FAILED,
                    error_type=type(exc).__name__,
                )

            # ------------------------------------------------
            # 5.3 Agent Loop
            # ------------------------------------------------

            for round_no in range(
                1,
                self.max_model_calls + 1,
            ):

                # Day 4：
                # 每轮模型决策前检查总体时间预算。
                if guard is not None:

                    try:
                        guard._remaining()

                    except TotalBudgetExceeded:

                        events.append(
                            "total_budget_exceeded"
                        )

                        return finish(
                            RunStatus.TIMEOUT,
                            error_type="TotalBudgetExceeded",
                        )

                model_calls += 1

                events.append(
                    f"llm_call:{round_no}"
                )

                # --------------------------------------------
                # 5.4 模型请求与重试
                # --------------------------------------------

                try:

                    if guard is None:

                        # 兼容 Day 3 的旧执行模式。
                        raw = await self.llm.generate(
                            messages
                        )

                    else:

                        # Day 4：通过 Guard 执行模型请求。
                        raw = await guard.call_model(
                            lambda: self.llm.generate(
                                messages
                            )
                        )

                except TotalBudgetExceeded:

                    events.append(
                        "total_budget_exceeded"
                    )

                    return finish(
                        RunStatus.TIMEOUT,
                        error_type="TotalBudgetExceeded",
                    )

                except RetryExhausted as exc:

                    events.append(
                        "llm_retry_exhausted"
                    )

                    # 模型请求多次超时。
                    if isinstance(
                        exc.last_error,
                        TimeoutError,
                    ):
                        return finish(
                            RunStatus.TIMEOUT,
                            error_type="TimeoutError",
                        )

                    # 其他可重试异常已经耗尽次数。
                    return finish(
                        RunStatus.FAILED,
                        error_type="RetryExhausted",
                    )

                except TimeoutError:

                    events.append(
                        "llm_timeout"
                    )

                    return finish(
                        RunStatus.TIMEOUT,
                        error_type="TimeoutError",
                    )

                except Exception as exc:

                    events.append(
                        "llm_failed"
                    )

                    return finish(
                        RunStatus.FAILED,
                        error_type=type(exc).__name__,
                    )

                # --------------------------------------------
                # 5.5 解析模型决策
                # --------------------------------------------

                decision = (
                    ModelDecision(
                        final_text=raw
                    )
                    if isinstance(raw, str)
                    else raw
                )

                if not isinstance(
                    decision,
                    ModelDecision,
                ):

                    events.append(
                        "invalid_model_response"
                    )

                    return finish(
                        RunStatus.FAILED,
                        error_type="InvalidModelResponse",
                    )

                has_final = (
                    decision.final_text is not None
                )

                has_tool = (
                    decision.tool_call is not None
                )

                # 模型不能同时返回最终回答和工具调用，
                # 也不能两者都为空。
                if has_final == has_tool:

                    events.append(
                        "invalid_model_response"
                    )

                    return finish(
                        RunStatus.FAILED,
                        error_type="InvalidModelResponse",
                    )

                # --------------------------------------------
                # 5.6 模型生成最终回答
                # --------------------------------------------

                if has_final:

                    answer = decision.final_text

                    if (
                        not isinstance(answer, str)
                        or not answer.strip()
                    ):

                        events.append(
                            "invalid_model_response"
                        )

                        return finish(
                            RunStatus.FAILED,
                            error_type="InvalidModelResponse",
                        )

                    # 成功提交前再次确认时间预算。
                    if guard is not None:

                        try:
                            guard._remaining()

                        except TotalBudgetExceeded:

                            events.append(
                                "total_budget_exceeded"
                            )

                            return finish(
                                RunStatus.TIMEOUT,
                                error_type="TotalBudgetExceeded",
                            )

                    # 保留 Day 1/2 的历史提交规则。
                    # 只有成功完成时才写入会话历史。
                    state.messages.extend([
                        {
                            "role": "user",
                            "content": user_input,
                        },
                        {
                            "role": "assistant",
                            "content": answer,
                        },
                    ])

                    return finish(
                        RunStatus.COMPLETED,
                        answer=answer,
                    )

                # --------------------------------------------
                # 5.7 模型请求工具调用
                # --------------------------------------------

                call = decision.tool_call

                if (
                    not isinstance(call, ToolCall)
                    or not isinstance(call.call_id, str)
                    or not call.call_id.strip()
                    or not isinstance(call.name, str)
                    or not call.name.strip()
                    or not isinstance(call.arguments, dict)
                ):

                    events.append(
                        "invalid_model_response"
                    )

                    return finish(
                        RunStatus.FAILED,
                        error_type="InvalidModelResponse",
                    )

                # 先检查模型调用预算：
                # 最后一轮不再执行新工具。
                if round_no == self.max_model_calls:

                    events.append(
                        "tool_blocked_by_model_budget"
                    )

                    return finish(
                        RunStatus.MAX_ROUNDS_EXCEEDED
                    )

                # --------------------------------------------
                # 5.8 Day 4：工具执行前保护
                # --------------------------------------------

                if guard is not None:

                    try:

                        guard.register_tool_call(
                            call
                        )

                    except TotalBudgetExceeded:

                        events.append(
                            "total_budget_exceeded"
                        )

                        return finish(
                            RunStatus.TIMEOUT,
                            error_type="TotalBudgetExceeded",
                        )

                    except (
                        DuplicateToolCall,
                        ToolBudgetExceeded,
                    ) as exc:

                        events.append(
                            "tool_blocked_by_policy"
                        )

                        return finish(
                            RunStatus.FAILED,
                            error_type=type(exc).__name__,
                        )

                    except (
                        ValueError,
                        TypeError,
                    ) as exc:

                        events.append(
                            "invalid_tool_arguments"
                        )

                        return finish(
                            RunStatus.FAILED,
                            error_type=type(exc).__name__,
                        )

                # --------------------------------------------
                # 5.9 Assistant Tool Call 消息
                # --------------------------------------------

                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call.call_id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(
                                    call.arguments,
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                })

                events.append(
                    f"tool_requested:{call.name}"
                )

                tool_calls += 1

                # --------------------------------------------
                # 5.10 执行工具
                # --------------------------------------------

                if guard is None:

                    # 兼容 Day 3。
                    try:

                        content = await self.tool_executor(
                            call
                        )

                        if not isinstance(
                            content,
                            str,
                        ):
                            raise TypeError(
                                "tool executor must return str"
                            )

                    except Exception as exc:

                        events.append(
                            f"tool_failed:{call.name}"
                        )

                        return finish(
                            RunStatus.FAILED,
                            error_type=type(exc).__name__,
                        )

                    events.append(
                        f"tool_completed:{call.name}"
                    )

                else:

                    # Day 4：通过执行保护层运行工具。
                    try:

                        outcome = await guard.call_tool(
                            call,
                            self.tool_executor,
                        )

                    except TotalBudgetExceeded:

                        events.append(
                            "total_budget_exceeded"
                        )

                        return finish(
                            RunStatus.TIMEOUT,
                            error_type="TotalBudgetExceeded",
                        )

                    except Exception as exc:

                        events.append(
                            f"tool_failed:{call.name}"
                        )

                        return finish(
                            RunStatus.FAILED,
                            error_type=type(exc).__name__,
                        )

                    # 不可恢复的工具错误。
                    if (
                        not outcome.ok
                        and not outcome.recoverable
                    ):

                        events.append(
                            f"tool_failed:{call.name}"
                        )

                        return finish(
                            RunStatus.FAILED,
                            error_type=(
                                outcome.error_code
                                or "ToolExecutionError"
                            ),
                        )

                    # 成功结果或可恢复错误消息。
                    content = (
                        outcome.to_tool_message()
                    )

                    if outcome.ok:

                        events.append(
                            f"tool_completed:{call.name}"
                        )

                    else:

                        events.append(
                            f"tool_error_returned:{call.name}"
                        )

                # --------------------------------------------
                # 5.11 工具结果回传模型上下文
                # --------------------------------------------

                messages.append({
                    "role": "tool",
                    "tool_call_id": call.call_id,
                    "name": call.name,
                    "content": content,
                })

                # 继续下一轮模型决策。

            # 防御性兜底。
            return finish(
                RunStatus.MAX_ROUNDS_EXCEEDED
            )
