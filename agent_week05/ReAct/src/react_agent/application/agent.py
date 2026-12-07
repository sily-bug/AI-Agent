"""完整 ReAct Loop：执行、审批暂停、恢复与状态核实。"""

from __future__ import annotations

import copy
import json

from dataclasses import dataclass

from ..domain.errors import (
    AgentError,
    BudgetExceeded,
    RetryExhausted,
)

from ..domain.models import (
    ApprovalStatus,
    ModelDecision,
    OperationState,
    RunResult,
    RunStatus,
    ToolCall,
    ToolOutcome,
)

from ..infrastructure.auth import DemoAuthenticator

from ..infrastructure.stores import (
    SessionStore,
    SessionState,
)

from .context import ContextManager

from .reliability import (
    ExecutionGuard,
    ReliabilityPolicy,
)

from .tools import ToolGateway


@dataclass
class PendingRun:
    user_input: str
    owner_id: str
    messages: list[dict]
    call: ToolCall
    approval_id: str
    rounds: int
    trace: list[str]
    guard: ExecutionGuard


class ReActAgent:

    def __init__(
        self,
        *,
        llm,
        auth: DemoAuthenticator,
        sessions: SessionStore,
        context: ContextManager,
        gateway: ToolGateway,
        policy: ReliabilityPolicy | None = None,
    ):

        self.llm = llm
        self.auth = auth
        self.sessions = sessions
        self.context = context
        self.gateway = gateway

        self.policy = (
            policy
            or ReliabilityPolicy()
        )

    def create_session(
        self,
        credential: str,
    ) -> str:

        return self.sessions.create(
            self.auth.authenticate(
                credential
            )
        )

    async def review(
        self,
        credential: str,
        approval_id: str,
        *,
        approve: bool,
    ):

        return await self.gateway.approvals.decide(
            credential,
            approval_id,
            approve=approve,
        )

    @staticmethod
    def _result(
        status: RunStatus,
        guard: ExecutionGuard,
        rounds: int,
        trace: list[str],
        *,
        answer=None,
        code=None,
        approval_id=None,
        operation_id=None,
        warnings=(),
    ) -> RunResult:

        return RunResult(
            status=status,
            answer=answer,
            code=code,
            approval_id=approval_id,
            operation_id=operation_id,
            model_rounds=rounds,
            model_attempts=guard.model_attempts,
            tool_requests=guard.tool_requests,
            tool_attempts=guard.tool_attempts,
            trace=tuple([
                *trace,
                status.value,
            ]),
            warnings=tuple(warnings),
        )

    @staticmethod
    def _assistant_call(
        call: ToolCall,
    ) -> dict:

        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": call.call_id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(
                        call.arguments,
                        ensure_ascii=False,
                        allow_nan=False,
                    ),
                },
            }],
        }

    @staticmethod
    def _tool_message(
        call: ToolCall,
        outcome: ToolOutcome,
    ) -> dict:

        return {
            "role": "tool",
            "tool_call_id": call.call_id,
            "name": call.name,
            "content": outcome.to_message(),
        }

    # ====================================================
    # 1. 开始一个新的 Agent 任务
    # ====================================================

    async def run(
        self,
        session_id: str,
        user_input: str,
        *,
        credential: str,
    ) -> RunResult:

        if (
            not isinstance(
                user_input,
                str,
            )
            or not user_input.strip()
        ):
            raise ValueError(
                "user_input cannot be empty"
            )

        principal = self.auth.authenticate(
            credential
        )

        state = self.sessions.get(
            session_id,
            principal,
        )

        async with state.lock:

            guard = ExecutionGuard(
                self.policy
            )

            # 同一会话只允许一个未完成审批任务。
            if state.pending is not None:
                return self._result(
                    RunStatus.FAILED,
                    guard,
                    0,
                    ["blocked"],
                    code="PENDING_RUN_EXISTS",
                )

            try:
                messages = self.context.build(
                    user_id=principal.user_id,
                    user_input=user_input,
                    history=state.history,
                    summary=state.summary,
                )

            except AgentError as exc:
                return self._result(
                    RunStatus.FAILED,
                    guard,
                    0,
                    ["context_error"],
                    code=exc.code,
                )

            except Exception:
                return self._result(
                    RunStatus.FAILED,
                    guard,
                    0,
                    ["context_error"],
                    code="CONTEXT_BUILD_FAILED",
                )

            return await self._loop(
                state,
                credential,
                user_input,
                messages,
                guard,
                rounds=0,
                trace=["running"],
            )

    # ====================================================
    # 2. 审批后继续原来的 Agent 任务
    # ====================================================

    async def resume(
        self,
        session_id: str,
        approval_id: str,
        *,
        credential: str,
    ) -> RunResult:

        principal = self.auth.authenticate(
            credential
        )

        state = self.sessions.get(
            session_id,
            principal,
        )

        async with state.lock:

            pending: PendingRun | None = (
                state.pending
            )

            if (
                pending is None
                or pending.approval_id != approval_id
                or pending.owner_id
                != principal.user_id
            ):
                raise AgentError(
                    "PENDING_RUN_NOT_FOUND"
                )

            record = self.gateway.approvals.get(
                approval_id
            )

            trace = [
                *pending.trace,
                "resume",
            ]

            def result(status, **kwargs):
                return self._result(
                    status,
                    pending.guard,
                    pending.rounds,
                    trace,
                    approval_id=approval_id,
                    operation_id=record.operation_id,
                    **kwargs,
                )

            if (
                record.status
                == ApprovalStatus.PENDING
            ):
                return result(
                    RunStatus.WAITING_APPROVAL
                )

            if (
                record.status
                == ApprovalStatus.OUTCOME_UNKNOWN
            ):
                return result(
                    RunStatus.OUTCOME_UNKNOWN,
                    code="WRITE_OUTCOME_UNKNOWN",
                )

            if (
                record.status
                != ApprovalStatus.APPROVED
            ):

                state.pending = None

                status = (
                    RunStatus.APPROVAL_REJECTED
                    if record.status
                    == ApprovalStatus.REJECTED
                    else RunStatus.FAILED
                )

                return result(
                    status,
                    code=(
                        "APPROVAL_"
                        + record.status.value.upper()
                    ),
                )

            # 审批等待时间不计入新的活跃执行段。
            # 已有调用次数和模型轮次仍保留。
            pending.guard.new_active_segment()

            try:
                call, outcome = (
                    await self.gateway.execute_approved(
                        principal,
                        session_id,
                        approval_id,
                        pending.guard,
                    )
                )

            except AgentError as exc:

                state.pending = None

                return result(
                    RunStatus.FAILED,
                    code=exc.code,
                )

            if outcome.uncertain:

                # 保留待核实任务，
                # 不允许重新执行写操作。
                return result(
                    RunStatus.OUTCOME_UNKNOWN,
                    code=outcome.code,
                )

            state.pending = None

            if (
                not outcome.ok
                and not outcome.recoverable
            ):
                return result(
                    RunStatus.FAILED,
                    code=outcome.code,
                )

            # 使用审批暂停前的工作上下文。
            messages = copy.deepcopy(
                pending.messages
            )

            # 将实际工具结果补回原 ToolCall。
            messages.append(
                self._tool_message(
                    call,
                    outcome,
                )
            )

            return await self._loop(
                state,
                credential,
                pending.user_input,
                messages,
                pending.guard,
                pending.rounds,
                [
                    *trace,
                    "tool_resumed",
                ],
            )

    # ====================================================
    # 3. 写操作结果未知时进行状态核实
    # ====================================================

    async def reconcile(
        self,
        session_id: str,
        approval_id: str,
        *,
        credential: str,
    ) -> RunResult:
        """
        查询原业务操作 ID 的结果。

        不重新提交原写操作。
        """

        principal = self.auth.authenticate(
            credential
        )

        state = self.sessions.get(
            session_id,
            principal,
        )

        async with state.lock:

            pending: PendingRun | None = (
                state.pending
            )

            if (
                pending is None
                or pending.approval_id != approval_id
            ):
                raise AgentError(
                    "PENDING_RUN_NOT_FOUND"
                )

            record = self.gateway.approvals.get(
                approval_id
            )

            trace = [
                *pending.trace,
                "reconcile",
            ]

            # 新的活跃查询阶段，
            # 但累计执行次数不清零。
            pending.guard.new_active_segment()

            check = await self.gateway.reconcile(
                principal,
                session_id,
                approval_id,
                pending.guard,
            )

            if check.state == OperationState.UNKNOWN:

                return self._result(
                    RunStatus.OUTCOME_UNKNOWN,
                    pending.guard,
                    pending.rounds,
                    trace,
                    approval_id=approval_id,
                    operation_id=record.operation_id,
                    code="WRITE_OUTCOME_UNKNOWN",
                )

            if (
                check.state
                == OperationState.NOT_EXECUTED
            ):

                state.pending = None

                return self._result(
                    RunStatus.FAILED,
                    pending.guard,
                    pending.rounds,
                    trace,
                    approval_id=approval_id,
                    operation_id=record.operation_id,
                    code="WRITE_NOT_EXECUTED",
                )

            # 业务服务已经确认提交成功。
            # 恢复原模型上下文，不再次提交订单。
            state.pending = None

            messages = copy.deepcopy(
                pending.messages
            )

            messages.append(
                self._tool_message(
                    pending.call,
                    ToolOutcome(
                        True,
                        check.result,
                    ),
                )
            )

            return await self._loop(
                state,
                credential,
                pending.user_input,
                messages,
                pending.guard,
                pending.rounds,
                [
                    *trace,
                    "write_confirmed",
                ],
            )

    # ====================================================
    # 4. 正常启动与审批恢复共用的 Agent Loop
    # ====================================================

    async def _loop(
        self,
        state: SessionState,
        credential: str,
        user_input: str,
        messages: list[dict],
        guard: ExecutionGuard,
        rounds: int,
        trace: list[str],
    ) -> RunResult:

        def finish(status, **kwargs):
            return self._result(
                status,
                guard,
                rounds,
                trace,
                **kwargs,
            )

        while rounds < self.policy.max_model_rounds:

            rounds += 1

            trace.append(
                f"model_round:{rounds}"
            )

            # --------------------------------------------
            # 4.1 模型调用与重试保护
            # --------------------------------------------

            try:
                raw = await guard.model(
                    lambda: self.llm.generate(
                        messages
                    )
                )

            except BudgetExceeded:
                return finish(
                    RunStatus.TIMEOUT,
                    code="ACTIVE_BUDGET_EXCEEDED",
                )

            except RetryExhausted as exc:

                status = (
                    RunStatus.TIMEOUT
                    if isinstance(
                        exc.last_error,
                        TimeoutError,
                    )
                    else RunStatus.FAILED
                )

                return finish(
                    status,
                    code=type(
                        exc.last_error
                    ).__name__,
                )

            except AgentError as exc:
                return finish(
                    RunStatus.FAILED,
                    code=exc.code,
                )

            except Exception as exc:
                return finish(
                    RunStatus.FAILED,
                    code=type(exc).__name__,
                )

            decision = (
                ModelDecision(
                    final_text=raw
                )
                if isinstance(raw, str)
                else raw
            )

            # --------------------------------------------
            # 4.2 验证模型决策
            # --------------------------------------------

            if (
                not isinstance(
                    decision,
                    ModelDecision,
                )
                or (
                    (decision.final_text is None)
                    == (decision.tool_call is None)
                )
            ):
                return finish(
                    RunStatus.FAILED,
                    code="INVALID_MODEL_RESPONSE",
                )

            # --------------------------------------------
            # 4.3 模型生成最终答复
            # --------------------------------------------

            if decision.final_text is not None:

                answer = decision.final_text

                if (
                    not isinstance(
                        answer,
                        str,
                    )
                    or not answer.strip()
                ):
                    return finish(
                        RunStatus.FAILED,
                        code="INVALID_MODEL_RESPONSE",
                    )

                # 与 Day 1 的规则一致：
                # 任务成功后才提交历史。
                state.history.extend([
                    {
                        "role": "user",
                        "content": user_input,
                    },
                    {
                        "role": "assistant",
                        "content": answer,
                    },
                ])

                state.summary = (
                    self.context.summarize(
                        state.history
                    )
                )

                warnings = []

                # 明确的长期记忆指令，
                # 在本轮成功后才进行写入。
                note = self.context.memory_request(
                    user_input
                )

                if (
                    note
                    and self.context.memory
                ):
                    try:
                        self.context.memory.put(
                            state.owner_id,
                            *note,
                        )

                    except Exception:
                        warnings.append(
                            "LONG_TERM_MEMORY_WRITE_FAILED"
                        )

                return finish(
                    RunStatus.COMPLETED,
                    answer=answer,
                    warnings=warnings,
                )

            # --------------------------------------------
            # 4.4 模型要求调用工具
            # --------------------------------------------

            if (
                rounds
                >= self.policy.max_model_rounds
            ):
                # 没有下一轮模型机会时，
                # 不继续启动新的工具。
                return finish(
                    RunStatus.MAX_ROUNDS,
                    code="MODEL_BUDGET_EXCEEDED",
                )

            principal = self.auth.authenticate(
                credential
            )

            try:
                self.sessions.get(
                    state.session_id,
                    principal,
                )

                # 统一受控工具入口。
                reply = await self.gateway.request(
                    principal,
                    state.session_id,
                    decision.tool_call,
                    guard,
                )

            except AgentError as exc:
                return finish(
                    RunStatus.FAILED,
                    code=exc.code,
                )

            except BudgetExceeded:
                return finish(
                    RunStatus.TIMEOUT,
                    code="ACTIVE_BUDGET_EXCEEDED",
                )

            except Exception as exc:
                return finish(
                    RunStatus.FAILED,
                    code=type(exc).__name__,
                )

            call = reply.call

            # 记录模型发出的工具调用。
            messages.append(
                self._assistant_call(
                    call
                )
            )

            trace.append(
                f"tool_requested:{call.name}"
            )

            # --------------------------------------------
            # 4.5 需要审批：保存任务并暂停
            # --------------------------------------------

            if reply.approval_id:

                record = self.gateway.approvals.get(
                    reply.approval_id
                )

                state.pending = PendingRun(
                    user_input=user_input,
                    owner_id=principal.user_id,
                    messages=copy.deepcopy(
                        messages
                    ),
                    call=call,
                    approval_id=reply.approval_id,
                    rounds=rounds,
                    trace=list(trace),
                    guard=guard,
                )

                return finish(
                    RunStatus.WAITING_APPROVAL,
                    approval_id=reply.approval_id,
                    operation_id=record.operation_id,
                )

            # --------------------------------------------
            # 4.6 普通工具结果处理
            # --------------------------------------------

            outcome = reply.outcome

            if outcome is None:
                return finish(
                    RunStatus.FAILED,
                    code="MISSING_TOOL_RESULT",
                )

            if (
                not outcome.ok
                and not outcome.recoverable
            ):

                status = (
                    RunStatus.TIMEOUT
                    if outcome.code
                    == "ACTIVE_BUDGET_EXCEEDED"
                    else RunStatus.FAILED
                )

                return finish(
                    status,
                    code=outcome.code,
                )

            # 成功或可恢复的业务错误，
            # 都作为 Tool Message 返回模型。
            messages.append(
                self._tool_message(
                    call,
                    outcome,
                )
            )

            trace.append(
                f"tool_result:{call.name}"
            )

        return finish(
            RunStatus.MAX_ROUNDS,
            code="MODEL_BUDGET_EXCEEDED",
        )