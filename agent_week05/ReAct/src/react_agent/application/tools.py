"""工具注册、参数校验、授权与统一执行。"""

from __future__ import annotations

import asyncio
import json

from dataclasses import dataclass
from typing import Awaitable, Callable

from ..domain.errors import AgentError

from ..domain.models import (
    ApprovalStatus,
    Invocation,
    OperationCheck,
    OperationState,
    Principal,
    ToolCall,
    ToolOutcome,
)

from .approvals import ApprovalManager
from .reliability import ExecutionGuard


Executor = Callable[
    [Invocation],
    Awaitable[str],
]

StatusLookup = Callable[
    [str],
    Awaitable[OperationCheck],
]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str

    field_types: dict[str, type]
    required: frozenset[str]
    roles: frozenset[str]

    read_only: bool
    approval_required: bool

    resource_field: str | None = None
    repeat_exempt: bool = False

    def __post_init__(self):

        if (
            not self.read_only
            and not self.approval_required
        ):
            raise ValueError(
                "write tool must require approval"
            )

        if not self.required.issubset(
            self.field_types
        ):
            raise ValueError(
                "unknown required field"
            )

        if (
            self.resource_field
            and self.resource_field
            not in self.field_types
        ):
            raise ValueError(
                "unknown resource field"
            )

        if any(
            field_type not in (
                str,
                int,
                float,
                bool,
            )
            for field_type
            in self.field_types.values()
        ):
            raise ValueError(
                "unsupported field type"
            )


@dataclass(frozen=True)
class RegisteredTool:
    spec: ToolSpec
    executor: Executor
    lookup: StatusLookup | None = None


@dataclass(frozen=True)
class GatewayDecision:
    call: ToolCall
    outcome: ToolOutcome | None = None
    approval_id: str | None = None


class ToolRegistry:

    def __init__(self):
        self._data: dict[
            str, RegisteredTool
        ] = {}

    def register(
        self,
        spec: ToolSpec,
        executor: Executor,
        lookup: StatusLookup | None = None,
    ):

        if spec.name in self._data:
            raise ValueError(
                "tool already registered"
            )

        # 写工具必须能按业务操作 ID
        # 查询其最终执行状态。
        if (
            not spec.read_only
            and lookup is None
        ):
            raise ValueError(
                "write tool requires "
                "authoritative status lookup"
            )

        self._data[spec.name] = RegisteredTool(
            spec,
            executor,
            lookup,
        )

    def authorize(
        self,
        principal: Principal,
        call: ToolCall,
    ) -> tuple[
        RegisteredTool,
        ToolCall,
        str,
    ]:

        if (
            not isinstance(call, ToolCall)
            or not isinstance(
                call.call_id,
                str,
            )
            or not call.call_id.strip()
            or not isinstance(
                call.name,
                str,
            )
            or not isinstance(
                call.arguments,
                dict,
            )
        ):
            raise AgentError(
                "INVALID_TOOL_CALL"
            )

        tool = self._data.get(
            call.name
        )

        if (
            tool is None
            or not (
                principal.roles
                & tool.spec.roles
            )
        ):
            raise AgentError(
                "TOOL_NOT_ALLOWED"
            )

        spec = tool.spec
        args = call.arguments

        if (
            not spec.required.issubset(args)
            or not set(args).issubset(
                spec.field_types
            )
        ):
            raise AgentError(
                "INVALID_TOOL_ARGUMENTS"
            )

        # 使用精确类型检查：
        # bool 不能冒充 int。
        for key, value in args.items():
            if (
                type(value)
                is not spec.field_types[key]
            ):
                raise AgentError(
                    "INVALID_TOOL_ARGUMENTS"
                )

        # RBAC 通过后继续检查资源范围。
        if spec.resource_field:

            resource = args.get(
                spec.resource_field
            )

            if (
                not isinstance(resource, str)
                or resource not in principal.resources
            ):
                raise AgentError(
                    "RESOURCE_ACCESS_DENIED"
                )

        # 创建独立的参数快照，
        # 不保留模型传入的可变字典引用。
        try:
            raw = json.dumps(
                args,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )

            clean_args = json.loads(raw)

        except (TypeError, ValueError) as exc:
            raise AgentError(
                "INVALID_TOOL_ARGUMENTS"
            ) from exc

        return (
            tool,
            ToolCall(
                call.call_id,
                call.name,
                clean_args,
            ),
            raw,
        )

    def schemas(self):
        """生成 OpenAI 兼容函数调用 Schema。"""

        mapping = {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
        }

        return [
            {
                "type": "function",
                "function": {
                    "name": tool.spec.name,
                    "description": (
                        tool.spec.description
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            key: {
                                "type": mapping[field_type]
                            }
                            for key, field_type
                            in tool.spec.field_types.items()
                        },
                        "required": sorted(
                            tool.spec.required
                        ),
                        "additionalProperties": False,
                    },
                },
            }
            for tool in self._data.values()
        ]


class ToolGateway:
    """
    模型工具调用的统一受控入口。

    参数验证 -> 授权 -> 调用预算 ->
    人工审批或可靠性保护下执行。
    """

    def __init__(
        self,
        registry: ToolRegistry,
        approvals: ApprovalManager,
    ):

        self.registry = registry
        self.approvals = approvals

    async def request(
        self,
        principal: Principal,
        session_id: str,
        call: ToolCall,
        guard: ExecutionGuard,
    ) -> GatewayDecision:

        tool, clean, raw = (
            self.registry.authorize(
                principal,
                call,
            )
        )

        guard.register_tool(
            clean,
            repeat_exempt=(
                tool.spec.repeat_exempt
            ),
        )

        if tool.spec.approval_required:

            resource = (
                clean.arguments.get(
                    tool.spec.resource_field
                )
                if tool.spec.resource_field
                else None
            )

            record = self.approvals.create(
                principal,
                session_id,
                clean,
                raw,
                resource,
            )

            # 需要审批时绝不执行工具。
            return GatewayDecision(
                clean,
                approval_id=record.approval_id,
            )

        outcome = await guard.tool(
            lambda: tool.executor(
                Invocation(
                    clean.call_id,
                    clean.name,
                    clean.arguments,
                )
            ),
            read_only=True,
        )

        return GatewayDecision(
            clean,
            outcome=outcome,
        )

    async def execute_approved(
        self,
        principal: Principal,
        session_id: str,
        approval_id: str,
        guard: ExecutionGuard,
    ) -> tuple[
        ToolCall,
        ToolOutcome,
    ]:

        record = self.approvals.get(
            approval_id
        )

        if (
            record.owner_id != principal.user_id
            or record.session_id != session_id
        ):
            raise AgentError(
                "APPROVAL_ACCESS_DENIED"
            )

        async with record.lock:

            self.approvals.get(
                approval_id
            )

            if (
                record.status
                != ApprovalStatus.APPROVED
            ):
                raise AgentError(
                    "APPROVAL_NOT_APPROVED"
                )

            # 从审批记录中恢复原工具与原参数。
            call = ToolCall(
                record.call_id,
                record.tool_name,
                json.loads(
                    record.arguments_json
                ),
            )

            # 审批期间权限可能发生变化。
            try:
                tool, clean, raw = (
                    self.registry.authorize(
                        principal,
                        call,
                    )
                )

            except AgentError:

                record.status = (
                    ApprovalStatus.INVALIDATED
                )

                self.approvals.audit.append(
                    (approval_id, "invalidated")
                )

                raise

            if (
                raw != record.arguments_json
                or not tool.spec.approval_required
            ):
                record.status = (
                    ApprovalStatus.INVALIDATED
                )

                raise AgentError(
                    "APPROVAL_OPERATION_MISMATCH"
                )

            # 执行前先消费审批许可。
            record.status = ApprovalStatus.EXECUTING

            self.approvals.audit.append(
                (approval_id, "executing")
            )

            # 使用可信程序生成的业务操作 ID。
            # 不使用模型自行提供的 operation_id。
            invocation = Invocation(
                clean.call_id,
                clean.name,
                clean.arguments,
                operation_id=record.operation_id,
            )

            try:
                outcome = await guard.tool(
                    lambda: tool.executor(
                        invocation
                    ),
                    read_only=False,
                )

            except asyncio.CancelledError:

                record.status = (
                    ApprovalStatus.OUTCOME_UNKNOWN
                )

                self.approvals.audit.append(
                    (
                        approval_id,
                        "outcome_unknown",
                    )
                )

                raise

            if outcome.uncertain:
                record.status = (
                    ApprovalStatus.OUTCOME_UNKNOWN
                )

            elif outcome.ok:
                record.status = (
                    ApprovalStatus.EXECUTED
                )
                record.result = outcome.content

            else:
                record.status = ApprovalStatus.FAILED

            self.approvals.audit.append(
                (
                    approval_id,
                    record.status.value,
                )
            )

            return clean, outcome

    async def reconcile(
        self,
        principal: Principal,
        session_id: str,
        approval_id: str,
        guard: ExecutionGuard,
    ) -> OperationCheck:
        """
        仅对结果未知的写操作进行查询核实。

        不重新提交原写请求。
        """

        record = self.approvals.get(
            approval_id
        )

        if (
            record.owner_id != principal.user_id
            or record.session_id != session_id
        ):
            raise AgentError(
                "APPROVAL_ACCESS_DENIED"
            )

        async with record.lock:

            if (
                record.status
                != ApprovalStatus.OUTCOME_UNKNOWN
            ):
                raise AgentError(
                    "NOT_A_PENDING_UNKNOWN_OPERATION"
                )

            tool = self.registry._data.get(
                record.tool_name
            )

            if tool is None or tool.lookup is None:
                return OperationCheck(
                    OperationState.UNKNOWN
                )

            # 状态查询本身是只读操作，
            # 使用执行保护进行有限重试。
            check = await guard.inspect(
                lambda: tool.lookup(
                    record.operation_id
                )
            )

            if (
                check is None
                or not isinstance(
                    check,
                    OperationCheck,
                )
            ):
                return OperationCheck(
                    OperationState.UNKNOWN
                )

            if (
                check.state == OperationState.COMMITTED
                and not isinstance(
                    check.result,
                    str,
                )
            ):
                return OperationCheck(
                    OperationState.UNKNOWN
                )

            if (
                check.state == OperationState.COMMITTED
                and isinstance(
                    check.result,
                    str,
                )
            ):
                record.status = (
                    ApprovalStatus.EXECUTED
                )

                record.result = check.result

                self.approvals.audit.append(
                    (
                        approval_id,
                        "reconciled_committed",
                    )
                )

            elif (
                check.state
                == OperationState.NOT_EXECUTED
            ):
                record.status = (
                    ApprovalStatus.FAILED
                )

                self.approvals.audit.append(
                    (
                        approval_id,
                        "reconciled_not_executed",
                    )
                )

            return check
        