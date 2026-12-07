
"""Day 5：可信身份、工具授权、内存审批与恢复执行。"""

from __future__ import annotations

import asyncio
import json
import secrets
import time

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable

from .lifecycle import ToolCall


# ============================================================
# 1. 统一安全异常
# ============================================================

class SecurityError(Exception):
    """对外使用固定错误码，不暴露内部凭据。"""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


# ============================================================
# 2. 可信用户身份
# ============================================================

@dataclass(frozen=True)
class Principal:
    user_id: str
    roles: frozenset[str]
    vendors: frozenset[str]


class DemoAuthenticator:
    """
    教学用模拟认证。

    credentials 应由可信服务端配置提供。
    不是真实的 JWT 或生产级认证系统。
    """

    def __init__(
        self,
        credentials: dict[str, Principal],
    ):
        self._credentials = dict(credentials)

    def authenticate(
        self,
        credential: str,
    ) -> Principal:

        principal = self._credentials.get(
            credential
        )

        if principal is None:
            raise SecurityError(
                "UNAUTHENTICATED"
            )

        return principal

    def replace_principal(
        self,
        credential: str,
        principal: Principal,
    ) -> None:
        """模拟可信身份源中的权限变化。"""

        if credential not in self._credentials:
            raise SecurityError(
                "UNAUTHENTICATED"
            )

        self._credentials[credential] = principal


# ============================================================
# 3. 会话归属管理
# ============================================================

class SessionOwners:

    def __init__(self):
        self._owners: dict[str, str] = {}

    def create(
        self,
        principal: Principal,
    ) -> str:

        session_id = secrets.token_urlsafe(18)

        self._owners[session_id] = (
            principal.user_id
        )

        return session_id

    def verify(
        self,
        principal: Principal,
        session_id: str,
    ) -> None:

        if (
            self._owners.get(session_id)
            != principal.user_id
        ):
            raise SecurityError(
                "SESSION_ACCESS_DENIED"
            )


# ============================================================
# 4. 工具权限规则
# ============================================================

@dataclass(frozen=True)
class ToolRule:
    name: str
    allowed_roles: frozenset[str]
    read_only: bool
    requires_approval: bool
    resource_field: str | None = None

    def __post_init__(self):

        # 教学项目采用保守策略：
        # 写工具必须配置审批。
        if (
            not self.read_only
            and not self.requires_approval
        ):
            raise ValueError(
                "写操作必须配置审批；本日采用保守策略"
            )


class ToolAuthorizer:

    def __init__(self, rules: list[ToolRule]):

        if len(
            {rule.name for rule in rules}
        ) != len(rules):
            raise ValueError(
                "工具规则名称重复"
            )

        self._rules = {
            rule.name: rule
            for rule in rules
        }

    def authorize(
        self,
        principal: Principal,
        call: ToolCall,
    ) -> ToolRule:

        rule = self._rules.get(call.name)

        # 未注册的工具默认拒绝。
        if rule is None:
            raise SecurityError(
                "TOOL_NOT_ALLOWED"
            )

        # 检查角色权限。
        if not (
            principal.roles
            & rule.allowed_roles
        ):
            raise SecurityError(
                "TOOL_NOT_ALLOWED"
            )

        # 检查业务资源访问范围。
        if rule.resource_field is not None:

            resource = call.arguments.get(
                rule.resource_field
            )

            if (
                not isinstance(resource, str)
                or resource not in principal.vendors
            ):
                raise SecurityError(
                    "RESOURCE_ACCESS_DENIED"
                )

        return rule


# ============================================================
# 5. 审批状态与审批记录
# ============================================================

class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"
    EXECUTING = "executing"
    EXECUTED = "executed"
    OUTCOME_UNKNOWN = "outcome_unknown"


@dataclass
class ApprovalRecord:
    approval_id: str
    requester_id: str
    session_id: str
    call_id: str
    tool_name: str
    arguments_json: str
    expires_at: float

    status: ApprovalStatus = (
        ApprovalStatus.PENDING
    )

    reviewed_by: str | None = None

    lock: asyncio.Lock = field(
        default_factory=asyncio.Lock,
        repr=False,
    )


@dataclass(frozen=True)
class ActionResult:
    status: str
    approval_id: str | None = None
    output: str | None = None
    error_code: str | None = None


ToolExecutor = Callable[
    [ToolCall],
    Awaitable[str],
]


# ============================================================
# 6. 统一安全执行入口
# ============================================================

class SecureToolGateway:

    def __init__(
        self,
        auth: DemoAuthenticator,
        sessions: SessionOwners,
        authorizer: ToolAuthorizer,
        executor: ToolExecutor,
        *,
        approval_ttl_s: float = 300.0,
        clock: Callable[
            [], float
        ] = time.monotonic,
    ):

        if approval_ttl_s <= 0:
            raise ValueError(
                "approval_ttl_s 必须大于 0"
            )

        self.auth = auth
        self.sessions = sessions
        self.authorizer = authorizer
        self.executor = executor

        self.approval_ttl_s = approval_ttl_s
        self.clock = clock

        # Day 5 使用进程内存储审批记录。
        self.approvals: dict[
            str, ApprovalRecord
        ] = {}

        # 简化的审计事件。
        self.audit: list[
            tuple[str, str]
        ] = []

    # --------------------------------------------------------
    # 6.1 创建用户会话
    # --------------------------------------------------------

    def create_session(
        self,
        credential: str,
    ) -> str:

        principal = self.auth.authenticate(
            credential
        )

        return self.sessions.create(
            principal
        )

    # --------------------------------------------------------
    # 6.2 保存工具参数快照
    # --------------------------------------------------------

    @staticmethod
    def _snapshot(
        call: ToolCall,
    ) -> str:

        if (
            not isinstance(call, ToolCall)
            or not call.call_id.strip()
            or not call.name.strip()
            or not isinstance(
                call.arguments, dict
            )
        ):
            raise SecurityError(
                "INVALID_TOOL_CALL"
            )

        try:
            return json.dumps(
                call.arguments,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )

        except (ValueError, TypeError):
            raise SecurityError(
                "INVALID_TOOL_CALL"
            ) from None

    # --------------------------------------------------------
    # 6.3 审批有效期检查
    # --------------------------------------------------------

    def _live(
        self,
        record: ApprovalRecord,
    ) -> None:

        if self.clock() >= record.expires_at:

            if record.status in (
                ApprovalStatus.PENDING,
                ApprovalStatus.APPROVED,
            ):
                record.status = (
                    ApprovalStatus.EXPIRED
                )

            raise SecurityError(
                "APPROVAL_EXPIRED"
            )

    # --------------------------------------------------------
    # 6.4 首次工具调用：安全准入
    # --------------------------------------------------------

    async def prepare(
        self,
        credential: str,
        session_id: str,
        call: ToolCall,
    ) -> ActionResult:

        # 1. 从可信认证凭据获取用户身份。
        principal = self.auth.authenticate(
            credential
        )

        # 2. 验证该会话属于当前用户。
        self.sessions.verify(
            principal,
            session_id,
        )

        # 3. 保存参数快照。
        args_json = self._snapshot(call)

        frozen_call = ToolCall(
            call.call_id,
            call.name,
            json.loads(args_json),
        )

        # 4. 检查角色及资源权限。
        rule = self.authorizer.authorize(
            principal,
            frozen_call,
        )

        # 5. 如果需要审批，只创建审批记录。
        #    此时绝对不执行工具。
        if rule.requires_approval:

            approval_id = (
                secrets.token_urlsafe(20)
            )

            self.approvals[
                approval_id
            ] = ApprovalRecord(
                approval_id=approval_id,
                requester_id=principal.user_id,
                session_id=session_id,
                call_id=call.call_id,
                tool_name=call.name,
                arguments_json=args_json,
                expires_at=(
                    self.clock()
                    + self.approval_ttl_s
                ),
            )

            self.audit.append(
                (approval_id, "requested")
            )

            return ActionResult(
                "WAITING_APPROVAL",
                approval_id=approval_id,
            )

        # 6. 无需审批的授权工具直接执行。
        try:
            output = await self.executor(
                frozen_call
            )

            if not isinstance(output, str):
                raise TypeError(
                    "executor must return str"
                )

            return ActionResult(
                "EXECUTED",
                output=output,
            )

        except Exception:
            return ActionResult(
                "FAILED",
                error_code="TOOL_EXECUTION_FAILED",
            )

    # --------------------------------------------------------
    # 6.5 审批人作出决定
    # --------------------------------------------------------

    async def review(
        self,
        approver_credential: str,
        approval_id: str,
        *,
        approve: bool,
    ) -> ActionResult:

        approver = self.auth.authenticate(
            approver_credential
        )

        record = self.approvals.get(
            approval_id
        )

        if record is None:
            raise SecurityError(
                "APPROVAL_NOT_FOUND"
            )

        async with record.lock:

            self._live(record)

            if (
                record.status
                is not ApprovalStatus.PENDING
            ):
                raise SecurityError(
                    "APPROVAL_NOT_PENDING"
                )

            # 仅主管可以审批。
            # 同时禁止申请人自我审批。
            if (
                "manager" not in approver.roles
                or (
                    approver.user_id
                    == record.requester_id
                )
            ):
                raise SecurityError(
                    "APPROVER_NOT_ALLOWED"
                )

            record.reviewed_by = (
                approver.user_id
            )

            record.status = (
                ApprovalStatus.APPROVED
                if approve
                else ApprovalStatus.REJECTED
            )

            self.audit.append(
                (
                    approval_id,
                    record.status.value,
                )
            )

            return ActionResult(
                record.status.value.upper(),
                approval_id=approval_id,
            )

    # --------------------------------------------------------
    # 6.6 审批通过后恢复工具执行
    # --------------------------------------------------------

    async def resume(
        self,
        credential: str,
        session_id: str,
        approval_id: str,
    ) -> ActionResult:

        # 1. 重新认证请求用户。
        principal = self.auth.authenticate(
            credential
        )

        self.sessions.verify(
            principal,
            session_id,
        )

        record = self.approvals.get(
            approval_id
        )

        if record is None:
            raise SecurityError(
                "APPROVAL_NOT_FOUND"
            )

        # 2. 检查审批是否属于当前用户和会话。
        if (
            record.session_id != session_id
            or (
                record.requester_id
                != principal.user_id
            )
        ):
            raise SecurityError(
                "APPROVAL_ACCESS_DENIED"
            )

        # 3. 对同一审批加锁，防止并发重复执行。
        async with record.lock:

            self._live(record)

            if (
                record.status
                is not ApprovalStatus.APPROVED
            ):
                raise SecurityError(
                    "APPROVAL_NOT_APPROVED"
                )

            # 4. 只使用审批时保存的工具和参数。
            original_call = ToolCall(
                record.call_id,
                record.tool_name,
                json.loads(
                    record.arguments_json
                ),
            )

            # 5. 审批等待期间权限可能变化。
            #    实际执行前重新授权。
            self.authorizer.authorize(
                principal,
                original_call,
            )

            # 6. 在执行前消费审批许可。
            #    防止相同审批触发第二次执行。
            record.status = (
                ApprovalStatus.EXECUTING
            )

            self.audit.append(
                (approval_id, "executing")
            )

            # 7. 执行经过批准的原始操作。
            try:
                output = await self.executor(
                    original_call
                )

                if not isinstance(output, str):
                    raise TypeError(
                        "executor must return str"
                    )

            except Exception:

                # 写操作失败后，可能无法确认
                # 外部服务是否已经产生副作用。
                # 不自动重新提交。
                record.status = (
                    ApprovalStatus.OUTCOME_UNKNOWN
                )

                self.audit.append(
                    (
                        approval_id,
                        "outcome_unknown",
                    )
                )

                return ActionResult(
                    "OUTCOME_UNKNOWN",
                    approval_id=approval_id,
                    error_code=(
                        "WRITE_OUTCOME_UNCERTAIN"
                    ),
                )

            # 8. 实际执行成功。
            record.status = (
                ApprovalStatus.EXECUTED
            )

            self.audit.append(
                (approval_id, "executed")
            )

            return ActionResult(
                "EXECUTED",
                approval_id=approval_id,
                output=output,
            )
