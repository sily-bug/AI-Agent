from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RunStatus(str, Enum):
    COMPLETED = "completed"
    WAITING_APPROVAL = "waiting_approval"
    APPROVAL_REJECTED = "approval_rejected"
    FAILED = "failed"
    TIMEOUT = "timeout"
    MAX_ROUNDS = "max_rounds"
    OUTCOME_UNKNOWN = "outcome_unknown"


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"
    INVALIDATED = "invalidated"
    EXECUTING = "executing"
    EXECUTED = "executed"
    FAILED = "failed"
    OUTCOME_UNKNOWN = "outcome_unknown"


class OperationState(str, Enum):
    COMMITTED = "committed"

    # 必须由权威业务系统确认从未执行。
    NOT_EXECUTED = "not_executed"

    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Principal:
    user_id: str
    roles: frozenset[str]
    resources: frozenset[str]


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ModelDecision:
    final_text: str | None = None
    tool_call: ToolCall | None = None


@dataclass(frozen=True)
class Invocation:
    call_id: str
    name: str
    arguments: dict[str, Any]

    # 只有可信程序可以设置，模型不可填写。
    operation_id: str | None = None


@dataclass(frozen=True)
class ToolOutcome:
    ok: bool
    content: str = ""
    code: str | None = None
    recoverable: bool = False
    uncertain: bool = False

    def to_message(self) -> str:
        if self.ok:
            return self.content

        import json

        return json.dumps(
            {
                "ok": False,
                "code": self.code,
                "message": self.content,
            },
            ensure_ascii=False,
        )


@dataclass(frozen=True)
class OperationCheck:
    state: OperationState
    result: str | None = None


@dataclass(frozen=True)
class RunResult:
    status: RunStatus
    answer: str | None = None
    code: str | None = None
    approval_id: str | None = None
    operation_id: str | None = None

    model_rounds: int = 0
    model_attempts: int = 0
    tool_requests: int = 0
    tool_attempts: int = 0

    trace: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass
class ApprovalRecord:
    approval_id: str
    operation_id: str
    owner_id: str
    session_id: str
    call_id: str
    tool_name: str
    arguments_json: str
    resource_id: str | None
    expires_at: float

    status: ApprovalStatus = ApprovalStatus.PENDING
    reviewer_id: str | None = None
    result: str | None = None

    lock: Any = field(default=None, repr=False)