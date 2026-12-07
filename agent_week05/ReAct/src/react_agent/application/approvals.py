"""审批申请、审批决定、有效期与审计。"""

from __future__ import annotations

import asyncio
import secrets
import time

from ..domain.errors import AgentError

from ..domain.models import (
    ApprovalRecord,
    ApprovalStatus,
    Principal,
    ToolCall,
)

from ..infrastructure.auth import (
    DemoAuthenticator,
)


class ApprovalManager:

    def __init__(
        self,
        auth: DemoAuthenticator,
        *,
        ttl_s=300.0,
    ):

        if ttl_s <= 0:
            raise ValueError(
                "ttl_s must be > 0"
            )

        self.auth = auth
        self.ttl_s = ttl_s

        self.records: dict[
            str, ApprovalRecord
        ] = {}

        self.audit: list[
            tuple[str, str]
        ] = []

    def create(
        self,
        principal: Principal,
        session_id: str,
        call: ToolCall,
        arguments_json: str,
        resource_id: str | None,
    ) -> ApprovalRecord:

        approval_id = secrets.token_urlsafe(20)

        record = ApprovalRecord(
            approval_id=approval_id,

            # 独立的稳定业务操作标识。
            operation_id=secrets.token_urlsafe(24),

            owner_id=principal.user_id,
            session_id=session_id,
            call_id=call.call_id,
            tool_name=call.name,
            arguments_json=arguments_json,
            resource_id=resource_id,
            expires_at=(
                time.monotonic() + self.ttl_s
            ),
            lock=asyncio.Lock(),
        )

        self.records[approval_id] = record

        self.audit.append(
            (approval_id, "created")
        )

        return record

    def get(
        self,
        approval_id: str,
    ) -> ApprovalRecord:

        record = self.records.get(
            approval_id
        )

        if record is None:
            raise AgentError(
                "APPROVAL_NOT_FOUND"
            )

        if record.status in {
            ApprovalStatus.PENDING,
            ApprovalStatus.APPROVED,
        }:

            if (
                time.monotonic()
                >= record.expires_at
            ):
                record.status = ApprovalStatus.EXPIRED

                self.audit.append(
                    (approval_id, "expired")
                )

        return record

    async def decide(
        self,
        credential: str,
        approval_id: str,
        *,
        approve: bool,
    ):

        reviewer = self.auth.authenticate(
            credential
        )

        record = self.get(
            approval_id
        )

        async with record.lock:

            # 锁内重新检查有效期和状态。
            self.get(approval_id)

            if (
                record.status
                != ApprovalStatus.PENDING
            ):
                raise AgentError(
                    "APPROVAL_NOT_PENDING"
                )

            if (
                "manager" not in reviewer.roles
                or reviewer.user_id
                == record.owner_id
            ):
                raise AgentError(
                    "APPROVER_NOT_ALLOWED"
                )

            # 审批人也必须有对应资源的权限。
            if (
                record.resource_id
                and record.resource_id
                not in reviewer.resources
            ):
                raise AgentError(
                    "APPROVER_RESOURCE_DENIED"
                )

            record.reviewer_id = reviewer.user_id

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

            return record.status