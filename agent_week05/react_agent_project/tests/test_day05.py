
import asyncio
import pytest

from agent.lifecycle import ToolCall

from agent.security import (
    ApprovalStatus,
    DemoAuthenticator,
    Principal,
    SecureToolGateway,
    SecurityError,
    SessionOwners,
    ToolAuthorizer,
    ToolRule,
)


# ============================================================
# 1. 模拟时钟
# ============================================================

class Clock:

    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def forward(self, seconds):
        self.now += seconds


# ============================================================
# 2. 测试环境
# ============================================================

@pytest.fixture
def env():

    alice = Principal(
        "alice",
        frozenset({"buyer"}),
        frozenset({"A"}),
    )

    bob = Principal(
        "bob",
        frozenset({"staff"}),
        frozenset({"A"}),
    )

    manager = Principal(
        "maria",
        frozenset({"manager"}),
        frozenset({"A", "B"}),
    )

    auth = DemoAuthenticator({
        "alice-token": alice,
        "bob-token": bob,
        "manager-token": manager,
    })

    sessions = SessionOwners()

    rules = ToolAuthorizer([
        ToolRule(
            name="query_quote",
            allowed_roles=frozenset({
                "staff",
                "buyer",
                "manager",
            }),
            read_only=True,
            requires_approval=False,
            resource_field="vendor",
        ),
        ToolRule(
            name="submit_order",
            allowed_roles=frozenset({
                "buyer",
                "manager",
            }),
            read_only=False,
            requires_approval=True,
            resource_field="vendor",
        ),
    ])

    executed = []

    async def executor(call):
        executed.append(
            (
                call.name,
                dict(call.arguments),
            )
        )
        return "OK"

    clock = Clock()

    gateway = SecureToolGateway(
        auth=auth,
        sessions=sessions,
        authorizer=rules,
        executor=executor,
        approval_ttl_s=10,
        clock=clock,
    )

    sid = gateway.create_session(
        "alice-token"
    )

    return (
        gateway,
        auth,
        sid,
        executed,
        clock,
    )


# ============================================================
# 3. 正常查询
# ============================================================

@pytest.mark.asyncio
async def test_read_allowed(env):

    g, _, sid, executed, _ = env

    result = await g.prepare(
        "alice-token",
        sid,
        ToolCall(
            "c1",
            "query_quote",
            {"vendor": "A"},
        ),
    )

    assert result.status == "EXECUTED"
    assert len(executed) == 1


# ============================================================
# 4. 未认证用户拒绝
# ============================================================

@pytest.mark.asyncio
async def test_unknown_token_rejected(env):

    g, _, sid, executed, _ = env

    with pytest.raises(
        SecurityError,
        match="UNAUTHENTICATED",
    ):
        await g.prepare(
            "bad",
            sid,
            ToolCall(
                "c1",
                "query_quote",
                {"vendor": "A"},
            ),
        )

    assert executed == []


# ============================================================
# 5. 跨用户会话访问拒绝
# ============================================================

@pytest.mark.asyncio
async def test_other_user_cannot_claim_session(env):

    g, _, sid, executed, _ = env

    with pytest.raises(
        SecurityError,
        match="SESSION_ACCESS_DENIED",
    ):
        await g.prepare(
            "bob-token",
            sid,
            ToolCall(
                "c1",
                "query_quote",
                {"vendor": "A"},
            ),
        )

    assert executed == []


# ============================================================
# 6. 未授权工具默认拒绝
# ============================================================

@pytest.mark.asyncio
async def test_default_deny_unknown_tool(env):

    g, _, sid, executed, _ = env

    with pytest.raises(
        SecurityError,
        match="TOOL_NOT_ALLOWED",
    ):
        await g.prepare(
            "alice-token",
            sid,
            ToolCall(
                "c1",
                "delete_all",
                {},
            ),
        )

    assert executed == []


# ============================================================
# 7. 资源权限拒绝
# ============================================================

@pytest.mark.asyncio
async def test_resource_scope_denied(env):

    g, _, sid, executed, _ = env

    # Alice 只能操作供应商 A。
    with pytest.raises(
        SecurityError,
        match="RESOURCE_ACCESS_DENIED",
    ):
        await g.prepare(
            "alice-token",
            sid,
            ToolCall(
                "c1",
                "query_quote",
                {"vendor": "B"},
            ),
        )

    assert executed == []


# ============================================================
# 8. 写操作必须先审批
# ============================================================

@pytest.mark.asyncio
async def test_write_creates_pending_no_side_effect(env):

    g, _, sid, executed, _ = env

    result = await g.prepare(
        "alice-token",
        sid,
        ToolCall(
            "c1",
            "submit_order",
            {"vendor": "A"},
        ),
    )

    assert result.status == "WAITING_APPROVAL"
    assert result.approval_id is not None

    # 审批之前没有执行写操作。
    assert executed == []


# ============================================================
# 9. 普通员工不能提交订单
# ============================================================

@pytest.mark.asyncio
async def test_staff_cannot_write(env):

    g, _, _, executed, _ = env

    sid = g.create_session(
        "bob-token"
    )

    with pytest.raises(
        SecurityError,
        match="TOOL_NOT_ALLOWED",
    ):
        await g.prepare(
            "bob-token",
            sid,
            ToolCall(
                "c1",
                "submit_order",
                {"vendor": "A"},
            ),
        )

    assert executed == []


# ============================================================
# 10. 审批通过后执行一次
# ============================================================

@pytest.mark.asyncio
async def test_approval_and_execute_once(env):

    g, _, sid, executed, _ = env

    pending = await g.prepare(
        "alice-token",
        sid,
        ToolCall(
            "c1",
            "submit_order",
            {"vendor": "A"},
        ),
    )

    approved = await g.review(
        "manager-token",
        pending.approval_id,
        approve=True,
    )

    assert approved.status == "APPROVED"

    # 审批通过不等于已经执行。
    assert executed == []

    result = await g.resume(
        "alice-token",
        sid,
        pending.approval_id,
    )

    assert result.status == "EXECUTED"
    assert len(executed) == 1


# ============================================================
# 11. 审批拒绝不执行
# ============================================================

@pytest.mark.asyncio
async def test_rejection_never_executes(env):

    g, _, sid, executed, _ = env

    pending = await g.prepare(
        "alice-token",
        sid,
        ToolCall(
            "c1",
            "submit_order",
            {"vendor": "A"},
        ),
    )

    result = await g.review(
        "manager-token",
        pending.approval_id,
        approve=False,
    )

    assert result.status == "REJECTED"

    with pytest.raises(
        SecurityError,
        match="APPROVAL_NOT_APPROVED",
    ):
        await g.resume(
            "alice-token",
            sid,
            pending.approval_id,
        )

    assert executed == []


# ============================================================
# 12. 审批过期拒绝
# ============================================================

@pytest.mark.asyncio
async def test_approval_expiry(env):

    g, _, sid, executed, clock = env

    pending = await g.prepare(
        "alice-token",
        sid,
        ToolCall(
            "c1",
            "submit_order",
            {"vendor": "A"},
        ),
    )

    clock.forward(11)

    with pytest.raises(
        SecurityError,
        match="APPROVAL_EXPIRED",
    ):
        await g.review(
            "manager-token",
            pending.approval_id,
            approve=True,
        )

    assert executed == []


# ============================================================
# 13. 无审批权限用户无法批准
# ============================================================

@pytest.mark.asyncio
async def test_unprivileged_reviewer_denied(env):

    g, _, sid, executed, _ = env

    pending = await g.prepare(
        "alice-token",
        sid,
        ToolCall(
            "c1",
            "submit_order",
            {"vendor": "A"},
        ),
    )

    with pytest.raises(
        SecurityError,
        match="APPROVER_NOT_ALLOWED",
    ):
        await g.review(
            "bob-token",
            pending.approval_id,
            approve=True,
        )

    assert executed == []


# ============================================================
# 14. 审批绑定原始参数
# ============================================================

@pytest.mark.asyncio
async def test_approval_binds_arguments_copy(env):

    g, _, sid, executed, _ = env

    args = {
        "vendor": "A",
        "price": 850,
    }

    pending = await g.prepare(
        "alice-token",
        sid,
        ToolCall(
            "c1",
            "submit_order",
            args,
        ),
    )

    # 模拟审批申请创建后，原参数被修改。
    args["price"] = 8500

    await g.review(
        "manager-token",
        pending.approval_id,
        approve=True,
    )

    await g.resume(
        "alice-token",
        sid,
        pending.approval_id,
    )

    # 实际执行的仍然是已审批的原始参数。
    assert executed == [
        (
            "submit_order",
            {
                "vendor": "A",
                "price": 850,
            },
        )
    ]


# ============================================================
# 15. 审批不能重复使用
# ============================================================

@pytest.mark.asyncio
async def test_approval_cannot_reuse(env):

    g, _, sid, executed, _ = env

    pending = await g.prepare(
        "alice-token",
        sid,
        ToolCall(
            "c1",
            "submit_order",
            {"vendor": "A"},
        ),
    )

    await g.review(
        "manager-token",
        pending.approval_id,
        approve=True,
    )

    await g.resume(
        "alice-token",
        sid,
        pending.approval_id,
    )

    # 同一份审批不能执行第二次。
    with pytest.raises(
        SecurityError,
        match="APPROVAL_NOT_APPROVED",
    ):
        await g.resume(
            "alice-token",
            sid,
            pending.approval_id,
        )

    assert len(executed) == 1


# ============================================================
# 16. 审批后权限被撤销
# ============================================================

@pytest.mark.asyncio
async def test_permission_revocation_before_execute(env):

    g, auth, sid, executed, _ = env

    pending = await g.prepare(
        "alice-token",
        sid,
        ToolCall(
            "c1",
            "submit_order",
            {"vendor": "A"},
        ),
    )

    await g.review(
        "manager-token",
        pending.approval_id,
        approve=True,
    )

    # Alice 从采购专员变为普通员工。
    auth.replace_principal(
        "alice-token",
        Principal(
            "alice",
            frozenset({"staff"}),
            frozenset({"A"}),
        ),
    )

    with pytest.raises(
        SecurityError,
        match="TOOL_NOT_ALLOWED",
    ):
        await g.resume(
            "alice-token",
            sid,
            pending.approval_id,
        )

    assert executed == []


# ============================================================
# 17. 并发恢复只能执行一次
# ============================================================

@pytest.mark.asyncio
async def test_concurrent_resume_single_execution(env):

    g, _, sid, executed, _ = env

    pending = await g.prepare(
        "alice-token",
        sid,
        ToolCall(
            "c1",
            "submit_order",
            {"vendor": "A"},
        ),
    )

    await g.review(
        "manager-token",
        pending.approval_id,
        approve=True,
    )

    async def safe_resume():

        try:
            result = await g.resume(
                "alice-token",
                sid,
                pending.approval_id,
            )
            return result.status

        except SecurityError as exc:
            return exc.code

    results = await asyncio.gather(
        safe_resume(),
        safe_resume(),
    )

    assert results.count("EXECUTED") == 1

    assert (
        results.count("APPROVAL_NOT_APPROVED")
        == 1
    )

    assert len(executed) == 1


# ============================================================
# 18. 写操作异常不自动重试
# ============================================================

@pytest.mark.asyncio
async def test_write_failure_unknown_not_retried(env):

    g, _, sid, executed, _ = env

    async def bad(call):
        executed.append(call.name)
        raise TimeoutError("network")

    g.executor = bad

    pending = await g.prepare(
        "alice-token",
        sid,
        ToolCall(
            "c1",
            "submit_order",
            {"vendor": "A"},
        ),
    )

    await g.review(
        "manager-token",
        pending.approval_id,
        approve=True,
    )

    result = await g.resume(
        "alice-token",
        sid,
        pending.approval_id,
    )

    assert result.status == "OUTCOME_UNKNOWN"

    assert (
        result.error_code
        == "WRITE_OUTCOME_UNCERTAIN"
    )

    assert len(executed) == 1

    with pytest.raises(
        SecurityError,
        match="APPROVAL_NOT_APPROVED",
    ):
        await g.resume(
            "alice-token",
            sid,
            pending.approval_id,
        )


# ============================================================
# 19. 安全策略配置错误时拒绝启用
# ============================================================

def test_fail_closed_write_config():

    with pytest.raises(ValueError):
        ToolRule(
            "submit",
            frozenset({"buyer"}),
            False,
            False,
        )


# ============================================================
# 20. 伪造认证身份无效
# ============================================================

@pytest.mark.asyncio
async def test_model_forged_identity_does_not_override_authenticated_user(
    env
):

    g, _, sid, executed, _ = env

    # 模型在参数中伪造主管身份，
    # 不影响当前认证用户的实际权限。
    with pytest.raises(
        SecurityError,
        match="RESOURCE_ACCESS_DENIED",
    ):
        await g.prepare(
            "alice-token",
            sid,
            ToolCall(
                "c1",
                "query_quote",
                {
                    "vendor": "B",
                    "authenticated_user_id": "maria",
                },
            ),
        )

    assert executed == []
