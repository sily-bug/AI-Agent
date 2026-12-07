
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi.testclient import TestClient

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from app import MockDraft, build_graph, config_for, create_app
from store import AccessDenied, Store


SECRET = "week08-day06-secret-for-local-tests-123456"


def token(user, *, secret=SECRET, expired=False):
    seconds = -60 if expired else 3600

    return jwt.encode(
        {
            "sub": user,
            "iss": "week08-lab",
            "aud": "week08-api",
            "exp": (
                datetime.now(timezone.utc)
                + timedelta(seconds=seconds)
            ),
        },
        secret,
        algorithm="HS256",
    )


def headers(user):
    return {
        "Authorization": f"Bearer {token(user)}"
    }


@pytest.fixture
def env(tmp_path):
    client = TestClient(
        create_app(
            tmp_path,
            SECRET,
            enable_faults=True,
        )
    )
    return client, tmp_path


def create(client, user="alice", order="A1001"):
    response = client.post(
        "/tasks",
        headers=headers(user),
        json={
            "order_id": order,
            "new_address": "上海",
        },
    )
    assert response.status_code == 201, response.text
    return response.json()["thread_id"]


def inspect(client, tid, user="alice"):
    result = client.get(
        f"/tasks/{tid}",
        headers=headers(user),
    )
    assert result.status_code == 200, result.text
    return result.json()


def decide(client, tid, decision="approve", user="reviewer1",
           **params):
    return client.post(
        f"/tasks/{tid}/decision",
        headers=headers(user),
        params=params,
        json={"decision": decision},
    )


def dispatch(client, tid, **params):
    return client.post(
        f"/tasks/{tid}/dispatch",
        headers=headers("reviewer1"),
        params=params,
    )


# 1. 新任务必须暂停等待审批，不能提前写入
def test_create_waits_for_approval(env):
    client, _ = env
    tid = create(client)

    state = inspect(client, tid)

    assert state["pending_approval"] is True
    assert state["next"] == ["human_review"]
    assert state["business"]["revision"] == 0
    assert state["business"]["operation_records"] == 0


# 2. 缺少或过期的 Token 被拒绝
def test_authentication_required(env):
    client, _ = env

    no_token = client.post(
        "/tasks",
        json={
            "order_id": "A1001",
            "new_address": "上海",
        },
    )
    assert no_token.status_code == 401

    expired = client.post(
        "/tasks",
        headers={
            "Authorization": f"Bearer {token('alice', expired=True)}"
        },
        json={
            "order_id": "A1001",
            "new_address": "上海",
        },
    )
    assert expired.status_code == 401


# 3. 伪造签名不能通过认证
def test_invalid_jwt_signature(env):
    client, _ = env

    response = client.post(
        "/tasks",
        headers={
            "Authorization": (
                "Bearer "
                + token("alice", secret="wrong-secret")
            )
        },
        json={
            "order_id": "A1001",
            "new_address": "上海",
        },
    )

    assert response.status_code == 401


# 4. 普通用户不能访问其他人的任务
def test_task_isolation(env):
    client, _ = env
    tid = create(client)

    response = client.get(
        f"/tasks/{tid}",
        headers=headers("bob"),
    )

    assert response.status_code == 403


# 5. 只有指定审批人员能够审批
def test_approval_authorization(env):
    client, _ = env
    tid = create(client)

    assert decide(
        client, tid, user="alice"
    ).status_code == 403

    assert decide(
        client, tid, user="reviewer2"
    ).status_code == 403

    assert inspect(
        client, tid
    )["pending_approval"] is True


# 6. 正常批准，业务只修改一次
def test_approved_business_change(env):
    client, _ = env
    tid = create(client)

    result = decide(client, tid)

    assert result.status_code == 200

    state = result.json()

    assert state["status"] == "completed"
    assert state["next"] == []
    assert state["business"]["revision"] == 1
    assert state["business"]["operation_records"] == 1
    assert state["business"]["notification_status"] == "pending"


# 7. 拒绝后不得产生业务写入或通知事件
def test_rejection_has_no_side_effect(env):
    client, _ = env
    tid = create(client)

    result = decide(client, tid, decision="reject")

    assert result.status_code == 200

    state = result.json()

    assert state["status"] == "rejected"
    assert state["business"]["revision"] == 0
    assert state["business"]["notification_status"] == "none"

    assert dispatch(client, tid).status_code == 409


# 8. 已完成任务不能重复提交审批
def test_repeat_approval_rejected(env):
    client, _ = env
    tid = create(client)

    assert decide(client, tid).status_code == 200

    again = decide(client, tid)

    assert again.status_code == 409
    assert inspect(client, tid)["business"]["revision"] == 1


# 9. 不存在可信审批记录时，直接恢复 Graph 不能写入
def test_direct_resume_cannot_bypass_approval(env):
    client, root = env
    tid = create(client)

    store = Store(root)

    with SqliteSaver.from_conn_string(
        str(store.checkpoints)
    ) as saver:
        graph = build_graph(
            store,
            saver,
            MockDraft(),
        )

        with pytest.raises(
            AccessDenied,
            match="untrusted_decision",
        ):
            graph.invoke(
                Command(resume="approve"),
                config=config_for(tid),
                durability="sync",
            )

    assert inspect(client, tid)["business"]["revision"] == 0


# 10. 节点写入成功后异常，业务已提交但图未完成
def test_failure_after_business_commit(env):
    client, _ = env
    tid = create(client)

    result = decide(
        client,
        tid,
        inject_after_commit=True,
    )

    assert result.status_code == 503

    state = inspect(client, tid)

    assert state["status"] == "approved"
    assert state["next"] == ["apply_change"]
    assert state["business"]["revision"] == 1
    assert state["business"]["operation_records"] == 1


# 11. 新应用实例恢复任务，不重复修改订单
def test_restart_and_idempotent_resume(env):
    client, root = env
    tid = create(client)

    assert decide(
        client,
        tid,
        inject_after_commit=True,
    ).status_code == 503

    restarted = TestClient(
        create_app(root, SECRET)
    )

    response = restarted.post(
        f"/tasks/{tid}/resume",
        headers=headers("alice"),
    )

    assert response.status_code == 200, response.text

    state = response.json()

    assert state["status"] == "completed"
    assert state["business"]["revision"] == 1
    assert state["business"]["operation_records"] == 1


# 12. 没有审批时，不允许直接恢复待审批任务
def test_resume_without_approval_rejected(env):
    client, _ = env
    tid = create(client)

    result = client.post(
        f"/tasks/{tid}/resume",
        headers=headers("alice"),
    )

    assert result.status_code == 409


# 13. 通知正常投递，发送一次
def test_notification_dispatch(env):
    client, _ = env
    tid = create(client)

    assert decide(client, tid).status_code == 200

    result = dispatch(client, tid)

    assert result.status_code == 200
    assert result.json()["provider_deliveries"] == 1

    state = inspect(client, tid)

    assert state["business"]["notification_status"] == "sent"


# 14. 通知已送达但确认丢失，重试不重复产生通知
def test_lost_ack_and_deduplication(env):
    client, _ = env
    tid = create(client)

    assert decide(client, tid).status_code == 200

    failed = dispatch(
        client,
        tid,
        inject_lost_ack=True,
    )

    assert failed.status_code == 503

    before = inspect(client, tid)

    assert before["provider_deliveries"] == 1
    assert before["business"]["notification_status"] == "pending"

    success = dispatch(client, tid)

    assert success.status_code == 200

    after = inspect(client, tid)

    assert after["provider_deliveries"] == 1
    assert after["business"]["notification_status"] == "sent"


# 15. 同一订单的不同合法操作可以分别执行
def test_two_distinct_operations(env):
    client, _ = env

    first = create(client, order="A1001")
    second = create(client, order="A1001")

    assert decide(client, first).status_code == 200
    assert decide(client, second).status_code == 200

    assert inspect(
        client, second
    )["business"]["revision"] == 2

    assert inspect(
        client, first
    )["business"]["operation_records"] == 1

    assert inspect(
        client, second
    )["business"]["operation_records"] == 1
