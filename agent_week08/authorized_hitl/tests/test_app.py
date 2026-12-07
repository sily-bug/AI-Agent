
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from app import build_graph, config_for, create_app


SECRET = "a" * 40


def token(user):
    return jwt.encode(
        {
            "sub": user,
            "iss": "week08-lab",
            "aud": "week08-api",
            "exp": (
                datetime.now(timezone.utc)
                + timedelta(hours=1)
            ),
        },
        SECRET,
        algorithm="HS256",
    )


def headers(user):
    return {
        "Authorization": f"Bearer {token(user)}"
    }


@pytest.fixture
def env(tmp_path):
    db = tmp_path / "orders.sqlite3"
    client = TestClient(create_app(db, SECRET))
    return client, db


def new_task(client, user="alice"):
    result = client.post(
        "/tasks",
        headers=headers(user),
        json={
            "order_id": "A1001",
            "new_address": "北京海淀区",
        },
    )

    assert result.status_code == 201, result.text
    return result.json()["thread_id"]


def decide(
    client,
    thread,
    user="reviewer1",
    decision="approve",
):
    return client.post(
        f"/tasks/{thread}/decision",
        headers=headers(user),
        json={"decision": decision},
    )


def changes(client, thread, user="alice"):
    result = client.get(
        f"/tasks/{thread}/changes",
        headers=headers(user),
    )
    assert result.status_code == 200
    return result.json()["changes"]


# ------------------------------------------------------------
# 1. 未登录用户不能创建任务
# ------------------------------------------------------------

def test_no_token_401(env):
    client, _ = env

    result = client.post(
        "/tasks",
        json={
            "order_id": "A",
            "new_address": "B",
        },
    )

    assert result.status_code == 401


# ------------------------------------------------------------
# 2. 伪造签名不能通过认证
# ------------------------------------------------------------

def test_invalid_signature_401(env):
    client, _ = env

    fake = jwt.encode(
        {
            "sub": "alice",
            "aud": "week08-api",
            "iss": "week08-lab",
            "exp": (
                datetime.now(timezone.utc)
                + timedelta(hours=1)
            ),
        },
        "wrong-secret",
        algorithm="HS256",
    )

    result = client.post(
        "/tasks",
        headers={
            "Authorization": f"Bearer {fake}"
        },
        json={
            "order_id": "A",
            "new_address": "B",
        },
    )

    assert result.status_code == 401


# ------------------------------------------------------------
# 3. 过期 Token 被拒绝
# ------------------------------------------------------------

def test_expired_token_401(env):
    client, _ = env

    expired = jwt.encode(
        {
            "sub": "alice",
            "aud": "week08-api",
            "iss": "week08-lab",
            "exp": (
                datetime.now(timezone.utc)
                - timedelta(minutes=1)
            ),
        },
        SECRET,
        algorithm="HS256",
    )

    result = client.post(
        "/tasks",
        headers={
            "Authorization": f"Bearer {expired}"
        },
        json={
            "order_id": "A",
            "new_address": "B",
        },
    )

    assert result.status_code == 401


# ------------------------------------------------------------
# 4. 创建任务后等待审批，尚未写入订单
# ------------------------------------------------------------

def test_waits_before_write(env):
    client, _ = env
    thread = new_task(client)

    state = client.get(
        f"/tasks/{thread}",
        headers=headers("alice"),
    ).json()

    assert state["pending_approval"] is True
    assert state["next"] == ["human_approval"]
    assert changes(client, thread) == []


# ------------------------------------------------------------
# 5. 其他普通用户不能查询任务
# ------------------------------------------------------------

def test_other_customer_cannot_read(env):
    client, _ = env
    thread = new_task(client)

    result = client.get(
        f"/tasks/{thread}",
        headers=headers("bob"),
    )

    assert result.status_code == 403


# ------------------------------------------------------------
# 6. 任务创建者不能代替指定审批人审批
# ------------------------------------------------------------

def test_owner_cannot_approve(env):
    client, _ = env
    thread = new_task(client)

    result = decide(
        client,
        thread,
        user="alice",
    )

    assert result.status_code == 403
    assert changes(client, thread) == []


# ------------------------------------------------------------
# 7. 其他审批人员不能审批未分配任务
# ------------------------------------------------------------

def test_other_reviewer_cannot_approve(env):
    client, _ = env
    thread = new_task(client)

    result = decide(
        client,
        thread,
        user="reviewer2",
    )

    assert result.status_code == 403


# ------------------------------------------------------------
# 8. 指定审批人批准后，才能执行写入
# ------------------------------------------------------------

def test_approved_writes_once(env):
    client, _ = env
    thread = new_task(client)

    result = decide(client, thread)

    assert result.status_code == 200, result.text
    assert result.json()["status"] == "completed"

    assert changes(client, thread) == [
        {
            "order_id": "A1001",
            "new_address": "北京海淀区",
        }
    ]


# ------------------------------------------------------------
# 9. 拒绝后不产生订单修改
# ------------------------------------------------------------

def test_rejected_no_write(env):
    client, _ = env
    thread = new_task(client)

    result = decide(
        client,
        thread,
        decision="reject",
    )

    assert result.status_code == 200
    assert result.json()["status"] == "rejected"
    assert changes(client, thread) == []


# ------------------------------------------------------------
# 10. 已完成任务不能再次审批
# ------------------------------------------------------------

def test_repeat_approval_rejected(env):
    client, _ = env
    thread = new_task(client)

    assert decide(client, thread).status_code == 200

    assert decide(
        client, thread
    ).status_code == 409

    assert len(changes(client, thread)) == 1


# ------------------------------------------------------------
# 11. 客户端不能自行指定审批人
# ------------------------------------------------------------

def test_client_cannot_forge_approver_field(env):
    client, _ = env

    result = client.post(
        "/tasks",
        headers=headers("alice"),
        json={
            "order_id": "A1001",
            "new_address": "北京",
            "approver_id": "alice",
        },
    )

    assert result.status_code == 422


# ------------------------------------------------------------
# 12. 新应用实例可以恢复原来的暂停任务
# ------------------------------------------------------------

def test_restart_preserves_approval(env):
    client, db = env
    thread = new_task(client)

    restarted_client = TestClient(
        create_app(db, SECRET)
    )

    state = restarted_client.get(
        f"/tasks/{thread}",
        headers=headers("reviewer1"),
    )

    assert state.status_code == 200
    assert state.json()["pending_approval"] is True

    assert decide(
        restarted_client, thread
    ).status_code == 200

    assert len(changes(client, thread)) == 1


# ------------------------------------------------------------
# 13. 绕过 API 直接恢复 Graph，也不能绕过审批
# ------------------------------------------------------------

def test_direct_graph_resume_cannot_bypass_authorization(
    env,
):
    client, db = env
    thread = new_task(client)

    with SqliteSaver.from_conn_string(
        str(db)
    ) as saver:

        graph = build_graph(db, saver)

        with pytest.raises(
            PermissionError,
            match="untrusted_approval",
        ):
            graph.invoke(
                Command(resume="approve"),
                config=config_for(thread),
                durability="sync",
            )

    assert changes(client, thread) == []
