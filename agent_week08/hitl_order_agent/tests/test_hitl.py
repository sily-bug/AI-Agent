
import json
import subprocess
import sys

from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from order_agent import (
    build_graph,
    init_database,
    make_config,
)


SCRIPT = Path(__file__).resolve().parents[1] / "order_agent.py"


def cli(db, user, thread, *command):
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--db", str(db),
            "--user-id", user,
            "--thread-id", thread,
            *command,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )


def ok(result):
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def create(db, user="alice", thread="t1",
           order="A1001", address="北京"):
    return ok(cli(
        db, user, thread,
        "start",
        "--order-id", order,
        "--address", address,
    ))


# 1. 新任务到达真正的人工暂停点
def test_start_interrupts(tmp_path):
    db = tmp_path / "orders.db"

    state = create(db)

    assert state["status"] == "drafted"
    assert state["pending_approval"] is True
    assert state["next"] == ["human_approval"]
    assert len(state["approval_requests"]) == 1


# 2. 审批前无数据库写入
def test_no_write_before_approval(tmp_path):
    db = tmp_path / "orders.db"

    state = create(db)

    assert state["changes"] == []


# 3. 暂停状态能够跨进程读取
def test_interrupt_survives_process_exit(tmp_path):
    db = tmp_path / "orders.db"

    create(db)

    state = ok(
        cli(db, "alice", "t1", "inspect")
    )

    assert state["pending_approval"] is True
    assert state["status"] == "drafted"
    assert state["next"] == ["human_approval"]


# 4. 审批请求包含正确的业务内容
def test_interrupt_payload(tmp_path):
    db = tmp_path / "orders.db"

    state = create(
        db,
        order="A1001",
        address="北京市海淀区",
    )

    request = state["approval_requests"][0]

    assert request["type"] == "order_change_approval"
    assert request["order_id"] == "A1001"
    assert request["new_address"] == "北京市海淀区"


# 5. 批准后才执行写操作
def test_approve_executes_write(tmp_path):
    db = tmp_path / "orders.db"

    create(db)

    state = ok(
        cli(db, "alice", "t1", "approve")
    )

    assert state["status"] == "completed"
    assert state["decision"] == "approve"
    assert state["pending_approval"] is False
    assert state["next"] == []
    assert state["changes"] == [
        {
            "order_id": "A1001",
            "new_address": "北京",
        }
    ]


# 6. 拒绝后没有写操作
def test_reject_never_writes(tmp_path):
    db = tmp_path / "orders.db"

    create(db)

    state = ok(
        cli(db, "alice", "t1", "reject")
    )

    assert state["status"] == "rejected"
    assert state["decision"] == "reject"
    assert state["changes"] == []
    assert state["next"] == []


# 7. 已完成任务不能再次审批
def test_completed_task_cannot_resume_again(tmp_path):
    db = tmp_path / "orders.db"

    create(db)
    ok(cli(db, "alice", "t1", "approve"))

    attempt = cli(
        db, "alice", "t1", "approve"
    )

    assert attempt.returncode == 2
    assert json.loads(
        attempt.stderr
    )["error"] == "not_waiting_for_approval"

    state = ok(
        cli(db, "alice", "t1", "inspect")
    )
    assert len(state["changes"]) == 1


# 8. 不同任务的审批状态互不干扰
def test_different_threads_independent(tmp_path):
    db = tmp_path / "orders.db"

    create(
        db, "alice", "t1", "A1001"
    )
    create(
        db, "alice", "t2", "A1002"
    )

    ok(cli(db, "alice", "t1", "approve"))

    other = ok(
        cli(db, "alice", "t2", "inspect")
    )

    assert other["pending_approval"] is True
    assert other["changes"] == []


# 9. 其他用户不能审批该任务
def test_other_user_cannot_approve(tmp_path):
    db = tmp_path / "orders.db"

    create(db)

    attempt = cli(
        db, "bob", "t1", "approve"
    )

    assert attempt.returncode == 2
    assert json.loads(
        attempt.stderr
    )["error"] == "access_denied"

    state = ok(
        cli(db, "alice", "t1", "inspect")
    )
    assert state["pending_approval"] is True


# 10. 恢复时审批节点从头重新执行
def test_approval_node_restarts(tmp_path):
    db = tmp_path / "orders.db"
    init_database(db)

    calls = []

    with SqliteSaver.from_conn_string(
        str(db)
    ) as saver:

        graph = build_graph(
            saver,
            db,
            trace=calls.append,
        )

        config = make_config("trace-001")

        initial_state = {
            "order_id": "A1001",
            "new_address": "北京",
            "status": "received",
            "decision": None,
        }

        result = graph.invoke(
            initial_state,
            config=config,
            durability="sync",
        )

        assert "__interrupt__" in result

        resumed = graph.invoke(
            Command(resume="approve"),
            config=config,
            durability="sync",
        )

        assert resumed["status"] == "completed"

    assert calls.count("draft") == 1
    assert calls.count("human_approval") == 2
    assert calls.count("apply_change") == 1
    assert calls.count("cancel") == 0
