
import json
import subprocess
import sys
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "order_agent.py"
)


def cli(db, user_id, thread_id, *command):
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--db",
            str(db),
            "--user-id",
            user_id,
            "--thread-id",
            thread_id,
            *command,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )


def ok(result):
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def start(
    db,
    user,
    thread,
    order="A1001",
    address="北京",
    fail=False,
):
    command = [
        "start",
        "--order-id",
        order,
        "--address",
        address,
    ]

    if fail:
        command.append("--fail-review")

    return cli(db, user, thread, *command)


# 1. 数据库文件跨进程持久存在
def test_db_file_persists_after_process_exit(tmp_path):
    db = tmp_path / "state" / "orders.sqlite3"

    result = ok(start(db, "alice", "t1"))

    assert db.is_file()
    assert result["status"] == "review_pending"

    state = ok(
        cli(db, "alice", "t1", "inspect")
    )
    assert state["status"] == "review_pending"


# 2. 新进程能够读取失败任务的 Checkpoint
def test_failed_task_checkpoint_survives_new_process(
    tmp_path,
):
    db = tmp_path / "a.sqlite3"

    result = ok(
        start(db, "alice", "t1", fail=True)
    )

    assert result["outcome"] == "failed_pending_resume"

    state = ok(
        cli(db, "alice", "t1", "inspect")
    )

    assert state["status"] == "drafted"
    assert state["next"] == ["prepare_review"]


# 3. 恢复时不重新运行已经完成的节点
def test_resume_does_not_replay_completed_node(
    tmp_path,
):
    db = tmp_path / "a.sqlite3"

    ok(start(db, "alice", "t1", fail=True))

    resumed = ok(
        cli(db, "alice", "t1", "resume")
    )

    assert resumed["outcome"] == "resumed"
    assert resumed["status"] == "review_pending"
    assert resumed["next"] == []

    assert resumed["events"] == [
        "draft_created:A1001",
        "review_prepared",
    ]


# 4. 不同线程状态隔离
def test_different_threads_are_isolated(tmp_path):
    db = tmp_path / "a.sqlite3"

    ok(
        start(
            db, "alice", "t1",
            order="A1001",
            fail=True,
        )
    )

    ok(
        start(
            db, "bob", "t2",
            order="B2002",
            address="上海",
        )
    )

    a = ok(
        cli(db, "alice", "t1", "inspect")
    )
    b = ok(
        cli(db, "bob", "t2", "inspect")
    )

    assert (
        a["order_id"], a["status"]
    ) == ("A1001", "drafted")

    assert (
        b["order_id"], b["status"]
    ) == ("B2002", "review_pending")

    ok(
        cli(db, "alice", "t1", "resume")
    )

    other = ok(
        cli(db, "bob", "t2", "inspect")
    )
    assert other["order_id"] == "B2002"


# 5. 同一用户能够创建多个独立任务
def test_same_user_can_create_two_threads(tmp_path):
    db = tmp_path / "a.sqlite3"

    ok(
        start(
            db, "alice", "t1",
            order="A1001",
        )
    )
    ok(
        start(
            db, "alice", "t2",
            order="A1002",
        )
    )

    a = ok(
        cli(db, "alice", "t1", "inspect")
    )
    b = ok(
        cli(db, "alice", "t2", "inspect")
    )

    assert a["order_id"] == "A1001"
    assert b["order_id"] == "A1002"


# 6. 其他用户不能查询任务
def test_other_user_cannot_inspect(tmp_path):
    db = tmp_path / "a.sqlite3"

    ok(start(db, "alice", "t1"))

    attempt = cli(
        db, "bob", "t1", "inspect"
    )

    assert attempt.returncode == 2

    assert json.loads(
        attempt.stderr
    )["error"] == "not_task_owner"


# 7. 其他用户不能恢复任务
def test_other_user_cannot_resume(tmp_path):
    db = tmp_path / "a.sqlite3"

    ok(start(db, "alice", "t1", fail=True))

    attempt = cli(
        db, "bob", "t1", "resume"
    )

    assert attempt.returncode == 2

    assert json.loads(
        attempt.stderr
    )["error"] == "not_task_owner"

    state = ok(
        cli(db, "alice", "t1", "inspect")
    )
    assert state["next"] == ["prepare_review"]


# 8. 重复创建相同任务被拒绝
def test_duplicate_start_rejected(tmp_path):
    db = tmp_path / "a.sqlite3"

    ok(start(db, "alice", "t1"))

    attempt = start(
        db, "alice", "t1",
        order="X9999",
    )

    assert attempt.returncode == 2

    assert json.loads(
        attempt.stderr
    )["error"] == "task_already_exists"

    state = ok(
        cli(db, "alice", "t1", "inspect")
    )

    assert state["order_id"] == "A1001"


# 9. Checkpoint 历史能够跨进程查询
def test_checkpoint_history_is_persistent(tmp_path):
    db = tmp_path / "a.sqlite3"

    ok(start(db, "alice", "t1", fail=True))

    ok(
        cli(db, "alice", "t1", "resume")
    )

    history = ok(
        cli(db, "alice", "t1", "history")
    )

    assert history["count"] >= 3

    assert (
        history["states"][0]["status"]
        == "review_pending"
    )

    assert any(
        state["next"] == ["prepare_review"]
        for state in history["states"]
    )


# 10. 已完成任务不重复恢复执行
def test_completed_task_resume_is_noop(tmp_path):
    db = tmp_path / "a.sqlite3"

    ok(start(db, "alice", "t1"))

    before = ok(
        cli(db, "alice", "t1", "history")
    )["count"]

    result = ok(
        cli(db, "alice", "t1", "resume")
    )

    after = ok(
        cli(db, "alice", "t1", "history")
    )["count"]

    assert result["outcome"] == "already_completed"
    assert before == after
