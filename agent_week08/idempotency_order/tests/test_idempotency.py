
from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from domain import (
    ApprovalRequired,
    IdempotencyConflict,
    apply_approved_change,
    get_business_view,
    seed_demo_approval,
)


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "workflow.py"
)


def prepare(
    db,
    operation_id="op-001",
    thread_id="task-001",
    order_id="A1001",
    new_address="上海",
):
    seed_demo_approval(
        db,
        operation_id,
        thread_id,
        order_id,
        new_address,
    )


def apply(
    db,
    operation_id="op-001",
    thread_id="task-001",
    order_id="A1001",
    new_address="上海",
    **kwargs,
):
    return apply_approved_change(
        db,
        operation_id=operation_id,
        thread_id=thread_id,
        order_id=order_id,
        new_address=new_address,
        **kwargs,
    )


def cli(db, thread_id, *parts):
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--db", str(db),
            "--thread-id", thread_id,
            *parts,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )


def ok(process):
    assert process.returncode == 0, process.stderr
    return json.loads(process.stdout)


# 1. 第一次执行成功，修改一次
def test_first_execution_changes_order_once(tmp_path):
    db = tmp_path / "orders.sqlite3"
    prepare(db)

    result = apply(db)

    assert result.outcome == "applied"
    assert get_business_view(db, "op-001") == {
        "address": "上海",
        "revision": 1,
        "operation_records": 1,
    }


# 2. 重复相同请求，不重复修改
def test_replay_returns_same_result_without_write(tmp_path):
    db = tmp_path / "orders.sqlite3"
    prepare(db)

    first = apply(db)
    second = apply(db)

    assert (
        first.outcome,
        second.outcome,
    ) == ("applied", "already_applied")

    assert second.revision == 1
    assert get_business_view(
        db, "op-001"
    )["revision"] == 1


# 3. 相同幂等键、不同操作参数必须拒绝
def test_same_key_with_different_payload_rejected(tmp_path):
    db = tmp_path / "orders.sqlite3"
    prepare(db)
    apply(db)

    with pytest.raises(
        IdempotencyConflict,
        match="same_key_different_operation",
    ):
        apply(db, new_address="广州")

    assert get_business_view(
        db, "op-001"
    )["revision"] == 1


# 4. 新操作 ID 可以合法修改同一订单
def test_new_operation_on_same_order_is_valid(tmp_path):
    db = tmp_path / "orders.sqlite3"
    prepare(db)
    apply(db)

    prepare(
        db,
        operation_id="op-002",
        thread_id="task-002",
        new_address="广州",
    )

    second = apply(
        db,
        operation_id="op-002",
        thread_id="task-002",
        new_address="广州",
    )

    assert second.outcome == "applied"
    assert get_business_view(
        db, "op-002"
    )["revision"] == 2


# 5. 未获批准不能修改
def test_missing_approval_blocks_writing(tmp_path):
    db = tmp_path / "orders.sqlite3"
    prepare(db)

    with pytest.raises(ApprovalRequired):
        apply(db, operation_id="op-unknown")

    assert get_business_view(
        db, "op-001"
    )["revision"] == 0


# 6. 审批内容与实际执行内容必须一致
def test_approval_content_must_match(tmp_path):
    db = tmp_path / "orders.sqlite3"
    prepare(db)

    with pytest.raises(ApprovalRequired):
        apply(db, new_address="广州")

    assert get_business_view(
        db, "op-001"
    )["revision"] == 0


# 7. 提交前失败必须回滚
def test_transaction_rolls_back_when_failure_pre_commit(
    tmp_path,
):
    db = tmp_path / "orders.sqlite3"
    prepare(db)

    with pytest.raises(
        RuntimeError,
        match="simulated_failure_before_commit",
    ):
        apply(
            db,
            fail_before_commit=True,
        )

    assert get_business_view(db, "op-001") == {
        "address": "原地址",
        "revision": 0,
        "operation_records": 0,
    }

    assert apply(db).outcome == "applied"


# 8. 两个并发请求只能实际修改一次
def test_concurrent_duplicate_requests_apply_once(
    tmp_path,
):
    db = tmp_path / "orders.sqlite3"
    prepare(db)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda _: apply(db),
                range(2),
            )
        )

    assert sorted(
        r.outcome for r in results
    ) == [
        "already_applied",
        "applied",
    ]

    assert get_business_view(
        db, "op-001"
    )["revision"] == 1


# 9. 主键阻止重复审批记录
def test_primary_key_rejects_duplicate_approval(tmp_path):
    db = tmp_path / "orders.sqlite3"
    prepare(db)

    with pytest.raises(sqlite3.IntegrityError):
        prepare(
            db,
            operation_id="op-001",
            thread_id="task-OTHER",
        )


# 10. 跨进程恢复写入后失败的任务
def test_cross_process_resume_after_business_commit(
    tmp_path,
):
    db = tmp_path / "orders.sqlite3"

    ok(cli(
        db, "task-001",
        "seed",
        "--operation-id", "op-001",
        "--order-id", "A1001",
        "--new-address", "上海",
    ))

    first = ok(cli(
        db, "task-001",
        "start",
        "--operation-id", "op-001",
        "--fail-after-commit",
    ))

    assert first["outcome"] == (
        "failed_after_business_commit"
    )
    assert first["status"] == "prepared"
    assert first["next"] == ["apply_change"]
    assert first["business"]["revision"] == 1

    result = ok(cli(
        db, "task-001",
        "resume",
    ))

    assert result["status"] == "completed"
    assert result["application_outcome"] == (
        "already_applied"
    )
    assert result["business"]["revision"] == 1
    assert result["business"]["operation_records"] == 1


# 11. 完成的任务不会重复执行
def test_completed_thread_does_not_reapply(tmp_path):
    db = tmp_path / "orders.sqlite3"

    ok(cli(
        db, "task-001",
        "seed",
        "--operation-id", "op-001",
        "--order-id", "A1001",
        "--new-address", "上海",
    ))

    ok(cli(
        db, "task-001",
        "start",
        "--operation-id", "op-001",
    ))

    result = ok(cli(
        db, "task-001",
        "resume",
    ))

    assert result["outcome"] == "already_completed"
    assert result["business"]["revision"] == 1


# 12. 两个任务的 Checkpoint 相互隔离
def test_threads_have_independent_checkpoint_state(
    tmp_path,
):
    db = tmp_path / "orders.sqlite3"

    ok(cli(
        db, "task-001",
        "seed",
        "--operation-id", "op-001",
        "--order-id", "A1001",
        "--new-address", "上海",
    ))

    ok(cli(
        db, "task-002",
        "seed",
        "--operation-id", "op-002",
        "--order-id", "A1002",
        "--new-address", "广州",
    ))

    first = ok(cli(
        db, "task-001",
        "start",
        "--operation-id", "op-001",
        "--fail-after-commit",
    ))

    second = ok(cli(
        db, "task-002",
        "start",
        "--operation-id", "op-002",
    ))

    assert first["status"] == "prepared"
    assert second["status"] == "completed"

    assert ok(cli(
        db, "task-001", "inspect"
    ))["next"] == ["apply_change"]

    assert ok(cli(
        db, "task-002", "inspect"
    ))["next"] == []
