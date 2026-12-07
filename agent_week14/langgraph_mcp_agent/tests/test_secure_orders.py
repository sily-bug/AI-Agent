
import sqlite3
import time

from pathlib import Path

import pytest

from secure_orders import (
    SecurityError,
    cancel_order,
    count_cancel_events,
    get_order,
    initialize_security_db,
    request_cancellation,
    review_cancellation,
)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "secure.db"
    initialize_security_db(path)
    return path


def test_read_own_order(db):
    order = get_order(db, "alice", "O1001")
    assert order.status == "待支付"
    assert order.amount_cents == 19900


def test_cannot_read_another_users_order(db):
    with pytest.raises(
        SecurityError,
        match="订单不存在或无权访问",
    ):
        get_order(db, "alice", "O2001")


def test_missing_and_unauthorized_orders_not_distinguishable(db):
    errors = []

    for order_id in ("O2001", "NO_SUCH_ORDER"):
        with pytest.raises(SecurityError) as exc:
            get_order(db, "alice", order_id)

        errors.append(str(exc.value))

    assert errors[0] == errors[1]


def test_unknown_identity_is_rejected(db):
    with pytest.raises(SecurityError):
        get_order(db, "hacker", "O1001")


def test_reviewer_cannot_read_customer_order(db):
    with pytest.raises(SecurityError):
        get_order(db, "reviewer", "O1001")


def test_request_approval_does_not_cancel_order(db):
    approval = request_cancellation(
        db, "alice", "O1001"
    )

    assert len(approval) >= 20
    assert get_order(db, "alice", "O1001").status == "待支付"

    with pytest.raises(SecurityError):
        cancel_order(
            db, "alice", "O1001", approval
        )

    assert count_cancel_events(db, "O1001") == 0


def test_only_reviewer_can_approve(db):
    approval = request_cancellation(
        db, "alice", "O1001"
    )

    with pytest.raises(SecurityError):
        review_cancellation(
            db,
            approval,
            "alice",
            approve=True,
        )

    assert get_order(db, "alice", "O1001").status == "待支付"


def test_denied_approval_never_permits_execution(db):
    approval = request_cancellation(
        db, "alice", "O1001"
    )

    review_cancellation(
        db,
        approval,
        "reviewer",
        approve=False,
    )

    with pytest.raises(SecurityError):
        cancel_order(
            db, "alice", "O1001", approval
        )

    assert count_cancel_events(db, "O1001") == 0


def test_approved_action_is_bound_to_exact_order(db):
    approval = request_cancellation(
        db, "alice", "O1001"
    )

    review_cancellation(
        db,
        approval,
        "reviewer",
        approve=True,
    )

    with pytest.raises(SecurityError):
        cancel_order(
            db, "alice", "O1003", approval
        )

    assert get_order(db, "alice", "O1001").status == "待支付"


def test_approved_action_is_bound_to_owner(db):
    approval = request_cancellation(
        db, "alice", "O1001"
    )

    review_cancellation(
        db,
        approval,
        "reviewer",
        approve=True,
    )

    with pytest.raises(SecurityError):
        cancel_order(
            db, "bob", "O1001", approval
        )

    assert get_order(db, "alice", "O1001").status == "待支付"


def test_approve_then_cancel_exactly_once(db):
    approval = request_cancellation(
        db, "alice", "O1001"
    )

    review_cancellation(
        db,
        approval,
        "reviewer",
        approve=True,
    )

    result = cancel_order(
        db, "alice", "O1001", approval
    )

    assert result.executed is True
    assert get_order(db, "alice", "O1001").status == "已取消"
    assert count_cancel_events(db, "O1001") == 1

    with pytest.raises(SecurityError):
        cancel_order(
            db, "alice", "O1001", approval
        )

    assert count_cancel_events(db, "O1001") == 1


def test_expired_approval_cannot_execute(db):
    approval = request_cancellation(
        db, "alice", "O1001"
    )

    review_cancellation(
        db,
        approval,
        "reviewer",
        approve=True,
    )

    with sqlite3.connect(db) as conn:
        conn.execute(
            """
            UPDATE approvals
            SET expires_at=?
            WHERE approval_id=?
            """,
            (int(time.time()) - 1, approval),
        )

    with pytest.raises(SecurityError):
        cancel_order(
            db, "alice", "O1001", approval
        )

    assert count_cancel_events(db, "O1001") == 0


def test_cannot_cancel_already_shipped_order(db):
    with pytest.raises(SecurityError):
        request_cancellation(
            db, "alice", "O1003"
        )


def test_cannot_approve_same_request_twice(db):
    approval = request_cancellation(
        db, "alice", "O1001"
    )

    review_cancellation(
        db,
        approval,
        "reviewer",
        approve=True,
    )

    with pytest.raises(SecurityError):
        review_cancellation(
            db,
            approval,
            "reviewer",
            approve=True,
        )


def test_repeated_initialization_preserves_state(db):
    approval = request_cancellation(
        db, "alice", "O1001"
    )

    review_cancellation(
        db,
        approval,
        "reviewer",
        approve=True,
    )

    cancel_order(
        db, "alice", "O1001", approval
    )

    initialize_security_db(db)

    assert get_order(db, "alice", "O1001").status == "已取消"
    assert count_cancel_events(db, "O1001") == 1
