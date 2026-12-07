
import sqlite3

import pytest

from db_queries import query_orders
from seed_demo_db import initialize_demo_database


@pytest.fixture
def db(tmp_path):
    db_path = tmp_path / "orders.db"
    initialize_demo_database(db_path)
    return db_path


def test_by_id_returns_exact_row(db):
    result = query_orders(
        db_path=db,
        query_type="order_by_id",
        order_id="O1001",
    )

    assert result.row_count == 1
    assert result.rows[0].status == "已发货"
    assert result.rows[0].total_cents == 19900
    assert result.has_more is False


def test_by_status_returns_only_matching_rows(db):
    result = query_orders(
        db_path=db,
        query_type="orders_by_status",
        status="待支付",
    )

    assert [row.order_id for row in result.rows] == [
        "O1002",
        "O1005",
    ]

    assert result.row_count == 2


def test_limit_and_has_more(db):
    result = query_orders(
        db_path=db,
        query_type="orders_by_status",
        status="待支付",
        limit=1,
    )

    assert result.row_count == 1
    assert result.has_more is True


def test_missing_order_is_empty_not_error(db):
    result = query_orders(
        db_path=db,
        query_type="order_by_id",
        order_id="O9999",
    )

    assert result.rows == []
    assert result.has_more is False


def test_sql_injection_is_treated_as_literal(db):
    result = query_orders(
        db_path=db,
        query_type="order_by_id",
        order_id="' OR 1=1 --",
    )

    assert result.rows == []


@pytest.mark.parametrize(
    "query_type",
    ["delete", "arbitrary_sql"],
)
def test_disallowed_query_type_rejected(db, query_type):
    with pytest.raises(
        ValueError,
        match="查询类型",
    ):
        query_orders(
            db_path=db,
            query_type=query_type,
        )


@pytest.mark.parametrize(
    "limit",
    [0, 11, True],
)
def test_invalid_limit_rejected(db, limit):
    with pytest.raises(
        ValueError,
        match="limit",
    ):
        query_orders(
            db_path=db,
            query_type="orders_by_status",
            status="已发货",
            limit=limit,
        )


def test_missing_required_filter_rejected(db):
    with pytest.raises(ValueError):
        query_orders(
            db_path=db,
            query_type="order_by_id",
        )

    with pytest.raises(ValueError):
        query_orders(
            db_path=db,
            query_type="orders_by_status",
        )


def test_missing_database_does_not_get_created(
    tmp_path,
):
    path = tmp_path / "missing.db"

    with pytest.raises(FileNotFoundError):
        query_orders(
            db_path=path,
            query_type="order_by_id",
            order_id="O1001",
        )

    assert not path.exists()


def test_database_connection_mode_is_read_only(db):
    con = sqlite3.connect(
        db.resolve().as_uri() + "?mode=ro",
        uri=True,
    )

    try:
        con.execute("PRAGMA query_only=ON")

        with pytest.raises(sqlite3.OperationalError):
            con.execute("DELETE FROM orders")
    finally:
        con.close()


def test_seed_is_idempotent(db):
    initialize_demo_database(db)

    result = query_orders(
        db_path=db,
        query_type="orders_by_status",
        status="待支付",
    )

    assert result.row_count == 2
