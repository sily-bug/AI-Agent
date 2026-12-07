
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, TypedDict
from uuid import uuid4

import jwt
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import (
    HTTPAuthorizationCredentials,
    HTTPBearer,
)
from jwt.exceptions import InvalidTokenError
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, END, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field


# ============================================================
# 1. 数据模型
# ============================================================

class NewTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(min_length=1)
    new_address: str = Field(min_length=1)


class ApprovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "reject"]


class OrderState(TypedDict):
    order_id: str
    new_address: str
    status: str
    decision: str | None


@dataclass(frozen=True)
class Identity:
    user_id: str
    role: str


def connect(db: Path):
    return sqlite3.connect(db, timeout=10)


# ============================================================
# 2. 数据库初始化
# ============================================================

def initialize(db: Path):
    db.parent.mkdir(parents=True, exist_ok=True)

    with closing(connect(db)) as conn, conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            role TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS tasks (
            thread_id TEXT PRIMARY KEY,
            owner_id TEXT NOT NULL,
            approver_id TEXT NOT NULL,
            order_id TEXT NOT NULL,
            new_address TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS approvals (
            thread_id TEXT PRIMARY KEY,
            reviewer_id TEXT NOT NULL,
            decision TEXT NOT NULL
                CHECK(decision IN ('approve', 'reject'))
        );

        CREATE TABLE IF NOT EXISTS order_changes (
            thread_id TEXT PRIMARY KEY,
            order_id TEXT NOT NULL,
            new_address TEXT NOT NULL
        );
        """)

        # 本地教学账号，生产系统应接入用户管理服务
        conn.executemany(
            "INSERT OR IGNORE INTO users"
            "(user_id, role) VALUES (?, ?)",
            [
                ("alice", "customer"),
                ("bob", "customer"),
                ("reviewer1", "reviewer"),
                ("reviewer2", "reviewer"),
            ],
        )


def load_task(db: Path, thread_id: str):
    with closing(connect(db)) as conn:
        return conn.execute(
            "SELECT owner_id, approver_id, "
            "order_id, new_address "
            "FROM tasks WHERE thread_id=?",
            (thread_id,),
        ).fetchone()


def load_approval(db: Path, thread_id: str):
    with closing(connect(db)) as conn:
        return conn.execute(
            "SELECT reviewer_id, decision "
            "FROM approvals WHERE thread_id=?",
            (thread_id,),
        ).fetchone()


# ============================================================
# 3. LangGraph 工作流
# ============================================================

def build_graph(db: Path, saver: SqliteSaver):

    def draft(state: OrderState):
        return {"status": "drafted"}

    def human_approval(
        state: OrderState,
        config: RunnableConfig,
    ):
        response = interrupt({
            "kind": "order_change_approval",
            "order_id": state["order_id"],
            "new_address": state["new_address"],
        })

        thread_id = config["configurable"]["thread_id"]

        # 二次校验：必须存在服务端审批记录
        record = load_approval(db, thread_id)

        if record is None or record[1] != response:
            raise PermissionError("untrusted_approval")

        return {
            "decision": record[1],
            "status": (
                "approved"
                if record[1] == "approve"
                else "rejected"
            ),
        }

    def route(state: OrderState):
        if state["decision"] == "approve":
            return "apply_change"
        return "cancel"

    def apply_change(
        state: OrderState,
        config: RunnableConfig,
    ):
        thread_id = config["configurable"]["thread_id"]

        with closing(connect(db)) as conn, conn:
            task = conn.execute(
                "SELECT approver_id, order_id, new_address "
                "FROM tasks WHERE thread_id=?",
                (thread_id,),
            ).fetchone()

            decision = conn.execute(
                "SELECT reviewer_id, decision "
                "FROM approvals WHERE thread_id=?",
                (thread_id,),
            ).fetchone()

            # 写入前再次验证可信授权与变更内容
            if (
                task is None
                or decision is None
                or decision != (task[0], "approve")
                or state["decision"] != "approve"
                or (
                    state["order_id"],
                    state["new_address"],
                ) != task[1:]
            ):
                raise PermissionError("approval_required")

            reviewer_role = conn.execute(
                "SELECT role FROM users WHERE user_id=?",
                (decision[0],),
            ).fetchone()

            if reviewer_role != ("reviewer",):
                raise PermissionError(
                    "reviewer_role_required"
                )

            # 基础去重保护，Day 5 将深入幂等事务
            conn.execute(
                "INSERT INTO order_changes"
                "(thread_id, order_id, new_address) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(thread_id) DO NOTHING",
                (
                    thread_id,
                    state["order_id"],
                    state["new_address"],
                ),
            )

        return {"status": "completed"}

    def cancel(state: OrderState):
        return {"status": "rejected"}

    builder = StateGraph(OrderState)

    builder.add_node("draft", draft)
    builder.add_node("human_approval", human_approval)
    builder.add_node("apply_change", apply_change)
    builder.add_node("cancel", cancel)

    builder.add_edge(START, "draft")
    builder.add_edge("draft", "human_approval")

    builder.add_conditional_edges(
        "human_approval",
        route,
        {
            "apply_change": "apply_change",
            "cancel": "cancel",
        },
    )

    builder.add_edge("apply_change", END)
    builder.add_edge("cancel", END)

    return builder.compile(checkpointer=saver)


# ============================================================
# 4. Checkpoint 状态读取
# ============================================================

def config_for(thread_id: str):
    return {
        "configurable": {
            "thread_id": thread_id
        }
    }


def read_status(graph, thread_id: str):
    snapshot = graph.get_state(
        config_for(thread_id)
    )

    if not snapshot or not snapshot.values:
        raise HTTPException(
            409, "checkpoint_not_found"
        )

    interrupts = [
        item.value
        for task in snapshot.tasks
        for item in task.interrupts
    ]

    return {
        "thread_id": thread_id,
        "status": snapshot.values["status"],
        "decision": snapshot.values["decision"],
        "next": list(snapshot.next),
        "pending_approval": bool(interrupts),
        "approval_requests": interrupts,
    }


# ============================================================
# 5. FastAPI 应用
# ============================================================

def create_app(
    db_path: str | Path,
    secret: str,
) -> FastAPI:

    if len(secret) < 32:
        raise ValueError(
            "JWT secret must be at least 32 characters"
        )

    db = Path(db_path).resolve()
    initialize(db)

    app = FastAPI(
        title="Week 08 Day 4 - Authorized HITL"
    )

    bearer = HTTPBearer(auto_error=False)

    # --------------------------------------------------------
    # 身份认证
    # --------------------------------------------------------

    def authenticated_user(
        credentials: Annotated[
            HTTPAuthorizationCredentials | None,
            Depends(bearer),
        ],
    ) -> Identity:

        if credentials is None:
            raise HTTPException(
                401, "missing_bearer_token"
            )

        try:
            claims = jwt.decode(
                credentials.credentials,
                secret,
                algorithms=["HS256"],
                audience="week08-api",
                issuer="week08-lab",
                options={
                    "require": [
                        "sub", "exp", "iss", "aud"
                    ]
                },
            )
        except InvalidTokenError as exc:
            raise HTTPException(
                401, "invalid_token"
            ) from exc

        user_id = claims.get("sub")

        if (
            not isinstance(user_id, str)
            or not user_id
        ):
            raise HTTPException(
                401, "invalid_subject"
            )

        # 角色由可信服务端数据确定
        with closing(connect(db)) as conn:
            row = conn.execute(
                "SELECT role FROM users WHERE user_id=?",
                (user_id,),
            ).fetchone()

        if row is None:
            raise HTTPException(
                401, "unknown_user"
            )

        return Identity(user_id, row[0])

    CurrentUser = Annotated[
        Identity,
        Depends(authenticated_user),
    ]

    # --------------------------------------------------------
    # 应用层授权
    # --------------------------------------------------------

    def authorized_task(
        thread_id: str,
        user: Identity,
        *,
        approval=False,
    ):
        task = load_task(db, thread_id)

        if task is None:
            raise HTTPException(404, "task_not_found")

        owner, approver, _, _ = task

        if approval:
            if (
                user.role != "reviewer"
                or user.user_id != approver
            ):
                raise HTTPException(
                    403, "approval_forbidden"
                )

        elif user.user_id not in (owner, approver):
            raise HTTPException(
                403, "task_forbidden"
            )

        return task

    # --------------------------------------------------------
    # 新建任务
    # --------------------------------------------------------

    @app.post("/tasks", status_code=201)
    def create_task(
        body: NewTask,
        user: CurrentUser,
    ):
        if user.role != "customer":
            raise HTTPException(
                403, "customer_required"
            )

        # thread_id 由服务器生成
        thread_id = str(uuid4())

        with closing(connect(db)) as conn, conn:
            conn.execute(
                "INSERT INTO tasks"
                "(thread_id, owner_id, approver_id, "
                "order_id, new_address) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    thread_id,
                    user.user_id,
                    "reviewer1",
                    body.order_id,
                    body.new_address,
                ),
            )

        with SqliteSaver.from_conn_string(
            str(db)
        ) as saver:

            graph = build_graph(db, saver)

            graph.invoke(
                {
                    "order_id": body.order_id,
                    "new_address": body.new_address,
                    "status": "received",
                    "decision": None,
                },
                config=config_for(thread_id),
                durability="sync",
            )

            return {
                "approver_id": "reviewer1",
                **read_status(graph, thread_id),
            }

    # --------------------------------------------------------
    # 查询任务状态
    # --------------------------------------------------------

    @app.get("/tasks/{thread_id}")
    def inspect_task(
        thread_id: str,
        user: CurrentUser,
    ):
        authorized_task(thread_id, user)

        with SqliteSaver.from_conn_string(
            str(db)
        ) as saver:

            graph = build_graph(db, saver)
            return read_status(graph, thread_id)

    # --------------------------------------------------------
    # 人工审批并恢复工作流
    # --------------------------------------------------------

    @app.post("/tasks/{thread_id}/decision")
    def decide(
        thread_id: str,
        body: ApprovalRequest,
        user: CurrentUser,
    ):
        # 最重要的顺序：授权在恢复前完成
        authorized_task(
            thread_id,
            user,
            approval=True,
        )

        with SqliteSaver.from_conn_string(
            str(db)
        ) as saver:

            graph = build_graph(db, saver)
            before = read_status(graph, thread_id)

            if not before["pending_approval"]:
                raise HTTPException(
                    409, "not_waiting_for_approval"
                )

            # 服务器记录经过验证的审批决定
            with closing(connect(db)) as conn, conn:
                existing = conn.execute(
                    "SELECT reviewer_id, decision "
                    "FROM approvals WHERE thread_id=?",
                    (thread_id,),
                ).fetchone()

                if existing is None:
                    conn.execute(
                        "INSERT INTO approvals"
                        "(thread_id, reviewer_id, decision) "
                        "VALUES (?, ?, ?)",
                        (
                            thread_id,
                            user.user_id,
                            body.decision,
                        ),
                    )

                elif existing != (
                    user.user_id,
                    body.decision,
                ):
                    raise HTTPException(
                        409, "decision_conflict"
                    )

            # 审批决定已被服务端记录，恢复 LangGraph
            graph.invoke(
                Command(resume=body.decision),
                config=config_for(thread_id),
                durability="sync",
            )

            return read_status(graph, thread_id)

    # --------------------------------------------------------
    # 查询实际订单修改记录
    # --------------------------------------------------------

    @app.get("/tasks/{thread_id}/changes")
    def changes(
        thread_id: str,
        user: CurrentUser,
    ):
        authorized_task(thread_id, user)

        with closing(connect(db)) as conn:
            rows = conn.execute(
                "SELECT order_id, new_address "
                "FROM order_changes WHERE thread_id=?",
                (thread_id,),
            ).fetchall()

        return {
            "changes": [
                {
                    "order_id": order_id,
                    "new_address": new_address,
                }
                for order_id, new_address in rows
            ]
        }

    return app
