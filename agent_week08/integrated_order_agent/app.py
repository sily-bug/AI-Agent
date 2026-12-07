
import threading
from dataclasses import dataclass
from typing import Annotated, Literal, TypedDict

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

from store import Store, AccessDenied, BusinessConflict


# ============================================================
# 1. 模型与业务数据
# ============================================================

class TaskInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(min_length=1)
    new_address: str = Field(min_length=1)


class DecisionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "reject"]


class OrderState(TypedDict):
    operation_id: str
    order_id: str
    new_address: str
    status: str
    summary: str
    decision: str | None


@dataclass(frozen=True)
class Identity:
    user_id: str
    role: str


class MockDraft:
    def __call__(self, order_id, address):
        return (
            f"申请将订单 {order_id} "
            f"的收货地址修改为 {address}"
        )


def config_for(thread_id):
    return {
        "configurable": {
            "thread_id": thread_id
        }
    }


# ============================================================
# 2. LangGraph 工作流
# ============================================================

def build_graph(
    store: Store,
    saver,
    draft_fn,
    *,
    fail_after_commit=False,
):
    def draft(state: OrderState):
        summary = draft_fn(
            state["order_id"],
            state["new_address"],
        )

        return {
            "summary": summary,
            "status": "drafted",
        }

    def human_review(
        state: OrderState,
        config: RunnableConfig,
    ):
        decision = interrupt({
            "type": "order_change_approval",
            "order_id": state["order_id"],
            "new_address": state["new_address"],
            "summary": state["summary"],
        })

        thread_id = config["configurable"]["thread_id"]

        task = store.task(thread_id)
        approval = store.approval(thread_id)

        # Command(resume=...) 不等于可信授权
        if (
            task is None
            or approval != (task[1], decision)
            or decision not in ("approve", "reject")
        ):
            raise AccessDenied("untrusted_decision")

        return {
            "decision": decision,
            "status": (
                "approved"
                if decision == "approve"
                else "rejected"
            ),
        }

    def route(state: OrderState):
        return (
            "apply_change"
            if state["decision"] == "approve"
            else "cancel"
        )

    def apply_change(
        state: OrderState,
        config: RunnableConfig,
    ):
        thread_id = config["configurable"]["thread_id"]

        revision, outcome = store.apply_change(
            thread_id,
            state,
        )

        # 故障注入：数据库已经提交，节点随后失败
        if fail_after_commit:
            raise RuntimeError(
                "simulated_after_business_commit"
            )

        return {
            "status": "completed",
        }

    def cancel(state: OrderState):
        return {"status": "rejected"}

    builder = StateGraph(OrderState)

    builder.add_node("draft", draft)
    builder.add_node("human_review", human_review)
    builder.add_node("apply_change", apply_change)
    builder.add_node("cancel", cancel)

    builder.add_edge(START, "draft")
    builder.add_edge("draft", "human_review")

    builder.add_conditional_edges(
        "human_review",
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
# 3. 查询 Checkpoint 与业务状态
# ============================================================

def read_status(graph, store, thread_id):
    snapshot = graph.get_state(
        config_for(thread_id)
    )

    if snapshot is None or not snapshot.values:
        raise HTTPException(
            status_code=409,
            detail="checkpoint_not_found",
        )

    requests = [
        item.value
        for task in snapshot.tasks
        for item in task.interrupts
    ]

    return {
        "thread_id": thread_id,
        "status": snapshot.values.get("status"),
        "summary": snapshot.values.get("summary"),
        "next": list(snapshot.next),
        "pending_approval": bool(requests),
        "approval_requests": requests,
        "business": store.business_view(thread_id),
        "provider_deliveries": store.provider_count(
            thread_id
        ),
    }


# ============================================================
# 4. FastAPI 应用
# ============================================================

def create_app(
    root,
    jwt_secret,
    *,
    draft_fn=None,
    enable_faults=False,
):
    if len(jwt_secret) < 32:
        raise ValueError("jwt_secret_too_short")

    store = Store(root)
    draft_fn = draft_fn or MockDraft()

    app = FastAPI(
        title="Week08 Day6 Integrated Order Agent"
    )

    bearer = HTTPBearer(auto_error=False)

    # 教学版单进程互斥
    # 不代表多服务器环境下的分布式任务锁
    lock = threading.RLock()

    def authenticate(
        credentials: Annotated[
            HTTPAuthorizationCredentials | None,
            Depends(bearer),
        ],
    ) -> Identity:
        if credentials is None:
            raise HTTPException(
                status_code=401,
                detail="missing_token",
            )

        try:
            claims = jwt.decode(
                credentials.credentials,
                jwt_secret,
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
                status_code=401,
                detail="invalid_token",
            ) from exc

        user_id = claims.get("sub")

        if not isinstance(user_id, str) or not user_id:
            raise HTTPException(
                status_code=401,
                detail="invalid_subject",
            )

        role = store.role(user_id)

        if role is None:
            raise HTTPException(
                status_code=401,
                detail="unknown_user",
            )

        return Identity(user_id, role)

    CurrentUser = Annotated[
        Identity,
        Depends(authenticate),
    ]

    def authorize(thread_id, user, *, decision=False):
        task = store.task(thread_id)

        if task is None:
            raise HTTPException(
                status_code=404,
                detail="unknown_task",
            )

        owner, reviewer, _, _, _ = task

        if decision:
            if (
                user.role != "reviewer"
                or user.user_id != reviewer
            ):
                raise HTTPException(
                    status_code=403,
                    detail="approval_forbidden",
                )
        elif user.user_id not in (owner, reviewer):
            raise HTTPException(
                status_code=403,
                detail="task_forbidden",
            )

        return task

    def graph_status(thread_id):
        with SqliteSaver.from_conn_string(
            str(store.checkpoints)
        ) as saver:
            graph = build_graph(store, saver, draft_fn)
            return read_status(graph, store, thread_id)

    def run_graph(thread_id, value, *, fail=False):
        with SqliteSaver.from_conn_string(
            str(store.checkpoints)
        ) as saver:
            graph = build_graph(
                store,
                saver,
                draft_fn,
                fail_after_commit=fail,
            )

            graph.invoke(
                value,
                config=config_for(thread_id),
                durability="sync",
            )

            return read_status(graph, store, thread_id)

    # --------------------------------------------------------
    # 任务创建
    # --------------------------------------------------------

    @app.post("/tasks", status_code=201)
    def create_task(
        body: TaskInput,
        user: CurrentUser,
    ):
        if user.role != "customer":
            raise HTTPException(
                status_code=403,
                detail="customer_required",
            )

        with lock:
            thread_id, operation_id = store.create_task(
                user.user_id,
                body.order_id,
                body.new_address,
            )

            return run_graph(
                thread_id,
                {
                    "operation_id": operation_id,
                    "order_id": body.order_id,
                    "new_address": body.new_address,
                    "status": "received",
                    "summary": "",
                    "decision": None,
                },
            )

    # --------------------------------------------------------
    # 查询状态
    # --------------------------------------------------------

    @app.get("/tasks/{thread_id}")
    def inspect_task(
        thread_id: str,
        user: CurrentUser,
    ):
        authorize(thread_id, user)

        with lock:
            return graph_status(thread_id)

    # --------------------------------------------------------
    # 提交人工审批
    # --------------------------------------------------------

    @app.post("/tasks/{thread_id}/decision")
    def decide(
        thread_id: str,
        body: DecisionInput,
        user: CurrentUser,
        inject_after_commit: bool = False,
    ):
        if inject_after_commit and not enable_faults:
            raise HTTPException(
                status_code=403,
                detail="fault_injection_disabled",
            )

        with lock:
            authorize(thread_id, user, decision=True)

            before = graph_status(thread_id)

            if not before["pending_approval"]:
                raise HTTPException(
                    status_code=409,
                    detail="not_waiting_for_approval",
                )

            store.save_approval(
                thread_id,
                user.user_id,
                body.decision,
            )

            try:
                return run_graph(
                    thread_id,
                    Command(resume=body.decision),
                    fail=inject_after_commit,
                )
            except RuntimeError as exc:
                if str(exc) != "simulated_after_business_commit":
                    raise

                raise HTTPException(
                    status_code=503,
                    detail="simulated_after_business_commit",
                ) from exc

    # --------------------------------------------------------
    # 恢复已经持久化的任务
    # --------------------------------------------------------

    @app.post("/tasks/{thread_id}/resume")
    def resume_task(
        thread_id: str,
        user: CurrentUser,
    ):
        with lock:
            authorize(thread_id, user)

            before = graph_status(thread_id)

            if not before["next"]:
                return {
                    "outcome": "already_finished",
                    **before,
                }

            approval = store.approval(thread_id)

            if approval is None:
                raise HTTPException(
                    status_code=409,
                    detail="approval_required",
                )

            if before["pending_approval"]:
                value = Command(resume=approval[1])
            else:
                value = None

            result = run_graph(thread_id, value)

            return {
                "outcome": "resumed",
                **result,
            }

    # --------------------------------------------------------
    # 通知投递：模拟内部 Worker 调度入口
    # --------------------------------------------------------

    @app.post("/tasks/{thread_id}/dispatch")
    def dispatch_notification(
        thread_id: str,
        user: CurrentUser,
        inject_lost_ack: bool = False,
    ):
        if inject_lost_ack and not enable_faults:
            raise HTTPException(
                status_code=403,
                detail="fault_injection_disabled",
            )

        with lock:
            authorize(thread_id, user, decision=True)

            try:
                outcome = store.dispatch(
                    thread_id,
                    fail_after_send=inject_lost_ack,
                )
            except BusinessConflict as exc:
                raise HTTPException(
                    status_code=409,
                    detail=str(exc),
                ) from exc
            except RuntimeError as exc:
                if str(exc) != (
                    "simulated_lost_notification_ack"
                ):
                    raise

                raise HTTPException(
                    status_code=503,
                    detail=str(exc),
                ) from exc

            return {
                "outcome": outcome,
                **graph_status(thread_id),
            }

    return app
