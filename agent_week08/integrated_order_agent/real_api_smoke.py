
import os
import secrets
import tempfile
from datetime import datetime, timedelta, timezone

import jwt
from fastapi.testclient import TestClient
from openai import OpenAI

from app import create_app


api_key = os.environ["DEEPSEEK_API_KEY"]

client_llm = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com",
    timeout=30,
    max_retries=1,
)


def real_draft(order_id, address):
    response = client_llm.responses.create(
        model=os.getenv(
            "DEEPSEEK_MODEL",
            "deepseek-flash",
        ),
        instructions=(
            "你是订单变更草案生成助手。"
            "只能根据用户提供的数据生成简洁的中文变更说明。"
            "不得声称订单已修改或已经获得审批。"
        ),
        input=(
            f"订单号：{order_id}\n"
            f"申请修改后的地址：{address}"
        ),
    )

    result = response.output_text.strip()

    if not result:
        raise RuntimeError("empty_llm_draft")

    return result


def headers(user_id, secret):
    token = jwt.encode(
        {
            "sub": user_id,
            "iss": "week08-lab",
            "aud": "week08-api",
            "exp": (
                datetime.now(timezone.utc)
                + timedelta(hours=1)
            ),
        },
        secret,
        algorithm="HS256",
    )

    return {
        "Authorization": f"Bearer {token}"
    }


def main():
    secret = secrets.token_urlsafe(48)

    with tempfile.TemporaryDirectory() as root:
        app = create_app(
            root,
            secret,
            draft_fn=real_draft,
        )

        client = TestClient(app)

        # 1. 创建任务并调用真实 DeepSeek
        created = client.post(
            "/tasks",
            headers=headers("alice", secret),
            json={
                "order_id": "A1001",
                "new_address": "北京市海淀区",
            },
        )

        assert created.status_code == 201, created.text

        task = created.json()
        thread_id = task["thread_id"]

        assert task["pending_approval"] is True
        assert task["business"]["revision"] == 0
        assert task["summary"]

        print("1. 真实 LLM 草案：", task["summary"])
        print("2. 审批暂停成功")

        # 2. 指定审批人恢复任务
        approved = client.post(
            f"/tasks/{thread_id}/decision",
            headers=headers("reviewer1", secret),
            json={"decision": "approve"},
        )

        assert approved.status_code == 200, approved.text
        assert approved.json()["status"] == "completed"
        assert approved.json()["business"]["revision"] == 1

        print("3. 人工审批与订单修改成功")

        # 3. 模拟通知 Worker 执行
        sent = client.post(
            f"/tasks/{thread_id}/dispatch",
            headers=headers("reviewer1", secret),
        )

        assert sent.status_code == 200, sent.text
        assert sent.json()["provider_deliveries"] == 1

        print("4. 模拟外部通知成功")
        print("5. Day6 真实 API 联合验证通过")


if __name__ == "__main__":
    main()
