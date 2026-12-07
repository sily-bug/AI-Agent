"""
HTTP 故障分类。

基础设施层负责识别故障；
ExecutionGuard 决定是否重试。
"""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

from ..domain.errors import (
    AgentError,
    TemporaryFailure,
)


TRANSIENT_CODES = {
    408,
    429,
    500,
    502,
    503,
    504,
}


def parse_retry_after(
    value: str | None,
) -> float | None:

    if not value:
        return None

    try:
        return max(
            0,
            float(value),
        )

    except ValueError:
        try:
            dt = parsedate_to_datetime(
                value
            )

            if dt.tzinfo is None:
                dt = dt.replace(
                    tzinfo=timezone.utc
                )

            return max(
                0.0,
                (
                    dt
                    - datetime.now(timezone.utc)
                ).total_seconds(),
            )

        except (
            TypeError,
            ValueError,
            OverflowError,
        ):
            return None


async def request_json(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    json_body=None,
    headers=None,
) -> dict:

    try:
        response = await client.request(
            method,
            url,
            json=json_body,
            headers=headers,
        )

    except (
        httpx.TimeoutException,
        httpx.TransportError,
    ) as exc:
        raise TemporaryFailure(
            type(exc).__name__
        ) from exc

    status = response.status_code

    if status in TRANSIENT_CODES:
        raise TemporaryFailure(
            f"HTTP {status}",
            retry_after_s=(
                parse_retry_after(
                    response.headers.get(
                        "Retry-After"
                    )
                )
            ),
        )

    if status in (401, 403):
        raise AgentError(
            "UPSTREAM_AUTH_DENIED"
        )

    if status >= 400:
        # 不假定所有 HTTP 4xx 都是
        # “确定无副作用”的业务拒绝。
        raise AgentError(
            f"HTTP_{status}"
        )

    try:
        result = response.json()

    except ValueError as exc:
        raise AgentError(
            "UPSTREAM_INVALID_JSON"
        ) from exc

    if not isinstance(
        result,
        dict,
    ):
        raise AgentError(
            "UPSTREAM_INVALID_JSON"
        )

    return result