
"""Day 4: demonstrate discovery, tool errors and timeouts."""

import asyncio

from dataclasses import asdict
from pathlib import Path

from mcp_reliability import (
    ServerSpec,
    call_one,
    discover_all,
)
from reliability_core import retry_safe_read


ROOT = Path(__file__).resolve().parent

MAIN = ServerSpec(
    "enterprise",
    ROOT / "server.py",
)

DIAGNOSTIC = ServerSpec(
    "diagnostics",
    ROOT / "diagnostic_server.py",
)

DOWN = ServerSpec(
    "offline",
    ROOT / "no_such_server.py",
)


async def main() -> None:
    discoveries = await discover_all(
        [MAIN, DIAGNOSTIC, DOWN],
        seconds=2.0,
    )

    print("服务发现：")
    for item in discoveries:
        print(asdict(item))

    examples = [
        (
            "正常查询",
            MAIN,
            "get_order_status",
            {"order_id": "O1001"},
            1.0,
        ),
        (
            "工具错误",
            DIAGNOSTIC,
            "known_failure",
            {},
            1.0,
        ),
        (
            "工具超时",
            DIAGNOSTIC,
            "slow_echo",
            {"delay_seconds": 1.0},
            0.2,
        ),
        (
            "服务不可用",
            DOWN,
            "ping",
            {},
            1.0,
        ),
    ]

    for label, spec, tool, args, timeout in examples:
        outcome = await call_one(
            spec,
            tool,
            args,
            call_seconds=timeout,
        )
        print(label, asdict(outcome))

    retried = await retry_safe_read(
        lambda: call_one(
            DOWN,
            "ping",
            {},
            call_seconds=0.5,
        ),
        safe_to_retry=True,
        max_attempts=2,
    )

    print(
        "只读请求有限重试：",
        asdict(retried),
    )


if __name__ == "__main__":
    asyncio.run(main())
