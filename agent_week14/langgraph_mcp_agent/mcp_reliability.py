
"""MCP SDK v1: isolated discovery, timeout and error classification."""

import asyncio
import logging
import sys

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Literal

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import McpError

from reliability_core import Outcome


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ServerSpec:
    name: str
    script: Path


@dataclass(frozen=True)
class Discovery:
    server: str
    status: Literal[
        "ready",
        "timeout",
        "unavailable",
        "protocol_error",
    ]
    tool_names: tuple[str, ...] = ()


def _kind(exc: BaseException) -> str:
    """Classify exceptions, including nested task-group errors."""

    if isinstance(exc, BaseExceptionGroup):
        kinds = [
            _kind(sub)
            for sub in exc.exceptions
        ]

        if "timeout" in kinds:
            return "timeout"

        if "protocol_error" in kinds:
            return "protocol_error"

        return "unavailable"

    if isinstance(
        exc,
        (asyncio.TimeoutError, TimeoutError),
    ):
        return "timeout"

    if isinstance(exc, McpError):
        # MCP SDK v1 uses code 408 for request read timeout.
        if exc.error.code == 408:
            return "timeout"

        return "protocol_error"

    return "unavailable"



def _params(spec: ServerSpec) -> StdioServerParameters:
    script = Path(spec.script).expanduser().resolve()

    if not script.is_file():
        raise FileNotFoundError(
            f"MCP Server 脚本不存在：{script.name}"
        )

    return StdioServerParameters(
        command=sys.executable,
        args=[str(script)],
    )



async def discover_one(
    spec: ServerSpec,
    *,
    seconds: float = 2.0,
) -> Discovery:
    """Discover one server within its own error boundary."""

    if seconds <= 0:
        raise ValueError("seconds 必须大于零")

    try:
        async with stdio_client(
            _params(spec)
        ) as (read, write):

            async with ClientSession(
                read,
                write,
                read_timeout_seconds=timedelta(
                    seconds=seconds
                ),
            ) as session:

                await session.initialize()

                tools = (
                    await session.list_tools()
                ).tools

                return Discovery(
                    server=spec.name,
                    status="ready",
                    tool_names=tuple(
                        tool.name for tool in tools
                    ),
                )

    except Exception as exc:
        logger.warning(
            "MCP discover failed: server=%s type=%s",
            spec.name,
            type(exc).__name__,
        )

        return Discovery(
            spec.name,
            _kind(exc),
        )


async def discover_all(
    specs: list[ServerSpec],
    *,
    seconds: float = 2.0,
    concurrency: int = 3,
) -> list[Discovery]:
    """Discover servers concurrently and isolate failures."""

    if concurrency < 1:
        raise ValueError("concurrency 必须大于零")

    if len({s.name for s in specs}) != len(specs):
        raise ValueError("Server 名称必须唯一")

    semaphore = asyncio.Semaphore(concurrency)

    async def run_one(
        spec: ServerSpec,
    ) -> Discovery:
        async with semaphore:
            return await discover_one(
                spec,
                seconds=seconds,
            )

    return await asyncio.gather(
        *(run_one(spec) for spec in specs)
    )


async def call_one(
    spec: ServerSpec,
    tool_name: str,
    args: dict,
    *,
    connect_seconds: float = 2.0,
    call_seconds: float = 1.0,
) -> Outcome:
    """Call a tool with read timeouts and classified results."""

    if connect_seconds <= 0 or call_seconds <= 0:
        raise ValueError("超时必须大于零")

    try:
        async with stdio_client(
            _params(spec)
        ) as (read, write):

            async with ClientSession(
                read,
                write,
                read_timeout_seconds=timedelta(
                    seconds=connect_seconds
                ),
            ) as session:

                await session.initialize()

                result = await session.call_tool(
                    tool_name,
                    arguments=args,
                    read_timeout_seconds=timedelta(
                        seconds=call_seconds
                    ),
                )

                if result.isError:
                    return Outcome(
                        status="tool_error",
                        error_code="TOOL_EXECUTION_FAILED",
                    )

                return Outcome(
                    status="ok",
                    data=result.structuredContent,
                )

    except Exception as exc:
        kind = _kind(exc)

        logger.warning(
            "MCP call failed: server=%s type=%s",
            spec.name,
            type(exc).__name__,
        )

        return Outcome(
            status=kind,
            error_code=kind.upper(),
        )
