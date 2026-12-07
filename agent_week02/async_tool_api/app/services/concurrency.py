import asyncio

from fastapi import Request


def get_tool_semaphore(
    request: Request
) -> asyncio.Semaphore:

    return request.app.state.tool_semaphore