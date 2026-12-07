import asyncio

from contextlib import asynccontextmanager

import httpx

from fastapi import FastAPI, Request

from app.core.config import (
    PROVIDER_BASE_URL,
    HTTP_TIMEOUT_SECONDS,
    MAX_CONCURRENT_TOOLS
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    async with httpx.AsyncClient(
        base_url=PROVIDER_BASE_URL,
        timeout=HTTP_TIMEOUT_SECONDS
    ) as client:

        # 创建共享 HTTP 客户端
        app.state.http_client = client

        # 创建共享 Semaphore
        app.state.tool_semaphore = asyncio.Semaphore(
            MAX_CONCURRENT_TOOLS
        )

        yield


def get_http_client(
    request: Request
) -> httpx.AsyncClient:

    return request.app.state.http_client