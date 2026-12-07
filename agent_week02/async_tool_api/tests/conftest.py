import pytest
import httpx

from app.main import app as main_app
from provider.main import app as provider_app

from app.services.http_client import get_http_client


# 固定使用 asyncio 后端
@pytest.fixture
def anyio_backend():
    return "asyncio"


# 创建测试客户端
@pytest.fixture
async def api_client():

    # 启动主 API 的 lifespan
    async with main_app.router.lifespan_context(main_app):

        # 创建 Provider 测试客户端
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=provider_app),
            base_url="http://provider"
        ) as provider_client:

            # 替换主 API 的 HTTP 客户端依赖
            main_app.dependency_overrides[get_http_client] = (
                lambda: provider_client
            )

            try:

                # 创建主 API 测试客户端
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=main_app),
                    base_url="http://testserver"
                ) as client:

                    yield client

            finally:

                # 清理依赖覆盖
                main_app.dependency_overrides.clear()