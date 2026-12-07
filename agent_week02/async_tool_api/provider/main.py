from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import asyncio

app = FastAPI(
    title="Tool Provider API",
    description="Mock Tool Provider Service",
    version="0.1.0"
)


# =========================
# 请求数据模型
# =========================

class CalculatorRequest(BaseModel):

    a: float

    b: float

    operation: Literal[
        "add",
        "subtract",
        "multiply",
        "divide"
    ]


class SearchRequest(BaseModel):

    query: str = Field(min_length=1)

    top_k: int = Field(
        default=3,
        ge=1,
        le=10
    )

    # 用于模拟不同的工具执行耗时
    delay_seconds: float = Field(
        default=1.0,
        ge=0,
        le=10
    )

# =========================
# 健康检查
# =========================

@app.get("/health")
async def health_check():

    return {
        "status": "ok",
        "service": "tool_provider"
    }


# =========================
# Calculator 工具
# =========================

@app.post("/tools/calculator")
async def calculator(request: CalculatorRequest):

    a = request.a
    b = request.b

    if request.operation == "add":

        result = a + b

    elif request.operation == "subtract":

        result = a - b

    elif request.operation == "multiply":

        result = a * b

    elif request.operation == "divide":

        if b == 0:
            raise HTTPException(
                status_code=400,
                detail="Division by zero is not allowed"
            )

        result = a / b
# 模拟工具执行过程中的 I/O 等待
    await asyncio.sleep(1)
    return {
        "tool": "calculator",
        "operation": request.operation,
        "result": result
    }


# =========================
# Search 工具
# =========================

@app.post("/tools/search")
async def search(request: SearchRequest):

    results = [
        {
            "title": "FastAPI 官方文档",
            "url": "https://fastapi.tiangolo.com/",
            "snippet": "FastAPI 是一个 Python Web 框架。"
        },
        {
            "title": "HTTPX 官方文档",
            "url": "https://www.python-httpx.org/",
            "snippet": "HTTPX 支持同步和异步 HTTP 请求。"
        },
        {
            "title": "Pydantic 官方文档",
            "url": "https://docs.pydantic.dev/",
            "snippet": "Pydantic 提供基于类型注解的数据校验。"
        }
    ]
    await asyncio.sleep(request.delay_seconds)
    return {
        "tool": "search",
        "query": request.query,
        "results": results[:request.top_k],
        "mock": True
    }