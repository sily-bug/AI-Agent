# Async Tool API

基于 FastAPI、HTTPX 和 asyncio 实现的异步工具调用服务。

项目采用主 API + Tool Provider 的双服务架构，实现工具调用、异步并发、超时重试、SSE 流式响应和并发数量控制。

## 1. 项目功能

- FastAPI 提供 HTTP API 接口
- Calculator 和 Search 两种工具
- HTTPX AsyncClient 实现异步 HTTP 通信
- asyncio 实现串行与并发任务执行
- 请求超时控制
- 失败重试与退避等待
- SSE 流式返回任务执行结果
- asyncio.Semaphore 限制最大并发请求数量
- pytest 自动化测试

## 2. 项目结构

```text
async_tool_api/
├── app/
│   ├── api/
│   │   └── routes/
│   │       ├── executions.py
│   │       ├── health.py
│   │       ├── stream.py
│   │       └── tools.py
│   ├── core/
│   │   ├── config.py
│   │   └── exceptions.py
│   ├── schemas/
│   │   ├── execution.py
│   │   └── tool.py
│   ├── services/
│   │   ├── concurrency.py
│   │   ├── http_client.py
│   │   └── tool_executor.py
│   └── main.py
├── provider/
│   └── main.py
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_concurrency.py
│   ├── test_executor.py
│   └── test_stream.py
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
