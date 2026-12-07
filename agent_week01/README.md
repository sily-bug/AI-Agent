# Agent Tool Schema Demo

基于 Python 3.11 和 Pydantic V2 实现的轻量级 Agent 工具执行框架。

本项目是 Agent 开发学习第一周的工程实践，重点实现工具参数校验、工具注册、统一执行、异常处理、环境配置与 JSONL 结构化日志。

## 1. 功能

当前支持三个工具：

| 工具名称 | 功能 |
|---|---|
| `calculator` | 加减乘除计算 |
| `search` | 搜索本地示例文档 |
| `file_reader` | 读取允许目录中的文本文件 |

主要机制：

- 使用 Pydantic V2 校验工具参数
- 使用 `TOOLS` 注册表管理工具
- 使用 `execute_tool_call()` 统一执行工具
- 使用 `.env` 管理运行配置
- 使用 JSONL 记录工具执行日志
- 使用 `request_id` 关联工具调用
- 对文件读取进行目录边界检查
- 使用 pytest 进行自动化测试

## 2. 项目结构

```text
agent_week01/
├── main.py
├── config.py
├── logger.py
├── tool_schemas.py
├── tool_executor.py
├── requirements.txt
├── .env.example
├── workspace/
│   └── docs/
├── logs/
├── tests/
└── README.md
```

## 3. 环境配置

项目使用 Python 3.11。

各周学习项目共享 Conda 环境 `agent`。

```bash
conda activate agent
python -m pip install -r requirements.txt
```

复制环境配置：

```bash
cp .env.example .env
```

当前配置项：

```dotenv
LOG_LEVEL=INFO
MAX_TOOL_RETRIES=2
MODEL_API_KEY=
```

注意：`MAX_TOOL_RETRIES` 当前仅完成配置读取，尚未实现自动重试。

当前演示不需要真实模型 API Key。

## 4. 运行项目

运行完整演示：

```bash
python main.py --demo
```

指定请求 ID：

```bash
python main.py --demo --request-id req_demo_001
```

也可以准备一份工具调用 JSON 文件，通过以下方式执行：

```bash
python main.py --input workspace/demo_call.json
```

工具调用文件格式示例：

```json
{
  "name": "calculator",
  "arguments": "{\"operation\":\"multiply\",\"a\":6,\"b\":7}"
}
```

## 5. 日志

日志默认写入：

```text
logs/tool_calls.jsonl
```

每行是一条 JSON 记录，包含：

- timestamp
- level
- event
- request_id
- tool
- success
- duration_ms
- error_type

未知工具异常可记录 traceback。

日志文件不应包含 API Key、用户完整提示词或读取到的敏感文件正文。

## 6. 测试

运行全部测试：

```bash
python -m pytest -v
```

仅运行集成测试：

```bash
python -m pytest tests/test_integration.py -v
```

测试覆盖参数校验、工具执行、路径访问限制、异常处理、日志写入和跨模块调用。

## 7. 当前限制

- 尚未连接真实 LLM API
- 搜索工具只检索 `SEARCH_DOCUMENTS` 中登记的本地文档
- 尚未实现 Agent Loop
- 尚未实现工具自动重试
- 文件访问检查适用于当前受控学习环境；生产环境需进一步处理并发修改路径、符号链接竞态和操作系统级隔离问题

后续将逐步扩展真实模型调用、Tool Calling、Agent Loop、RAG 与其他 Agent 工程能力。