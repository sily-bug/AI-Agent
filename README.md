# AI Agent 开发学习计划

本文整理自 [AI_Agent_.docx](./AI_Agent_.docx)，面向 Agent 开发实习和大模型应用工程岗位，提供一条以项目实践为主线的 20 周学习路线。


计划强调可运行的代码、测试和项目交付。已掌握的内容可以先通过诊断跳过重复学习，但仍应完成相应的实践验收。



## 20 周路线图

| 周次 | 主题 | 核心交付物 |
| --- | --- | --- |
| 1 | Python 工程基础诊断与数据模型 | 工具参数校验脚本与测试 |
| 2 | HTTP 异步编程与基础接口 | 异步 FastAPI 小服务 |
| 3 | LLM API 与模型请求完整链路 | 统一 LLM 客户端与流式输出 |
| 4 | Prompt 设计与第一版 Agent Loop | 支持多轮工具调用的最小 Agent |
| 5 | Agent 核心能力与手写项目验收 | 完整手写 ReAct Agent |
| 6 | LangChain 基本组件 | LangChain 工具封装与框架对比 |
| 7 | LangGraph 状态图与工作流 | 可追踪状态的工作流 Agent |
| 8 | 持久化与人工介入 | 可恢复、需人工审批的 Agent |
| 9 | RAG 原理和文档预处理 | 文档索引、检索脚本与测试集 |
| 10 | 向量索引与混合检索 | 关键词、向量、混合检索实验 |
| 11 | Rerank 与完整 RAG 应用 | 可运行的 RAG 知识库 Agent |
| 12 | Agentic RAG 主动检索 | 主动检索 Agent 与效果对比 |
| 13 | MCP 协议与客户端 | MCP 客户端连接和工具调用验证 |
| 14 | MCP Server 实现与 Agent 集成 | 自建 MCP Server 并接入 LangGraph |
| 15 | 多 Agent 编排 | 多 Agent 协作原型与对比记录 |
| 16 | 数据库和用户会话 | 多用户 Agent API 服务 |
| 17 | 模型部署与交付 | 容器化服务与性能记录 |
| 18 | 评测、安全和可观测性 | Agent 评测与安全测试报告 |
| 19 | 综合项目架构与实现 | 综合项目 MVP、架构图和接口文档 |
| 20 | 综合项目交付与面试复盘 | 可复现的 GitHub 项目、复盘和简历描述 |

## 知识清单范围

原计划包含 100 项知识点。检查每一项时，至少应能说明它的作用、演示相关代码，或举出一个失败案例。

| 序号 | 模块 | 覆盖内容 |
| --- | --- | --- |
| 1–12 | Python 与工程基础 | Python、异常、JSON、类型与 Pydantic、HTTP、异步、Git、Linux、虚拟环境 |
| 13–24 | 大模型基础与 API | Transformer、Token、上下文、消息角色、同步/异步/流式调用、工具调用、结构化输出、重试与限流 |
| 25–32 | 提示词工程 | Zero-shot/Few-shot、System Prompt、任务约束、ReAct、规划、反思、Prompt Injection 防护 |
| 33–44 | Agent 核心原理 | Agent Loop、工具注册与执行、状态、记忆、上下文管理、终止条件、权限与审批 |
| 45–52 | Agent 开发框架 | LangChain、LangGraph、Checkpoint、Human-in-the-Loop、OpenAI Agents SDK 及其他框架 |
| 53–64 | RAG | 文档处理、切分、Embedding、向量与关键词检索、混合检索、重排序、主动检索和评测 |
| 65–72 | MCP | Host/Client/Server、Tools/Resources/Prompts、Schema、通信方式、权限控制与 Agent 集成 |
| 73–79 | 多 Agent | Supervisor/Worker、Router、Handoff、委派、共享状态、并行执行和成本权衡 |
| 80–85 | 后端与数据库 | FastAPI、SQL、Redis、REST/SSE/WebSocket、异步任务、认证与权限 |
| 86–90 | 模型部署与推理 | 云端 API、本地模型、vLLM、Tool Calling 适配、延迟/吞吐/成本、Docker 与 CI/CD |
| 91–96 | 评测、调试与安全 | Trace、日志、测试集、成功率、回归测试、Prompt Injection、隐私和压测 |
| 97–100 | 项目实践 | 手写 ReAct Agent、企业知识库 RAG、LangGraph + MCP Agent、多 Agent 系统 |

