# 第三周第 6 天第三阶段：LLM API 可靠性工程

本实现基于当前项目源码接入，保留原有六个公开接口及 `LLMConfig`、`LLMResult`、`StructuredResult`。没有调用真实 DeepSeek API。原有三个测试文件内容未修改。模型仍为 `deepseek-flash`，服务地址仍为 `https://api.deepseek.com`。

## 1. 文件与职责

| 文件 | 变更 | 职责 |
| --- | --- | --- |
| `llm_client/client.py` | 修改 | 六个原有接口接入可靠性；同步/异步发送；流生命周期；网络与业务解析分离 |
| `llm_client/retry.py` | 新增 | `RetryPolicy` 配置、`RetryExecutor.execute/aexecute`、异常分类、请求上下文、JSON 日志 |
| `llm_client/rate_limiter.py` | 新增 | `RequestLimiter` 令牌桶和共享 Semaphore；`Lease` 管理许可 |
| `llm_client/_sync_io.py` | 新增 | `SyncIO` 在专用线程中执行阻塞 I/O，有界等待；超时后的延迟清理 |
| `examples/tool_calling_demo.py` | 修改 | 单轮模型调用改用 `acreate_completion`；工具执行留在重试单元之外 |
| `examples/streaming_tool_call_demo.py` | 修改 | 用 `amanaged_stream` 管理真实客户端的流；参数聚合和完成检查协议保留 |
| `examples/reliability_demo.py` | 新增 | 默认 Mock；显式 `--live` 才允许一次真实请求 |
| `tests/conftest.py` | 新增 | 可控 clock/sleep、合成响应、Fake SDK/Stream |
| `tests/test_retry.py` | 新增 | 分类、最大次数、Full Jitter、Retry-After、Deadline、取消、日志 |
| `tests/test_rate_limiter.py` | 新增 | 突发与补充、并发上限、线程/任务共享、取消、许可释放 |
| `tests/test_reliability.py` | 新增 | SDK 接入、重试同样限流、网络/业务隔离、同步超时、Demo 安全开关 |
| `tests/test_streaming_reliability.py` | 新增 | 建流重试、消费不重放、关闭和取消、整次流式 Timeout、工具执行边界 |
| `requirements.txt` | 新增 | 引用上级依赖，并声明本项目使用的 `openai` 和 `httpx` |
| `RELIABILITY.md` | 新增 | 本报告、运行方法与工程边界 |

`create_completion/acreate_completion` 是新增的非流式低层入口，保留完整 SDK 响应，供 Tool Calling Demo 使用；不执行工具。传入 `stream=True` 会拒绝，避免返回一个已经失去并发保护的裸流。低层流应使用 `managed_stream/amanaged_stream`，并始终放在 `with/async with` 中。

## 2. 配置和异常策略

默认值：`max_attempts=3`（包含首次）、`base_delay=0.5`、`max_delay=4`、`total_timeout=20`、`attempt_timeout=8`，单位均为秒。

第 n 次失败后的 Full Jitter 为：

```text
cap = min(max_delay, base_delay * 2 ** (n - 1))
jitter = random() * cap
wait = max(jitter, valid_retry_after_seconds)
```

仅支持有限、非负的秒数形式 Retry-After，包括小数；不实现 HTTP 日期形式。无效、负数、NaN、无穷及日期形式回退到 Jitter。如果等待时间达到或超过剩余预算，立刻抛出 `DeadlineExceeded`，以原始异常为 cause，不缩短服务器指定等待后提前重发。

- 408、429、500–599：在次数和 Deadline 允许时有限重试。
- 400、401、402、409、422 等其他状态：不原样自动重试。409 需要业务语义，本实现没有通用安全判断，因此保守终止。
- 连接错误、SDK API 超时及已结束的异步尝试超时：默认不重试。只有构造客户端时显式 `safe_to_replay=True`，才允许重发这类纯模型操作。
- 同步 I/O 仍在运行的超时：即使上述选项开启也不重试，以免制造重叠请求。
- 结构化解析在传输重试单元外执行。Pydantic 校验失败、业务异常，甚至自定义校验器的 `TimeoutError` 都不会重新发送请求。
- SDK 两个客户端均设置 `max_retries=0`。自动化测试还通过真实 SDK + `httpx.MockTransport` 验证：连续 503 正好发送 3 次。

所有预算使用 monotonic clock。排队、速率等待、退避均计入总 Deadline。获取许可之后开始单次尝试计时；SDK Timeout 不超过单次剩余预算、总剩余预算及旧 `LLMConfig.timeout`。Streaming 的单次 8 秒预算覆盖建流和整个消费过程，Chunk 到达不会重新计时。资源关闭属于清理阶段，见第 8 节。

`RequestContext.attempts` 表示从 1 开始的尝试轮次，包含该轮 admission；若在排队阶段截止，该轮可能尚未实际发送。失败历史记录分类、状态码及原始异常对象。最终异常附带 `exc.llm_context`；Deadline 转换保留 cause。没有失败后静默返回 None 的路径。

## 3. HTTP 503 后成功的完整调用链

以 `complete(messages)` 为例：

1. `_params` 保留模型、temperature、max_tokens 和 DeepSeek `thinking=disabled` 参数。
2. `_request` 创建带本地请求 ID 和总截止时间的上下文，记录 `request_started`。
3. `RetryExecutor.execute` 开始第 1 轮；`_send` 等待 `RequestLimiter.acquire`。
4. 令牌和 Semaphore 同时可用时才原子获取二者。`begin_attempt` 开始本轮 I/O 计时，`SyncIO` 在线程内执行 SDK `chat.completions.create`。
5. SDK 抛出 HTTP 503；`_send` 清理本次 I/O 并释放许可，再把原异常交回重试层。
6. 记录 `attempt_failed`；计算 Full Jitter/Retry-After 并检查剩余预算；记录 `retry_scheduled` 后等待。此时没有持有并发许可。
7. 第 2 轮重新通过同一个限流器，因此重试也消耗令牌并受并发上限约束。
8. 获得响应后释放许可，退出网络重试单元；`parse_response` 保留 content、finish_reason、三项 Token 统计和 tool_calls，返回原有 `LLMResult`，记录 `request_succeeded`。

异步使用相同策略和同一份配额，通过 `aexecute → _asend → aacquire → AsyncOpenAI` 调用。等待使用 `asyncio.sleep`；实际请求及流消费使用 `asyncio.timeout`。

## 4. 配额获取和释放位置

实验值为平均 2 请求/秒、桶容量 2、最大并发 3。这些是本地实验配置，不代表 DeepSeek 官方 RPM。

- `_try_acquire` 在短暂的 `threading.Lock` 内补充令牌，再用 `threading.BoundedSemaphore.acquire(blocking=False)` 检查许可；同时成功才扣令牌。等待阶段不持有 Semaphore。
- 同步 `acquire` 用阻塞 sleep 等待；异步 `aacquire` 用协作 sleep 轮询，不阻塞事件循环，不在线程池中遗留等待者。
- 默认客户端共享模块级 `DEFAULT_LIMITER`。同步线程、异步任务以及多个默认客户端共享同一桶和 Semaphore，跨事件循环也不依赖 asyncio 原语的 loop 绑定。
- 显式注入独立 `RequestLimiter` 会隔离配额；注入同一个对象则继续共享。clock、sleep 与 limiter 可注入，测试使用同一时钟域。
- 非流式请求收到响应/抛出异常后释放许可；业务解析在许可释放后进行。
- Streaming 建流后继续持有许可，直到正常关闭、异常关闭或取消后的关闭完成。
- 同步等待超时但底层请求仍在运行时，许可转由后台工作线程持有；线程退出 I/O、关闭迟到的流后才释放。调用方不会在该时段重试。
- 成功 admission 计费一个令牌，即使随后请求失败；等待和取消不预留未来令牌。已经发送的失败请求不退回令牌。

这是允许突发的 Token Bucket，不是严格滑动窗口限速。其保证限于单进程；多进程或多机器需要 Redis 等共享协调机制。继承自 fork 的独立内存也不构成跨进程配额共享。异步采用短轮询，未提供严格 FIFO 公平性。

## 5. Streaming 异常控制流

`stream/astream` 保留回调消费接口和 `LLMResult` 返回值；原有未支持的流式 tool_calls 仍明确报错，不会丢弃工具参数。

只有 SDK 返回流对象之前的建流操作位于重试单元中。一旦取得流，消费、回调和关闭均在重试单元之外：

```text
建流成功 → 持有许可 → 逐 Chunk 读取/回调
  正常结束 → 校验 finish_reason → 关闭流 → 释放许可 → 返回结果
  消费/回调异常 → 关闭流 → stream_interrupted/request_failed → 原异常传播
  任务取消 → 等待受保护的关闭 → 释放许可 → CancelledError 传播
```

即使尚未收到第一个 Chunk，消费失败也不自动重放。异常上下文保留已观察 Chunk 数和部分文本，普通日志仅记录计数/布尔状态。部分文本不会写入可靠性日志。

同步回调可抛出 `StopStreaming` 显式提前结束；异步还可取消任务。需要逐 Chunk 自行消费时使用 `with client.managed_stream(...)` 或 `async with client.amanaged_stream(...)`，提前 break 后退出 scope 即关闭流。主动 break 记录 `closed_early`，不误记为完整成功。

关闭失败不覆盖原始消费异常，异常 note 保留关闭错误类型；关闭期间的 CancelledError 不被压制。异步关闭使用 shield，连续取消也不会在关闭尚未完成时提前释放许可。

## 6. 工具执行为何不会因重试重复

没有把整个 Agent Loop 或 `run_one_tool_call` 放进重试单元。流式 Demo 仍按 index 聚合 id/name/arguments，读完整条流并确认 `finish_reason="tool_calls"`、工具元数据及参数完整后，才返回工具调用给外层 executor。

中断、缺失 finish_reason、length 截断、工具信息冲突都会终止当前轮。后续一轮模型调用发生重试时，重发的只是含既有工具结果的模型请求，不重新执行上一轮工具。测试实际验证：先成功执行 multiply/add，再令下一轮连续 503，总发送次数为 1+3，两个工具各只执行一次。

这不提供跨进程崩溃恢复、跨独立模型轮次的业务幂等保证。对真实有副作用的工具，仍需要持久化调用记录、幂等键及业务去重。本地示例的完成集合也不是持久化幂等机制。

## 7. 日志与使用

logger 名为 `llm_client.reliability`。JSON 事件包含 request_started、attempt_failed、retry_scheduled、request_succeeded、request_failed、stream_interrupted、deadline_exceeded；含请求 ID、模型、尝试轮次、错误分类、HTTP 状态、等待、总耗时、剩余预算和最终状态。

库不配置 root logger；调用方自行开启 INFO。日志不序列化 exception、prompt、认证 Header、API Key 或响应正文。异常对象和部分输出仍可通过本地异常上下文供调用方诊断，不应把该对象整体写入日志。

```python
from llm_client.client import LLMConfig, UnifiedLLMClient
from llm_client.retry import RetryPolicy

llm = UnifiedLLMClient(api_key, LLMConfig(), retry_policy=RetryPolicy())
try:
    result = llm.complete([{"role": "user", "content": "你好"}])
finally:
    llm.close()
# 使用了异步 SDK 时，也需要 await llm.aclose()。
```

从 `agent/agent_week03` 运行：

```bash
conda activate agent
python -m examples.reliability_demo           # 默认 Mock，不读 .env，不访问网络
python -m examples.reliability_demo --mock
python -m examples.reliability_demo --live    # 显式开启；最多一次请求，max_tokens=16
```

`--live` 将 max_attempts 设为 1，保留 SDK max_retries=0。真实调用失败时也不会为演示而反复请求。本次没有执行真实模式。

## 8. 当前边界与风险

- Python 无法安全强杀正在执行同步 I/O 的线程。调用方会在预算耗尽时停止等待，但底层请求可能仍运行；此时不重发、不提前释放许可，后台完成后清理。若自定义传输永久不返回，对应许可会一直占用；这比错误地扩大实际并发更保守。
- 总 Deadline 和单次 Timeout 约束发送、排队、退避和流消费。清理优先保证资源正确关闭：同步 close 有单独的 attempt_timeout 有界等待，超时后转后台清理；异步 shield 等待关闭。异常/取消返回可能包含额外清理时间，底层 close 若永久卡住需要外部运维处理。
- 同步 Python 回调和 Pydantic 业务代码无法被强制中断；会在执行返回后检查 Deadline。异步回调需要正常让出事件循环。不要在这些回调中执行无界阻塞业务。
- 网络不确定性下重发模型请求可能产生额外 Token 计费；safe_to_replay=True 由调用方明确选择。本实现不声称网络请求具备 exactly-once 语义。
- 不支持 HTTP 日期 Retry-After、分布式配额及流消费自动续传。这里是有意采用的保守边界。
- 直接访问 `sync_client/async_client` 的 SDK 调用仍会绕过应用层可靠性。两个 Tool Calling Demo 已迁移至可靠性入口；流式 Demo 对原有 SDK 形状 Fake 的兼容支路仅供离线注入，不能当成生产限流入口。
- 真实 DeepSeek 网络行为、服务端限额和线上性能未验证；全部故障注入均为 Mock/Fake。

## 9. 实际验证记录

环境：conda `agent`，Python 3.11.18、openai 3.45.0、httpx 0.28.1、pydantic 2.14.2、pytest 9.2.0。没有新增第三方运行库。

测试工作目录：`/home/sdz/project/study/agent/agent_week03`。使用解释器：`/home/sdz/miniconda3/envs/agent/bin/python`。

```bash
python -m pytest -q tests/test_retry.py tests/test_rate_limiter.py tests/test_reliability.py tests/test_streaming_reliability.py
python -m pytest -q tests/test_streaming_client.py tests/test_streaming_tool_boundary.py tests/test_structured_output.py
python -m pytest -q tests
python -m examples.reliability_demo --mock
python -m compileall -q llm_client examples tests
```

最终实际结果（2026-11-05）：

| 检查 | 实际结果 |
| --- | --- |
| 新增四个可靠性测试文件 | **86 passed in 0.72s** |
| 原有三个第三周测试文件 | **34 passed in 7.02s** |
| 第三周合并全量测试 | **120 passed in 7.45s** |
| `examples.reliability_demo --mock` | 退出码 0 |
| `compileall -q llm_client examples tests` | 退出码 0 |

Mock Demo 实测：503 后第 2 次成功，401 只发送 1 次，令牌桶发送时刻为 `[0, 0, 0.5, 1.0, 1.5]`；Retry-After 超出预算时只尝试 1 次；Streaming 中断后保留 partial、关闭流且活跃许可为 0。默认模式不触网和显式 live 最多一次发送也有自动化测试，live 测试使用 Fake Client。

测试运行中原有 asyncio.to_thread 测试在受限沙箱内发生唤醒挂起，因而最终测试使用沙箱外执行；测试代码及 SDK MockTransport 均未访问真实 API。

另外对初始源码快照做 AST 核对：六个原有方法参数与返回注解完全一致，三个配置/结果 dataclass 完全一致；三个原有测试文件内容完全一致。构造函数仅增加可选 keyword-only 配置，原有调用方式保持兼容。
