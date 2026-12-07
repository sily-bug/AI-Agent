
from dataclasses import dataclass
from typing import Any
import inspect
import asyncio
import sys
from contextlib import contextmanager, asynccontextmanager

from .retry import RetryPolicy, RetryExecutor, DeadlineExceeded, AttemptTimeout
from .rate_limiter import RequestLimiter, DEFAULT_LIMITER
from ._sync_io import SyncIO
from collections.abc import Awaitable, Callable
from openai import OpenAI, AsyncOpenAI
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessageParam,
)
import json
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

@dataclass(frozen=True)
class LLMConfig:
    model: str = "deepseek-flash"
    base_url: str = "https://api.deepseek.com"
    timeout: float = 30.0
    max_tokens: int = 120
    temperature: float = 0.2


@dataclass
class LLMResult:
    content: str | None
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    tool_calls: list[dict[str, Any]]


def parse_response(response: ChatCompletion) -> LLMResult:
    if not response.choices:
        raise ValueError("模型未返回任何 choice")

    choice = response.choices[0]
    message = choice.message
    usage = response.usage

    return LLMResult(
        content=message.content,
        finish_reason=choice.finish_reason,
        prompt_tokens=usage.prompt_tokens if usage else None,
        completion_tokens=usage.completion_tokens if usage else None,
        total_tokens=usage.total_tokens if usage else None,
        tool_calls=[
            call.model_dump()
            for call in (message.tool_calls or [])
        ],
    )


TModel = TypeVar("TModel", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """模型输出无法作为有效业务结构使用。"""


@dataclass(frozen=True)
class StructuredResult(Generic[TModel]):
    data: TModel
    raw_content: str
    finish_reason: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None


def build_structured_messages(messages, response_model):
    schema = response_model.model_json_schema()

    instruction = (
        "请严格按照以下数据模型输出一个 JSON 对象。"
        "只输出 JSON，不要添加 Markdown 代码块或解释文字。"
        "确保所有字段、嵌套结构与取值约束符合要求。\n"
        "数据模型的 JSON Schema：\n"
        + json.dumps(schema, ensure_ascii=False)
    )

    return [
        {
            "role": "system",
            "content": instruction
        },
        *messages,
    ]


def parse_structured_response(response, response_model):
    if not response.choices:
        raise StructuredOutputError(
            "模型响应没有任何 Choice"
        )

    choice = response.choices[0]

    if choice.finish_reason != "stop":
        raise StructuredOutputError(
            "模型未正常完成结构化输出："
            f"{choice.finish_reason}"
        )

    content = choice.message.content

    if not isinstance(content, str) or not content.strip():
        raise StructuredOutputError(
            "模型返回了空的 JSON 内容"
        )

    try:
        data = response_model.model_validate_json(content)

    except ValidationError as exc:
        raise StructuredOutputError(
            f"{response_model.__name__} 数据校验失败"
        ) from exc

    usage = response.usage

    return StructuredResult(
        data=data,
        raw_content=content,
        finish_reason=choice.finish_reason,
        prompt_tokens=(
            usage.prompt_tokens if usage is not None else None
        ),
        completion_tokens=(
            usage.completion_tokens if usage is not None else None
        ),
        total_tokens=(
            usage.total_tokens if usage is not None else None
        ),
    )

class StopStreaming(RuntimeError):
    """A token callback may raise this to close early; partial text is in llm_context."""


class UnifiedLLMClient:
    def __init__(self, api_key: str, config: LLMConfig, *,
                 retry_policy: RetryPolicy | None = None,
                 limiter: RequestLimiter | None = None,
                 safe_to_replay: bool = False):
        self.config = config
        self.retry = RetryExecutor(retry_policy)
        self.limiter = limiter if limiter is not None else DEFAULT_LIMITER
        # Connection errors/timeouts are ambiguous. Explicit opt-in for pure inference.
        # This never authorizes replaying external tools or an agent loop.
        self.safe_to_replay = safe_to_replay
        self.sync_client = OpenAI(
            api_key=api_key, base_url=config.base_url,
            timeout=config.timeout, max_retries=0,
        )
        self.async_client = AsyncOpenAI(
            api_key=api_key, base_url=config.base_url,
            timeout=config.timeout, max_retries=0,
        )

    def _reliability(self):
        # Existing offline clients use __new__ to inject only SDK/config objects.
        # Lazy defaults also keep that established testing interface compatible.
        if not hasattr(self, "retry"):
            self.retry = RetryExecutor()
        if not hasattr(self, "limiter"):
            self.limiter = DEFAULT_LIMITER
        return self.retry

    def _params(self, messages, **extra):
        params = dict(model=self.config.model, messages=messages,
                      temperature=self.config.temperature,
                      max_tokens=self.config.max_tokens,
                      extra_body={"thinking": {"type": "disabled"}})
        params.update(extra)
        return params

    def _timeout(self, context):
        # Preserve the older config.timeout as an additional transport cap.
        return min(context.timeout(), getattr(self.config, "timeout", 30.0))

    def _send(self, context, params):
        lease = self.limiter.acquire(context.deadline)
        try:
            context.begin_attempt()
            io = SyncIO(lease, context)
        except BaseException:
            lease.release()
            raise
        try:
            def create():
                response = self.sync_client.chat.completions.create(
                    **params, timeout=self._timeout(context))
                if params.get("stream"):
                    io.response = response  # Late-arriving streams must also close.
                return response
            response = io.call(create, context)
            context.timeout()
            return response, io
        except BaseException as exc:
            try:
                if io.response is not None and not io.abandoned:
                    io.call(io.response.close, context, cleanup=True)
            except asyncio.CancelledError:
                raise
            except BaseException as cleanup_error:
                exc.add_note(f"Stream close failed: {type(cleanup_error).__name__}")
            finally:
                io.release()  # In-flight workers retain ownership until late cleanup.
            raise

    async def _asend(self, context, params):
        lease = await self.limiter.aacquire(context.deadline)
        response = None
        try:
            context.begin_attempt()
            scope = asyncio.timeout(self._timeout(context))
            try:
                async with scope:
                    response = await self.async_client.chat.completions.create(
                        **params, timeout=self._timeout(context))
            except TimeoutError as exc:
                if scope.expired():
                    raise AttemptTimeout("LLM attempt timeout") from exc
                raise
            context.timeout()
            return response, lease
        except BaseException as exc:
            try:
                if response is not None and params.get("stream"):
                    await self._close_async_stream(response)
            except asyncio.CancelledError:
                raise
            except BaseException as cleanup_error:
                exc.add_note(f"Stream close failed: {type(cleanup_error).__name__}")
            finally:
                lease.release()
            raise

    @staticmethod
    async def _close_async_stream(response):
        # Shield the close itself. Even repeated cancellation cannot release a
        # permit while the close coroutine is still using the connection.
        task = asyncio.create_task(response.close())
        cancelled = None
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as exc:
                cancelled = exc
            except BaseException as cleanup_error:
                if cancelled is not None:
                    cancelled.add_note(f"Stream close failed: {type(cleanup_error).__name__}")
                    raise cancelled from cleanup_error
                raise
        task.result()
        if cancelled is not None:
            raise cancelled

    @staticmethod
    def _parse_result(retry, context, response, parser):
        # Parsing is OUTSIDE the transport retry unit. Even a custom Pydantic
        # validator raising TimeoutError cannot accidentally trigger a new send.
        try:
            result = parser(response)
            context.check()
        except BaseException as exc:
            category = None if isinstance(exc, (DeadlineExceeded, asyncio.CancelledError)) else "business"
            retry._terminal(context, exc, category_override=category)
            raise
        context.emit("request_succeeded", status="succeeded")
        return result

    def _request(self, params, parser):
        retry = self._reliability()
        context = retry.context(params.get("model", self.config.model))
        def operation(context):
            response, lease = self._send(context, params)
            lease.release()
            return response
        response = retry.execute(operation, context=context,
                                 safe_to_replay=getattr(self, "safe_to_replay", False), finalize=False)
        return self._parse_result(retry, context, response, parser)

    async def _arequest(self, params, parser):
        retry = self._reliability()
        context = retry.context(params.get("model", self.config.model))
        async def operation(context):
            response, lease = await self._asend(context, params)
            lease.release()
            return response
        response = await retry.aexecute(operation, context=context,
                                        safe_to_replay=getattr(self, "safe_to_replay", False), finalize=False)
        return self._parse_result(retry, context, response, parser)

    def create_completion(self, messages, **options) -> ChatCompletion:
        """Advanced non-streaming SDK response, e.g. Tool Calling; never executes tools."""
        if options.get("stream"):
            raise ValueError("Use managed_stream for streaming responses")
        return self._request(self._params(messages, **options), lambda response: response)

    async def acreate_completion(self, messages, **options) -> ChatCompletion:
        if options.get("stream"):
            raise ValueError("Use amanaged_stream for streaming responses")
        return await self._arequest(self._params(messages, **options), lambda response: response)

    def complete(self, messages: list[ChatCompletionMessageParam]) -> LLMResult:
        return self._request(self._params(messages), parse_response)

    async def acomplete(self, messages: list[ChatCompletionMessageParam]) -> LLMResult:
        return await self._arequest(self._params(messages), parse_response)

    def close(self) -> None:
        self.sync_client.close()

    async def aclose(self) -> None:
        await self.async_client.close()

    @staticmethod
    def _observe(context, chunk):
        context.emitted_chunks += 1
        if chunk.choices:
            context.partial_content += chunk.choices[0].delta.content or ""

    def _chunks(self, response, context, io):
        iterator = iter(response)
        while True:
            context.check()
            try:
                chunk = io.call(lambda: next(iterator), context)
            except StopIteration:
                context.stream_completed = True
                return
            context.timeout()
            self._observe(context, chunk)
            yield chunk

    async def _achunks(self, response, context):
        iterator = aiter(response)
        while True:
            context.check()
            scope = asyncio.timeout(self._timeout(context))
            try:
                async with scope:
                    chunk = await anext(iterator)
            except StopAsyncIteration:
                context.stream_completed = True
                return
            except TimeoutError as exc:
                if scope.expired():
                    raise AttemptTimeout("Stream read timeout") from exc
                raise
            context.timeout()
            self._observe(context, chunk)
            yield chunk

    @contextmanager
    def managed_stream(self, **params):
        """Low-level stream scope for demos; exiting the with closes even after break.

        Only establishment retries. Consumption/callback/close errors propagate
        unchanged, with request context and partial text attached.
        """
        retry = self._reliability()
        context = retry.context(params.get("model", self.config.model))
        response, lease = retry.execute(
            lambda ctx: self._send(ctx, params), context=context,
            safe_to_replay=getattr(self, "safe_to_replay", False), finalize=False)
        try:
            try:
                yield self._chunks(response, context, lease)
                context.timeout()
            finally:
                primary = sys.exception()
                try:
                    if not lease.abandoned:
                        lease.call(response.close, context, cleanup=True)
                except asyncio.CancelledError:
                    raise
                except BaseException as cleanup_error:
                    if primary is None:
                        raise
                    primary.add_note(f"Stream close failed: {type(cleanup_error).__name__}")
        except BaseException as exc:
            context.annotate(exc)
            context.emit("stream_interrupted", error=exc, status="interrupted",
                         emitted_chunks=context.emitted_chunks,
                         has_partial_output=bool(context.emitted_chunks))
            retry._terminal(context, exc)
            raise
        else:
            if context.stream_completed:
                context.emit("request_succeeded", status="succeeded")
            else:
                context.emit("stream_interrupted", status="closed_early",
                             emitted_chunks=context.emitted_chunks,
                             has_partial_output=bool(context.emitted_chunks))
        finally:
            lease.release()

    @asynccontextmanager
    async def amanaged_stream(self, **params):
        """Async counterpart. Cancel task to stop a callback-based astream early."""
        retry = self._reliability()
        context = retry.context(params.get("model", self.config.model))
        response, lease = await retry.aexecute(
            lambda ctx: self._asend(ctx, params), context=context,
            safe_to_replay=getattr(self, "safe_to_replay", False), finalize=False)
        try:
            try:
                scope = asyncio.timeout(context.timeout())
                try:
                    async with scope:
                        yield self._achunks(response, context)
                        context.timeout()
                except TimeoutError as exc:
                    if scope.expired():
                        if context.remaining() <= 0:
                            raise DeadlineExceeded("Streaming deadline exceeded") from exc
                        raise AttemptTimeout("Streaming attempt timeout") from exc
                    raise
            finally:
                primary = sys.exception()
                try:
                    await self._close_async_stream(response)
                except asyncio.CancelledError:
                    raise
                except BaseException as cleanup_error:
                    if primary is None:
                        raise
                    primary.add_note(f"Stream close failed: {type(cleanup_error).__name__}")
        except BaseException as exc:
            context.annotate(exc)
            context.emit("stream_interrupted", error=exc, status="interrupted",
                         emitted_chunks=context.emitted_chunks,
                         has_partial_output=bool(context.emitted_chunks))
            retry._terminal(context, exc)
            raise
        else:
            if context.stream_completed:
                context.emit("request_succeeded", status="succeeded")
            else:
                context.emit("stream_interrupted", status="closed_early",
                             emitted_chunks=context.emitted_chunks,
                             has_partial_output=bool(context.emitted_chunks))
        finally:
            lease.release()

    @staticmethod
    def _stream_result(parts, finish_reason, usage):
        if finish_reason is None:
            raise RuntimeError("流结束，但没有收到停止原因")
        if finish_reason == "tool_calls":
            raise NotImplementedError("当前版本暂不支持流式工具调用")
        return LLMResult(
            content="".join(parts), finish_reason=finish_reason,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
            total_tokens=usage.total_tokens if usage else None, tool_calls=[])

    def stream(self, messages: list[ChatCompletionMessageParam],
               on_token: Callable[[str], None] | None = None) -> LLMResult:
        parts, finish_reason, usage = [], None, None
        with self.managed_stream(**self._params(
            messages, stream=True, stream_options={"include_usage": True})) as chunks:
            for chunk in chunks:
                if chunk.usage is not None:
                    usage = chunk.usage
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.delta.tool_calls:
                    raise NotImplementedError("当前版本暂不支持流式工具调用")
                content = choice.delta.content
                if content:
                    parts.append(content)
                    if on_token is not None:
                        on_token(content)
                if choice.finish_reason is not None:
                    finish_reason = choice.finish_reason
            return self._stream_result(parts, finish_reason, usage)

    async def astream(self, messages: list[ChatCompletionMessageParam],
                      on_token: Callable[[str], None | Awaitable[None]] | None = None) -> LLMResult:
        parts, finish_reason, usage = [], None, None
        async with self.amanaged_stream(**self._params(
            messages, stream=True, stream_options={"include_usage": True})) as chunks:
            async for chunk in chunks:
                if chunk.usage is not None:
                    usage = chunk.usage
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.delta.tool_calls:
                    raise NotImplementedError("当前版本暂不支持流式工具调用")
                content = choice.delta.content
                if content:
                    parts.append(content)
                    if on_token is not None:
                        callback_result = on_token(content)
                        if inspect.isawaitable(callback_result):
                            await callback_result
                if choice.finish_reason is not None:
                    finish_reason = choice.finish_reason
            return self._stream_result(parts, finish_reason, usage)

    def complete_structured(self, messages, response_model: type[TModel]) -> StructuredResult[TModel]:
        return self._request(
            self._params(build_structured_messages(messages, response_model),
                         response_format={"type": "json_object"}),
            lambda response: parse_structured_response(response, response_model))

    async def acomplete_structured(self, messages, response_model: type[TModel]) -> StructuredResult[TModel]:
        return await self._arequest(
            self._params(build_structured_messages(messages, response_model),
                         response_format={"type": "json_object"}),
            lambda response: parse_structured_response(response, response_model))
