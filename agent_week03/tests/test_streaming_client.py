"""Week03 Day03 streaming-client one-off verification.

Run from the project root:
    python -m pytest -q tests/test_streaming_client.py

No API key or network access is needed; SDK streams are replaced with fakes.
"""

import asyncio
from types import SimpleNamespace as NS

import pytest

from llm_client.client import LLMConfig, UnifiedLLMClient


def chunk(text=None, finish=None, usage=None, tool_calls=None, choices=True):
    if usage is not None:
        usage = NS(
            prompt_tokens=usage[0],
            completion_tokens=usage[1],
            total_tokens=usage[2],
        )
    return NS(
        usage=usage,
        choices=[NS(delta=NS(content=text, tool_calls=tool_calls), finish_reason=finish)]
        if choices else [],
    )


class SyncStream:
    def __init__(self, items):
        self.items = items
        self.closed = False

    def __iter__(self):
        for item in self.items:
            if isinstance(item, BaseException):
                raise item
            yield item

    def close(self):
        self.closed = True


class AsyncStream:
    def __init__(self, items):
        self.items = items
        self.closed = False

    async def __aiter__(self):
        for item in self.items:
            await asyncio.sleep(0)
            if isinstance(item, BaseException):
                raise item
            yield item

    async def close(self):
        self.closed = True


def fake_llm(sync_create=None, async_create=None):
    """Construct the existing client without real SDK networking."""
    llm = UnifiedLLMClient.__new__(UnifiedLLMClient)
    llm.config = LLMConfig()
    llm.sync_client = NS(chat=NS(completions=NS(create=sync_create)))
    llm.async_client = NS(chat=NS(completions=NS(create=async_create)))
    return llm


def test_sync_stream_aggregates_callback_usage_and_closes():
    stream = SyncStream([
        chunk(),
        chunk("Py"),
        chunk("thon"),
        chunk(finish="stop", usage=(4, 2, 6)),
    ])
    params = []
    llm = fake_llm(sync_create=lambda **kw: (params.append(kw), stream)[1])
    seen = []
    result = llm.stream([{"role": "user", "content": "test"}], on_token=seen.append)
    assert result.content == "Python"
    assert seen == ["Py", "thon"]
    assert (result.prompt_tokens, result.completion_tokens, result.total_tokens) == (4, 2, 6)
    assert result.finish_reason == "stop" and result.tool_calls == []
    assert params[0]["stream"] is True
    assert params[0]["stream_options"] == {"include_usage": True}
    assert stream.closed


def test_sync_usage_only_chunk_is_not_lost():
    stream = SyncStream([
        chunk("ok", finish="stop"),
        chunk(usage=(2, 1, 3), choices=False),
    ])
    result = fake_llm(sync_create=lambda **kw: stream).stream([])
    assert result.content == "ok" and result.total_tokens == 3 and stream.closed


def test_sync_length_retained_and_missing_usage_is_none():
    stream = SyncStream([chunk("partial", finish="length")])
    result = fake_llm(sync_create=lambda **kw: stream).stream([])
    assert result.finish_reason == "length"
    assert result.content == "partial"
    assert result.total_tokens is None and stream.closed


def test_sync_missing_finish_reason_raises_and_closes():
    stream = SyncStream([chunk("partial")])
    with pytest.raises(RuntimeError, match="停止原因"):
        fake_llm(sync_create=lambda **kw: stream).stream([])
    assert stream.closed


def test_sync_read_error_propagates_and_closes():
    stream = SyncStream([chunk("partial"), RuntimeError("network lost")])
    with pytest.raises(RuntimeError, match="network lost"):
        fake_llm(sync_create=lambda **kw: stream).stream([])
    assert stream.closed


def test_sync_callback_error_propagates_and_closes():
    stream = SyncStream([chunk("hello")])
    def fail_callback(_text):
        raise ValueError("callback failed")
    with pytest.raises(ValueError, match="callback failed"):
        fake_llm(sync_create=lambda **kw: stream).stream([], on_token=fail_callback)
    assert stream.closed


def test_sync_tool_calls_are_not_silently_discarded():
    stream = SyncStream([chunk(tool_calls=[NS(id="call_1")])])
    with pytest.raises(NotImplementedError, match="工具调用"):
        fake_llm(sync_create=lambda **kw: stream).stream([])
    assert stream.closed


def test_async_stream_awaits_callback_aggregates_usage_and_closes():
    stream = AsyncStream([
        chunk("Py"), chunk("thon"),
        chunk(finish="stop", usage=(4, 2, 6)),
    ])
    async def create(**_kw):
        return stream
    llm = fake_llm(async_create=create)
    seen = []
    async def callback(text):
        await asyncio.sleep(0)
        seen.append(text)
    result = asyncio.run(llm.astream([], on_token=callback))
    assert result.content == "Python" and seen == ["Py", "thon"]
    assert result.finish_reason == "stop" and result.total_tokens == 6
    assert stream.closed


def test_async_concurrent_streams_keep_results_separate():
    streams = {
        "A": AsyncStream([chunk("A1"), chunk("A2", finish="stop")]),
        "B": AsyncStream([chunk("B1"), chunk("B2", finish="stop")]),
    }
    async def create(**kwargs):
        return streams[kwargs["messages"][0]["content"]]
    llm = fake_llm(async_create=create)
    seen_a, seen_b = [], []
    async def run():
        return await asyncio.gather(
            llm.astream([{"role": "user", "content": "A"}], on_token=seen_a.append),
            llm.astream([{"role": "user", "content": "B"}], on_token=seen_b.append),
        )
    result_a, result_b = asyncio.run(run())
    assert result_a.content == "A1A2" and seen_a == ["A1", "A2"]
    assert result_b.content == "B1B2" and seen_b == ["B1", "B2"]
    assert all(s.closed for s in streams.values())


def test_async_read_error_propagates_and_closes():
    stream = AsyncStream([chunk("partial"), RuntimeError("async connection lost")])
    async def create(**_kw):
        return stream
    with pytest.raises(RuntimeError, match="async connection lost"):
        asyncio.run(fake_llm(async_create=create).astream([]))
    assert stream.closed


def test_async_callback_error_propagates_and_closes():
    stream = AsyncStream([chunk("part")])
    async def create(**_kw):
        return stream
    async def fail_callback(_text):
        raise ValueError("async callback failed")
    with pytest.raises(ValueError, match="async callback failed"):
        asyncio.run(fake_llm(async_create=create).astream([], on_token=fail_callback))
    assert stream.closed


def test_async_cancel_during_stream_closes_connection():
    class HangingAsyncStream:
        def __init__(self):
            self.entered = asyncio.Event()
            self.closed = False

        async def __aiter__(self):
            self.entered.set()
            await asyncio.Event().wait()
            yield chunk("unreachable")

        async def close(self):
            self.closed = True

    stream = HangingAsyncStream()
    async def create(**_kw):
        return stream
    llm = fake_llm(async_create=create)

    async def run():
        task = asyncio.create_task(llm.astream([]))
        await stream.entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert stream.closed
