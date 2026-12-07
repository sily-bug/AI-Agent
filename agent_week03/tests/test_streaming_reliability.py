import asyncio
import json
import threading
import time

import pytest

from conftest import AsyncStream, SyncStream, chunk, status_error
from llm_client.client import LLMResult, StopStreaming
from llm_client.rate_limiter import RequestLimiter
from llm_client.retry import DeadlineExceeded, RetryPolicy


@pytest.mark.parametrize("asynchronous", [False, True])
def test_stream_establishment_can_retry(make_client, asynchronous):
    calls = []
    stream = AsyncStream([chunk("ok", "stop")]) if asynchronous else SyncStream([chunk("ok", "stop")])
    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise status_error(503)
        assert client.limiter.active == 1
        return stream
    async def acreate(**kwargs):
        return create(**kwargs)
    client = make_client(sync=create, async_create=acreate)
    result = asyncio.run(client.astream([])) if asynchronous else client.stream([])
    assert isinstance(result, LLMResult) and result.content == "ok"
    assert len(calls) == 2 and stream.close_count == 1 and client.limiter.active == 0


@pytest.mark.parametrize("asynchronous", [False, True])
def test_partial_output_never_replayed_and_original_error_preserved(make_client, asynchronous, caplog):
    caplog.set_level("INFO", logger="llm_client.reliability")
    error = status_error(503)
    stream = (AsyncStream if asynchronous else SyncStream)([chunk("partial"), error])
    calls, seen = [], []
    def create(**kwargs):
        calls.append(kwargs)
        return stream
    async def acreate(**kwargs):
        return create(**kwargs)
    client = make_client(sync=create, async_create=acreate, safe=True)
    with pytest.raises(type(error)) as caught:
        if asynchronous:
            asyncio.run(client.astream([], on_token=seen.append))
        else:
            client.stream([], on_token=seen.append)
    assert caught.value is error
    assert seen == ["partial"] and len(calls) == 1
    assert error.llm_context.partial_content == "partial"
    assert error.llm_context.emitted_chunks == 1
    assert stream.close_count == 1 and client.limiter.active == 0
    records = [json.loads(r.message) for r in caplog.records]
    assert "stream_interrupted" in [r["event"] for r in records]
    assert "request_succeeded" not in [r["event"] for r in records]
    assert "partial" not in caplog.text.replace("has_partial_output", "")


@pytest.mark.parametrize("asynchronous", [False, True])
def test_no_chunks_still_does_not_retry_consumption_error(make_client, asynchronous):
    stream = (AsyncStream if asynchronous else SyncStream)([status_error(503)])
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return stream
    async def acreate(**kwargs):
        return create(**kwargs)
    client = make_client(sync=create, async_create=acreate, safe=True)
    with pytest.raises(Exception):
        asyncio.run(client.astream([])) if asynchronous else client.stream([])
    assert len(calls) == 1 and client.limiter.active == 0


@pytest.mark.parametrize("asynchronous", [False, True])
def test_callback_can_explicitly_stop_and_resources_close(make_client, asynchronous):
    stream = (AsyncStream if asynchronous else SyncStream)([chunk("first"), chunk("last", "stop")])
    async def acreate(**kwargs):
        return stream
    client = make_client(sync=lambda **kw: stream, async_create=acreate)
    def callback(text):
        raise StopStreaming("caller ended early")
    with pytest.raises(StopStreaming) as caught:
        asyncio.run(client.astream([], callback)) if asynchronous else client.stream([], callback)
    assert caught.value.llm_context.partial_content == "first"
    assert stream.close_count == 1 and client.limiter.active == 0


@pytest.mark.parametrize("asynchronous", [False, True])
def test_early_break_from_managed_scope_closes(make_client, asynchronous):
    stream = (AsyncStream if asynchronous else SyncStream)([chunk("a"), chunk("b")])
    async def acreate(**kwargs):
        return stream
    client = make_client(sync=lambda **kw: stream, async_create=acreate)
    if asynchronous:
        async def run():
            async with client.amanaged_stream(stream=True) as chunks:
                async for _ in chunks:
                    assert client.limiter.active == 1
                    break
        asyncio.run(run())
    else:
        with client.managed_stream(stream=True) as chunks:
            for _ in chunks:
                assert client.limiter.active == 1
                break
    assert stream.close_count == 1 and client.limiter.active == 0


@pytest.mark.parametrize("asynchronous", [False, True])
def test_close_error_does_not_hide_primary_failure(make_client, asynchronous):
    error = ValueError("callback failed")
    stream = (AsyncStream if asynchronous else SyncStream)([chunk("a")], close_error=RuntimeError("close failed"))
    async def acreate(**kwargs):
        return stream
    client = make_client(sync=lambda **kw: stream, async_create=acreate)
    def fail(text):
        raise error
    with pytest.raises(ValueError) as caught:
        asyncio.run(client.astream([], fail)) if asynchronous else client.stream([], fail)
    assert caught.value is error and "close failed" in error.__notes__[0].lower()
    assert client.limiter.active == 0


def test_cancel_stream_repeatedly_waits_for_close_before_release(make_client):
    async def run():
        reading, closing, allow_close = asyncio.Event(), asyncio.Event(), asyncio.Event()
        class HangingStream:
            closed = False
            async def __aiter__(self):
                reading.set()
                await asyncio.Event().wait()
                yield chunk("unreachable")
            async def close(self):
                closing.set()
                await allow_close.wait()
                self.closed = True
        stream = HangingStream()
        async def create(**kwargs):
            return stream
        client = make_client(async_create=create, clock=time.monotonic)
        task = asyncio.create_task(client.astream([]))
        await reading.wait()
        task.cancel()
        await closing.wait()
        task.cancel()
        await asyncio.sleep(0)
        assert client.limiter.active == 1 and not stream.closed
        allow_close.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stream.closed and client.limiter.active == 0
    asyncio.run(run())


def test_stream_total_deadline_includes_callback_time(make_client):
    async def run():
        stream = AsyncStream([chunk("partial"), chunk("last", "stop")])
        async def create(**kwargs):
            return stream
        async def callback(text):
            await asyncio.Event().wait()
        client = make_client(async_create=create, clock=time.monotonic,
                             policy=RetryPolicy(total_timeout=0.02))
        with pytest.raises(DeadlineExceeded):
            await client.astream([], callback)
        assert stream.close_count == 1 and client.limiter.active == 0
    asyncio.run(run())


def test_stream_per_read_timeout_releases_slot(make_client):
    async def run():
        class SlowStream(AsyncStream):
            async def __aiter__(self):
                await asyncio.Event().wait()
                yield chunk("never")
        stream = SlowStream([])
        async def create(**kwargs):
            return stream
        client = make_client(async_create=create, clock=time.monotonic,
                             policy=RetryPolicy(attempt_timeout=0.02))
        with pytest.raises(TimeoutError):
            await client.astream([])
        assert stream.close_count == 1 and client.limiter.active == 0
    asyncio.run(run())


def test_sync_late_stream_establishment_closes_before_release(make_client):
    finish, closed = threading.Event(), threading.Event()
    class LateStream(SyncStream):
        def close(self):
            assert client.limiter.active == 1
            super().close()
            closed.set()
    stream = LateStream([])
    def create(**kwargs):
        finish.wait(2)
        return stream
    client = make_client(sync=create, clock=time.monotonic,
                         policy=RetryPolicy(total_timeout=0.02))
    try:
        with pytest.raises(DeadlineExceeded):
            client.stream([])
        assert client.limiter.active == 1
    finally:
        finish.set()
    assert closed.wait(1)
    assert stream.close_count == 1


def test_stream_releases_after_close_not_before(make_client):
    class CheckedStream(SyncStream):
        def close(self):
            assert client.limiter.active == 1
            super().close()
    stream = CheckedStream([chunk("ok", "stop")])
    client = make_client(sync=lambda **kw: stream)
    client.stream([])
    assert client.limiter.active == 0


def test_tool_round_incomplete_never_reaches_executor(make_client, monkeypatch):
    from examples import streaming_tool_call_demo as demo
    from types import SimpleNamespace as NS
    executed = []
    fragment = NS(index=0, id="call_A", type="function",
                  function=NS(name="multiply", arguments='{"a":12,"b":8}'))
    stream = AsyncStream([chunk(tools=[fragment])])  # No finish_reason confirmation.
    async def create(**kwargs):
        return stream
    client = make_client(async_create=create)
    client.sync_client.close = lambda: None
    async def close():
        pass
    client.async_client.close = close
    async def executor(call):
        executed.append(call)
        raise AssertionError("must not execute incomplete calls")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake")
    monkeypatch.setattr(demo, "load_dotenv", lambda *a, **kw: None)
    monkeypatch.setattr(demo, "UnifiedLLMClient", lambda **kwargs: client)
    monkeypatch.setattr(demo, "run_one_tool_call", executor)
    with pytest.raises(RuntimeError, match="finish_reason"):
        asyncio.run(demo.main())
    assert executed == [] and stream.close_count == 1 and client.limiter.active == 0


def test_model_retry_after_tools_does_not_reexecute_completed_tools(make_client, monkeypatch):
    from examples import streaming_tool_call_demo as demo
    from types import SimpleNamespace as NS
    executed, sends = [], []
    fragments = [
        NS(index=0, id="call_A", type="function", function=NS(name="multiply", arguments='{"a":12,"b":8}')),
        NS(index=1, id="call_B", type="function", function=NS(name="add", arguments='{"a":35,"b":17}')),
    ]
    stream = AsyncStream([chunk(finish="tool_calls", tools=fragments)])
    async def create(**kwargs):
        sends.append(kwargs)
        if len(sends) == 1:
            return stream
        raise status_error(503)
    client = make_client(async_create=create)
    client.sync_client.close = lambda: None
    async def close():
        pass
    client.async_client.close = close
    async def executor(call):
        executed.append(call.function.name)
        return call.function.name, True, {"role":"tool", "tool_call_id":call.id, "content":"ok"}
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake")
    monkeypatch.setattr(demo, "load_dotenv", lambda *a, **kw: None)
    monkeypatch.setattr(demo, "UnifiedLLMClient", lambda **kwargs: client)
    monkeypatch.setattr(demo, "run_one_tool_call", executor)
    with pytest.raises(Exception) as caught:
        asyncio.run(demo.main())
    assert caught.value.status_code == 503
    assert len(sends) == 4  # Successful tool round + 3 attempts for the next model request.
    assert executed == ["multiply", "add"] and client.limiter.active == 0


def test_cancel_during_close_after_stream_failure_is_not_swallowed(make_client):
    async def run():
        closing, allow_close = asyncio.Event(), asyncio.Event()
        class BrokenStream(AsyncStream):
            async def close(self):
                closing.set()
                await allow_close.wait()
                super_close = super().close()
                await super_close
        stream = BrokenStream([ValueError("read failed")])
        async def create(**kwargs):
            return stream
        client = make_client(async_create=create, clock=time.monotonic)
        task = asyncio.create_task(client.astream([]))
        await closing.wait()
        task.cancel()
        allow_close.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stream.close_count == 1 and client.limiter.active == 0
    asyncio.run(run())


def test_sync_read_deadline_defers_close_and_keeps_permit(make_client):
    finish, closed = threading.Event(), threading.Event()
    class SlowStream(SyncStream):
        def __iter__(self):
            yield chunk("partial")
            finish.wait(2)
            yield chunk("too late", "stop")
        def close(self):
            assert client.limiter.active == 1
            super().close()
            closed.set()
    stream = SlowStream([])
    client = make_client(sync=lambda **kw: stream, clock=time.monotonic,
                         policy=RetryPolicy(total_timeout=0.03))
    seen = []
    try:
        with pytest.raises(DeadlineExceeded) as caught:
            client.stream([], seen.append)
        assert seen == ["partial"]
        assert caught.value.llm_context.partial_content == "partial"
        assert client.limiter.active == 1
    finally:
        finish.set()
    assert closed.wait(1) and stream.close_count == 1


def test_single_attempt_timeout_covers_entire_async_stream_including_callback(make_client):
    from llm_client.retry import AttemptTimeout
    async def run():
        stream = AsyncStream([chunk("partial"), chunk("never", "stop")])
        async def create(**kwargs):
            return stream
        async def callback(text):
            await asyncio.Event().wait()
        client = make_client(async_create=create, clock=time.monotonic,
                             policy=RetryPolicy(total_timeout=1, attempt_timeout=0.02))
        with pytest.raises(AttemptTimeout):
            await client.astream([], callback)
        assert stream.close_count == 1 and client.limiter.active == 0
    asyncio.run(run())


@pytest.mark.parametrize("asynchronous", [False, True])
def test_chunk_progress_does_not_reset_attempt_timeout(make_client, clock, asynchronous):
    from llm_client.retry import AttemptTimeout
    class ProgressStream(SyncStream):
        def __iter__(self):
            for _ in range(3):
                clock.now += 0.6
                yield chunk("piece")
    class AsyncProgressStream(AsyncStream):
        async def __aiter__(self):
            for _ in range(3):
                clock.now += 0.6
                yield chunk("piece")
    stream = AsyncProgressStream([]) if asynchronous else ProgressStream([])
    async def create(**kwargs):
        return stream
    client = make_client(sync=lambda **kw: stream, async_create=create, clock=clock,
                         policy=RetryPolicy(attempt_timeout=1))
    seen = []
    with pytest.raises(AttemptTimeout):
        asyncio.run(client.astream([], seen.append)) if asynchronous else client.stream([], seen.append)
    assert seen == ["piece"] and stream.close_count == 1 and client.limiter.active == 0
