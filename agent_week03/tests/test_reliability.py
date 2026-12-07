import asyncio
import json
import threading
import time
from types import SimpleNamespace as NS

import httpx
import pytest
from openai import OpenAI, AsyncOpenAI
from pydantic import BaseModel

from conftest import response, status_error
from llm_client import client as module
from llm_client.client import LLMConfig, LLMResult, StructuredOutputError, StructuredResult, UnifiedLLMClient
from llm_client.rate_limiter import DEFAULT_LIMITER, RequestLimiter
from llm_client.retry import DeadlineExceeded, RetryPolicy
from llm_client._sync_io import InFlightTimeout


def test_retry_is_rate_limited_and_backoff_releases_permit(make_client, clock):
    sends, timeouts = [], []
    def create(**kwargs):
        assert client.limiter.active == 1
        sends.append(clock())
        timeouts.append(kwargs["timeout"])
        if len(sends) < 3:
            raise status_error(503)
        return response()
    client = make_client(sync=create, clock=clock,
                         policy=RetryPolicy(base_delay=0, max_delay=0))
    old_sleep = client.retry.sleep
    def sleep(delay):
        assert client.limiter.active == 0
        old_sleep(delay)
    client.retry.sleep = sleep
    result = client.complete([])
    assert isinstance(result, LLMResult) and result.total_tokens == 3
    assert sends == pytest.approx([0, 0, 0.5])
    assert timeouts == [8, 8, 8] and client.limiter.active == 0


def test_attempt_timeout_recomputed_after_rate_wait(make_client, clock):
    timeouts = []
    limiter = RequestLimiter(capacity=1, rate=2, clock=clock, sleep=clock.sleep)
    limiter.acquire(10).release()
    client = make_client(sync=lambda **kw: (timeouts.append(kw["timeout"]), response())[1],
                         clock=clock, limiter=limiter, policy=RetryPolicy(total_timeout=1))
    client.complete([])
    assert clock() == pytest.approx(0.5)
    assert timeouts == pytest.approx([0.5])


def test_deadline_before_admission_never_sends(make_client, clock):
    sent = []
    limiter = RequestLimiter(capacity=1, rate=1, clock=clock, sleep=clock.sleep)
    limiter.acquire(10).release()
    client = make_client(sync=lambda **kw: sent.append(kw), clock=clock, limiter=limiter,
                         policy=RetryPolicy(total_timeout=0.1))
    with pytest.raises(DeadlineExceeded):
        client.complete([])
    assert sent == [] and limiter.active == 0


@pytest.mark.parametrize("asynchronous", [False, True])
def test_structured_business_validation_never_retried(make_client, asynchronous):
    class Data(BaseModel):
        count: int
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return response('{"count":"not an integer"}')
    async def acreate(**kwargs):
        return create(**kwargs)
    client = make_client(sync=create, async_create=acreate, safe=True)
    with pytest.raises(StructuredOutputError) as caught:
        if asynchronous:
            asyncio.run(client.acomplete_structured([], Data))
        else:
            client.complete_structured([], Data)
    assert len(calls) == 1 and caught.value.__cause__ is not None
    assert client.limiter.active == 0


def test_existing_interfaces_and_results_compatible(make_client):
    class Data(BaseModel):
        value: int
    def create(**kwargs):
        return response('{"value":1}' if "response_format" in kwargs else "ok")
    async def acreate(**kwargs):
        return create(**kwargs)
    client = make_client(sync=create, async_create=acreate)
    assert isinstance(client.complete([]), LLMResult)
    assert isinstance(client.complete_structured([], Data), StructuredResult)
    async def run():
        assert isinstance(await client.acomplete([]), LLMResult)
        assert isinstance(await client.acomplete_structured([], Data), StructuredResult)
    asyncio.run(run())


def test_sdk_retries_disabled_and_default_quota_shared(monkeypatch):
    seen = []
    def fake(**kwargs):
        seen.append(kwargs)
        return NS()
    monkeypatch.setattr(module, "OpenAI", fake)
    monkeypatch.setattr(module, "AsyncOpenAI", fake)
    a = UnifiedLLMClient("do-not-log-key", LLMConfig())
    b = UnifiedLLMClient("do-not-log-key", LLMConfig())
    assert a.limiter is b.limiter is DEFAULT_LIMITER
    assert all(kw["max_retries"] == 0 for kw in seen)
    assert all(kw["base_url"] == "https://api.deepseek.com" for kw in seen)
    assert a.config.model == "deepseek-flash"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_real_sdk_mock_transport_has_exactly_three_sends(make_client, asynchronous):
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(503, json={"error": {"message": "mock unavailable"}})
    client = make_client()
    if asynchronous:
        async def run():
            client.async_client = AsyncOpenAI(api_key="fake", max_retries=0,
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
            try:
                with pytest.raises(Exception) as caught:
                    await client.acomplete([])
                assert caught.value.status_code == 503
            finally:
                await client.aclose()
        asyncio.run(run())
    else:
        client.sync_client = OpenAI(api_key="fake", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        try:
            with pytest.raises(Exception) as caught:
                client.complete([])
            assert caught.value.status_code == 503
        finally:
            client.close()
    assert len(calls) == 3


def test_async_requests_obey_global_concurrency_and_cancel_safely(make_client):
    async def run():
        entered, finish = asyncio.Event(), asyncio.Event()
        active = peak = 0
        async def create(**kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            if active == 3:
                entered.set()
            try:
                await finish.wait()
                return response()
            finally:
                active -= 1
        limiter = RequestLimiter(rate=1e6, capacity=20)
        client = make_client(async_create=create, limiter=limiter, clock=time.monotonic)
        tasks = [asyncio.create_task(client.acomplete([])) for _ in range(8)]
        await entered.wait()
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]
        finish.set()
        await asyncio.gather(*tasks[1:])
        assert peak == 3 and limiter.active == 0
    asyncio.run(run())


def test_async_attempt_timeout_is_finite_and_not_retried_by_default(make_client):
    calls = []
    async def create(**kwargs):
        calls.append(kwargs)
        await asyncio.Event().wait()
    client = make_client(async_create=create, clock=time.monotonic,
                         policy=RetryPolicy(attempt_timeout=0.02))
    with pytest.raises(TimeoutError):
        asyncio.run(client.acomplete([]))
    assert len(calls) == 1 and client.limiter.active == 0


def test_async_cancellation_during_send_never_retries(make_client):
    async def run():
        entered = asyncio.Event()
        calls = []
        async def create(**kwargs):
            calls.append(kwargs)
            entered.set()
            await asyncio.Event().wait()
        client = make_client(async_create=create, clock=time.monotonic, safe=True)
        task = asyncio.create_task(client.acomplete([]))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(calls) == 1 and client.limiter.active == 0
    asyncio.run(run())


def test_sync_wall_timeout_retains_permit_until_inflight_request_exits(make_client):
    finish, exited = threading.Event(), threading.Event()
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        finish.wait(2)
        return response()
    client = make_client(sync=create, clock=time.monotonic, safe=True,
                         policy=RetryPolicy(attempt_timeout=0.02))
    try:
        with pytest.raises(InFlightTimeout):
            client.complete([])
        assert len(calls) == 1 and client.limiter.active == 1
    finally:
        finish.set()
    # Wait on an event signalled after deferred cleanup, with a generous bound.
    for _ in range(200):
        if client.limiter.active == 0:
            exited.set()
            break
        time.sleep(0.001)
    assert exited.is_set()


def test_sync_total_deadline_rejects_still_running_request(make_client):
    finish = threading.Event()
    client = make_client(sync=lambda **kw: (finish.wait(2), response())[1],
                         clock=time.monotonic,
                         policy=RetryPolicy(total_timeout=0.02))
    try:
        with pytest.raises(DeadlineExceeded):
            client.complete([])
        assert client.limiter.active == 1
    finally:
        finish.set()


def test_successful_retry_events_share_request_id(make_client, caplog):
    caplog.set_level("INFO", logger="llm_client.reliability")
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise status_error(503)
        return response()
    client = make_client(sync=create)
    client.complete([{"role":"user", "content":"secret-user-content"}])
    records = [json.loads(r.message) for r in caplog.records]
    assert [r["event"] for r in records] == ["request_started", "attempt_failed", "retry_scheduled", "request_succeeded"]
    assert len({r["request_id"] for r in records}) == 1
    assert records[-1]["attempt"] == 2 and "secret-user-content" not in caplog.text


def test_async_safe_attempt_timeout_retries_without_overlapping_sends(make_client):
    async def run():
        calls = active = peak = 0
        async def create(**kwargs):
            nonlocal calls, active, peak
            calls += 1
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.Event().wait()
            finally:
                active -= 1
        client = make_client(async_create=create, clock=time.monotonic, safe=True,
            policy=RetryPolicy(attempt_timeout=0.01, base_delay=0, max_delay=0))
        # A large bucket keeps this test about timeout/cancellation rather than rate waiting.
        client.limiter = RequestLimiter(rate=1e6, capacity=10)
        with pytest.raises(TimeoutError):
            await client.acomplete([])
        assert calls == 3 and peak == 1 and active == 0 and client.limiter.active == 0
    asyncio.run(run())


@pytest.mark.parametrize("args", [[], ["--mock"]])
def test_demo_default_and_mock_never_construct_sdk(monkeypatch, capsys, args):
    from examples import reliability_demo as demo
    def forbidden(**kwargs):
        raise AssertionError("mock demo must not construct SDK clients")
    monkeypatch.setattr(module, "OpenAI", forbidden)
    monkeypatch.setattr(module, "AsyncOpenAI", forbidden)
    demo.main(args)
    output = capsys.readouterr().out
    assert "MOCK" in output and "401 不重试" in output and "Streaming 中断" in output


def test_live_demo_limits_to_one_send_using_fake_client(make_client, monkeypatch):
    from examples import reliability_demo as demo
    import dotenv
    sent = []
    async def create(**kwargs):
        sent.append(kwargs)
        raise status_error(503)
    def factory(api_key, config, retry_policy):
        assert retry_policy.max_attempts == 1 and config.max_tokens == 16
        client = make_client(async_create=create, policy=retry_policy)
        client.sync_client.close = lambda: None
        async def close():
            pass
        client.async_client.close = close
        return client
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake")
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **kw: None)
    monkeypatch.setattr(demo, "UnifiedLLMClient", factory)
    with pytest.raises(Exception):
        demo.main(["--live"])
    assert len(sent) == 1


@pytest.mark.parametrize("asynchronous", [False, True])
def test_custom_validator_timeout_is_outside_network_retry_unit(make_client, asynchronous):
    from pydantic import model_validator
    class BusinessModel(BaseModel):
        value: int
        @model_validator(mode="before")
        @classmethod
        def validate_business(cls, value):
            raise TimeoutError("business dependency timed out")
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return response('{"value":1}')
    async def acreate(**kwargs):
        return create(**kwargs)
    client = make_client(sync=create, async_create=acreate, safe=True)
    with pytest.raises(TimeoutError, match="business dependency"):
        if asynchronous:
            asyncio.run(client.acomplete_structured([], BusinessModel))
        else:
            client.complete_structured([], BusinessModel)
    assert len(calls) == 1 and client.limiter.active == 0
