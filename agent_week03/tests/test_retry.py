import asyncio
import json

import httpx
import pytest
from openai import APIConnectionError, APITimeoutError

from conftest import status_error
from llm_client.retry import DeadlineExceeded, RetryExecutor, RetryPolicy, retry_after_seconds


def executor(clock, **policy):
    return RetryExecutor(RetryPolicy(**policy), clock=clock, sleep=clock.sleep,
                         asleep=clock.asleep, random_fn=lambda: 0.5)


@pytest.mark.parametrize("status", [400, 401, 402, 409, 422])
def test_permanent_status_does_not_retry(clock, status):
    error = status_error(status)
    calls = []
    def operation(ctx):
        calls.append(ctx.attempts)
        raise error
    with pytest.raises(type(error)) as caught:
        executor(clock).execute(operation)
    assert caught.value is error
    assert calls == [1] and clock.waits == []
    assert error.llm_context.attempts == 1


@pytest.mark.parametrize("status", [408, 429, 500, 503, 599])
def test_transient_status_retries_once(clock, status):
    calls = []
    def operation(ctx):
        calls.append(ctx.attempts)
        if len(calls) == 1:
            raise status_error(status)
        return "ok"
    assert executor(clock).execute(operation) == "ok"
    assert calls == [1, 2] and clock.waits == [0.25]


def test_three_attempts_and_exponential_full_jitter(clock):
    error = status_error(503)
    def operation(ctx):
        raise error
    with pytest.raises(type(error)):
        executor(clock).execute(operation)
    assert error.llm_context.attempts == 3
    assert clock.waits == [0.25, 0.5]
    assert len(error.llm_context.history) == 3


def test_jitter_cap_and_random_are_injected(clock):
    values = iter([0.0, 0.5, 1.0, 1.0])
    runner = executor(clock, max_attempts=5, base_delay=1, max_delay=2)
    runner.random = lambda: next(values)
    with pytest.raises(Exception):
        runner.execute(lambda ctx: (_ for _ in ()).throw(status_error(503)))
    assert clock.waits == [0, 1, 2, 2]


def test_retry_after_seconds_respected(clock):
    error = status_error(429, 3)
    with pytest.raises(type(error)):
        executor(clock).execute(lambda ctx: (_ for _ in ()).throw(error))
    assert clock.waits == [3, 3]


@pytest.mark.parametrize("raw", ["nan", "inf", "-1", "invalid", "Wed, 21 Oct 2015 07:28:00 GMT"])
def test_malformed_or_unsupported_retry_after(raw):
    assert retry_after_seconds(status_error(429, raw)) is None


def test_retry_after_exceeding_deadline_does_not_retry_early(clock):
    error = status_error(429, 21)
    with pytest.raises(DeadlineExceeded) as caught:
        executor(clock).execute(lambda ctx: (_ for _ in ()).throw(error))
    assert caught.value.__cause__ is error
    assert caught.value.llm_context.attempts == 1
    assert clock.waits == []


def test_deadline_includes_request_time_and_backoff(clock):
    timeouts = []
    def operation(ctx):
        timeouts.append(ctx.timeout())
        clock.now += 1
        raise status_error(503)
    with pytest.raises(DeadlineExceeded):
        executor(clock, total_timeout=2).execute(operation)
    assert timeouts == [2, 0.75]
    assert clock.waits == [0.25]


@pytest.mark.parametrize("kind", [APIConnectionError, APITimeoutError])
@pytest.mark.parametrize("safe", [False, True])
def test_network_replay_requires_explicit_safety(clock, kind, safe):
    error = kind(request=httpx.Request("POST", "https://mock.invalid"))
    calls = []
    def operation(ctx):
        calls.append(ctx.attempts)
        raise error
    with pytest.raises(kind):
        executor(clock).execute(operation, safe_to_replay=safe)
    assert len(calls) == (3 if safe else 1)


def test_async_cancel_during_backoff_propagates_and_stops(clock):
    async def run():
        entered = asyncio.Event()
        calls = []
        async def asleep(delay):
            entered.set()
            await asyncio.Event().wait()
        async def operation(ctx):
            calls.append(ctx.attempts)
            raise status_error(503)
        runner = executor(clock)
        runner.asleep = asleep
        task = asyncio.create_task(runner.aexecute(operation))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert calls == [1]
    asyncio.run(run())


def test_async_actual_wall_deadline_ends_hung_operation():
    async def operation(ctx):
        await asyncio.Event().wait()
    runner = RetryExecutor(RetryPolicy(total_timeout=0.02))
    with pytest.raises(DeadlineExceeded):
        asyncio.run(runner.aexecute(operation))


def test_logs_are_structured_and_have_no_exception_message(clock, caplog):
    caplog.set_level("INFO", logger="llm_client.reliability")
    error = status_error(401)
    error.message = "secret-prompt-and-key"
    with pytest.raises(type(error)):
        executor(clock).execute(lambda ctx: (_ for _ in ()).throw(error), model="deepseek-flash")
    records = [json.loads(record.message) for record in caplog.records]
    assert [r["event"] for r in records] == ["request_started", "attempt_failed", "request_failed"]
    for record in records:
        assert {"request_id", "model", "attempt", "error_category", "http_status", "wait_seconds",
                "elapsed_seconds", "final_status"} <= record.keys()
    assert "secret-prompt-and-key" not in caplog.text


@pytest.mark.parametrize("kwargs", [dict(max_attempts=0), dict(max_attempts=1.5),
                                    dict(total_timeout=0), dict(max_delay=0.1),
                                    dict(attempt_timeout=float("nan"))])
def test_invalid_policy_rejected(kwargs):
    with pytest.raises(ValueError):
        RetryPolicy(**kwargs)
