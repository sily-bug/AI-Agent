"""Offline reliability fixtures; no credentials or external network."""
import asyncio
import time
from types import SimpleNamespace as NS

import httpx
import pytest
from openai import APIStatusError

from llm_client.client import LLMConfig, UnifiedLLMClient
from llm_client.rate_limiter import RequestLimiter
from llm_client.retry import RetryExecutor, RetryPolicy


class Clock:
    def __init__(self):
        self.now = 0.0
        self.waits = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds

    async def asleep(self, seconds):
        self.sleep(seconds)
        await asyncio.sleep(0)


def status_error(status, retry_after=None):
    headers = {} if retry_after is None else {"Retry-After": str(retry_after)}
    response = httpx.Response(status, headers=headers,
                              request=httpx.Request("POST", "https://mock.invalid/chat/completions"))
    return APIStatusError("synthetic failure", response=response, body=None)


def response(content="ok"):
    return NS(choices=[NS(finish_reason="stop", message=NS(content=content, tool_calls=[]))],
              usage=NS(prompt_tokens=2, completion_tokens=1, total_tokens=3))


def chunk(text=None, finish=None, tools=None):
    return NS(choices=[NS(finish_reason=finish, delta=NS(content=text, tool_calls=tools))], usage=None)


class SyncStream:
    def __init__(self, items, close_error=None):
        self.items, self.close_error = items, close_error
        self.close_count = 0

    def __iter__(self):
        for item in self.items:
            if isinstance(item, BaseException):
                raise item
            yield item

    def close(self):
        self.close_count += 1
        if self.close_error:
            raise self.close_error


class AsyncStream(SyncStream):
    async def __aiter__(self):
        for item in self.items:
            await asyncio.sleep(0)
            if isinstance(item, BaseException):
                raise item
            yield item

    async def close(self):
        super().close()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def make_client():
    def make(sync=None, async_create=None, *, clock=None, policy=None, limiter=None, safe=False):
        clock = clock or Clock()
        kwargs = {} if clock is time.monotonic else dict(sleep=clock.sleep, asleep=clock.asleep)
        client = UnifiedLLMClient.__new__(UnifiedLLMClient)
        client.config = LLMConfig()
        client.retry = RetryExecutor(policy, clock=clock, random_fn=lambda: 1.0, **kwargs)
        client.limiter = limiter or RequestLimiter(clock=clock, **kwargs)
        client.safe_to_replay = safe
        client.sync_client = NS(chat=NS(completions=NS(create=sync)))
        client.async_client = NS(chat=NS(completions=NS(create=async_create)))
        return client
    return make
