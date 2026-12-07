"""Offline by default: python -m examples.reliability_demo [--mock | --live].

Only --live reads .env and uses the network. It sends exactly ONE small model
request (max_attempts=1). All injected errors and limits below are local fakes.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path
from types import SimpleNamespace as NS

import httpx
from openai import APIStatusError

from llm_client.client import LLMConfig, UnifiedLLMClient
from llm_client.rate_limiter import RequestLimiter
from llm_client.retry import DeadlineExceeded, RetryExecutor, RetryPolicy


class DemoClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    async def asleep(self, seconds):
        self.sleep(seconds)
        await asyncio.sleep(0)


def error(status, retry_after=None):
    return APIStatusError("mock status", body=None, response=httpx.Response(
        status, headers={} if retry_after is None else {"Retry-After": str(retry_after)},
        request=httpx.Request("POST", "https://mock.invalid/chat/completions")))


def response():
    return NS(choices=[NS(finish_reason="stop", message=NS(content="mock ok", tool_calls=[]))],
              usage=NS(prompt_tokens=2, completion_tokens=1, total_tokens=3))


def mock_client(create, clock, policy=None):
    # No SDK constructor and no credentials. Inject the same reliability mechanisms.
    client = UnifiedLLMClient.__new__(UnifiedLLMClient)
    client.config = LLMConfig()
    client.retry = RetryExecutor(policy, clock=clock, sleep=clock.sleep,
                                 asleep=clock.asleep, random_fn=lambda: 0.5)
    client.limiter = RequestLimiter(clock=clock, sleep=clock.sleep, asleep=clock.asleep)
    client.safe_to_replay = False
    client.sync_client = NS(chat=NS(completions=NS(create=create)))
    return client


def run_mock():
    print("MOCK 模式：不读取 API Key，不访问网络。", flush=True)
    clock = DemoClock()
    attempts = []
    def transient(**kwargs):
        attempts.append(clock())
        if len(attempts) == 1:
            raise error(503)
        return response()
    client = mock_client(transient, clock)
    print("503 后成功：", client.complete([]).content, "发送时刻：", attempts, flush=True)

    calls = []
    def permanent(**kwargs):
        calls.append(1)
        raise error(401)
    try:
        mock_client(permanent, DemoClock()).complete([])
    except APIStatusError:
        print("401 不重试，发送次数：", len(calls), flush=True)

    clock = DemoClock()
    sends = []
    client = mock_client(lambda **kw: (sends.append(round(clock(), 3)), response())[1], clock)
    for _ in range(5):
        client.complete([])
    print("Token Bucket：初始可突发2次，随后平均2次/秒；发送时刻：", sends, flush=True)

    clock = DemoClock()
    def retry_after(**kwargs):
        raise error(429, 3)
    try:
        mock_client(retry_after, clock, RetryPolicy(total_timeout=1)).complete([])
    except DeadlineExceeded as exc:
        print("Retry-After 超出 Deadline：终止；尝试次数：", exc.llm_context.attempts, flush=True)

    class BrokenStream:
        closed = False
        def __iter__(self):
            yield NS(choices=[NS(delta=NS(content="partial", tool_calls=[]), finish_reason=None)], usage=None)
            raise error(503)
        def close(self):
            self.closed = True
    stream = BrokenStream()
    client = mock_client(lambda **kw: stream, DemoClock())
    try:
        client.stream([], on_token=lambda text: print("收到 Chunk：", text, flush=True))
    except APIStatusError as exc:
        print("Streaming 中断：不重放；部分文本：", exc.llm_context.partial_content,
              "流已关闭：", stream.closed, "剩余许可占用：", client.limiter.active, flush=True)


async def run_live():
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("缺少 DEEPSEEK_API_KEY")
    client = UnifiedLLMClient(api_key, LLMConfig(max_tokens=16),
                              retry_policy=RetryPolicy(max_attempts=1))
    try:
        result = await client.acomplete([{"role": "user", "content": "只回复：OK"}])
        print("content:", result.content, "finish_reason:", result.finish_reason,
              "total_tokens:", result.total_tokens)
    finally:
        try:
            client.close()
        finally:
            await client.aclose()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--mock", action="store_true", help="默认；仅运行本地异常模拟")
    modes.add_argument("--live", action="store_true", help="显式开启：仅一次小规模真实请求")
    args = parser.parse_args(argv)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger = logging.getLogger("llm_client.reliability")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        if args.live:
            asyncio.run(run_live())
        else:
            run_mock()
    finally:
        logger.removeHandler(handler)


if __name__ == "__main__":
    main()
