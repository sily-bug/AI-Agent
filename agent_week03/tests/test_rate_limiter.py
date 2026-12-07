import asyncio
import threading
import time

import pytest

from llm_client.rate_limiter import RequestLimiter
from llm_client.retry import DeadlineExceeded


def test_token_bucket_allows_burst_then_two_per_second(clock):
    limiter = RequestLimiter(clock=clock, sleep=clock.sleep)
    sent = []
    for _ in range(6):
        lease = limiter.acquire(10)
        sent.append(clock())
        lease.release()
    assert sent == pytest.approx([0, 0, 0.5, 1, 1.5, 2])
    clock.now += 100
    leases = [limiter.acquire(200) for _ in range(2)]
    assert limiter._tokens == 0  # No refill above bucket capacity.
    for lease in leases:
        lease.release()


def test_rate_wait_does_not_hold_a_semaphore(clock):
    limiter = RequestLimiter(capacity=1, clock=clock, sleep=clock.sleep)
    lease = limiter.acquire(10)
    lease.release()
    def sleep(delay):
        assert limiter.active == 0
        clock.sleep(delay)
    limiter.sleep = sleep
    limiter.acquire(10).release()
    assert clock() == pytest.approx(0.5)


def test_async_global_concurrency_bounded_and_loop_responsive():
    async def run():
        limiter = RequestLimiter(rate=1e6, capacity=30, max_concurrency=3)
        release, entered = asyncio.Event(), asyncio.Event()
        peak = 0
        async def worker():
            nonlocal peak
            lease = await limiter.aacquire(time.monotonic() + 2)
            try:
                peak = max(peak, limiter.active)
                if limiter.active == 3:
                    entered.set()
                await release.wait()
            finally:
                lease.release()
        tasks = [asyncio.create_task(worker()) for _ in range(12)]
        await entered.wait()
        await asyncio.sleep(0)
        assert limiter.active == 3
        release.set()
        await asyncio.gather(*tasks)
        assert peak == 3 and limiter.active == 0
    asyncio.run(run())


@pytest.mark.parametrize("block", ["rate", "concurrency"])
def test_cancel_waiter_leaks_no_token_or_permit(block):
    async def run():
        limiter = RequestLimiter(rate=0.01, capacity=2, max_concurrency=1)
        held = await limiter.aacquire(time.monotonic() + 2)
        if block == "rate":
            held.release()
            held = await limiter.aacquire(time.monotonic() + 2)
        before = limiter._tokens
        task = asyncio.create_task(limiter.aacquire(time.monotonic() + 100))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert limiter._tokens == pytest.approx(before, abs=0.001)
        assert limiter.active == 1
        held.release()
        assert limiter.active == 0
    asyncio.run(run())


def test_sync_and_async_share_same_budget(clock):
    limiter = RequestLimiter(clock=clock, sleep=clock.sleep, asleep=clock.asleep)
    limiter.acquire(10).release()
    async def run():
        (await limiter.aacquire(10)).release()
        assert clock() == 0
        (await limiter.aacquire(10)).release()
        assert clock() == pytest.approx(0.5)
    asyncio.run(run())


def test_sync_thread_and_async_task_share_semaphore():
    async def run():
        limiter = RequestLimiter(rate=1e6, capacity=10, max_concurrency=1)
        held = threading.Event()
        release = threading.Event()
        def worker():
            lease = limiter.acquire(time.monotonic() + 2)
            held.set()
            release.wait(2)
            lease.release()
        thread = threading.Thread(target=worker)
        thread.start()
        while not held.is_set():
            await asyncio.sleep(0.001)
        task = asyncio.create_task(limiter.aacquire(time.monotonic() + 2))
        await asyncio.sleep(0)
        assert not task.done() and limiter.active == 1
        release.set()
        lease = await task
        assert limiter.active == 1
        lease.release()
        thread.join()
        assert limiter.active == 0
    asyncio.run(run())


def test_admission_deadline_is_honored(clock):
    limiter = RequestLimiter(capacity=1, clock=clock, sleep=clock.sleep)
    limiter.acquire(1).release()
    with pytest.raises(DeadlineExceeded):
        limiter.acquire(0.1)
    assert clock() == pytest.approx(0.1) and limiter.active == 0


def test_release_is_idempotent(clock):
    limiter = RequestLimiter(clock=clock)
    lease = limiter.acquire(1)
    lease.release()
    lease.release()
    assert limiter.active == 0
