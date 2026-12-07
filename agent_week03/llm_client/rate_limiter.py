"""Single-process admission: a burst-capable Token Bucket plus shared semaphore.

Sync threads and async tasks share the SAME lock, bucket and semaphore. Async
waits poll cooperatively (no blocking acquire or background reservation). Tokens
are consumed atomically with permits immediately before sending, never reserved
while queued. Successful admission is charged even if the request later fails.
"""
from __future__ import annotations

import asyncio
import math
import threading
import time

from .retry import DeadlineExceeded


class Lease:
    def __init__(self, limiter):
        self.limiter = limiter
        self.released = False

    def release(self):
        with self.limiter._lock:
            if not self.released:
                self.released = True
                self.limiter._active -= 1
                self.limiter._semaphore.release()


class RequestLimiter:
    def __init__(self, rate=2.0, capacity=2, max_concurrency=3, *,
                 clock=time.monotonic, sleep=time.sleep, asleep=asyncio.sleep,
                 poll_interval=0.01):
        if not math.isfinite(rate) or rate <= 0 or not math.isfinite(capacity) or capacity < 1:
            raise ValueError("rate must be positive and capacity >= 1")
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer")
        if not math.isfinite(poll_interval) or poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        self.rate, self.capacity, self.max_concurrency = rate, capacity, max_concurrency
        self.clock, self.sleep, self.asleep = clock, sleep, asleep
        self.poll_interval = poll_interval
        self._tokens = float(capacity)
        self._updated = clock()
        self._lock = threading.Lock()
        self._semaphore = threading.BoundedSemaphore(max_concurrency)
        self._active = 0

    @property
    def active(self):
        with self._lock:
            return self._active

    def _try_acquire(self, deadline):
        with self._lock:
            now = self.clock()
            if now >= deadline:
                raise DeadlineExceeded("Deadline exceeded waiting for admission")
            self._tokens = min(self.capacity, self._tokens + max(0, now - self._updated) * self.rate)
            self._updated = now
            if self._tokens >= 1 - 1e-12 and self._semaphore.acquire(blocking=False):
                self._tokens = max(0, self._tokens - 1)
                self._active += 1
                return Lease(self), 0
            wait = (1 - self._tokens) / self.rate if self._tokens < 1 else self.poll_interval
            return None, min(wait, self.poll_interval, deadline - now)

    def acquire(self, deadline):
        while True:
            lease, wait = self._try_acquire(deadline)
            if lease is not None:
                return lease
            self.sleep(wait)

    async def aacquire(self, deadline):
        while True:
            lease, wait = self._try_acquire(deadline)
            if lease is not None:
                return lease  # No await between reservation and handing over ownership.
            await self.asleep(wait)


# All default UnifiedLLMClient instances share these process-local quotas.
DEFAULT_LIMITER = RequestLimiter()
