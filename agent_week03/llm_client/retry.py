"""Retry one model request, never an agent loop or a tool execution.

All budgets use a monotonic clock. HTTP Retry-After supports finite, nonnegative
seconds only; unsupported/malformed values fall back to Full Jitter.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import logging
import math
import random
import time
from typing import Any, Callable
from uuid import uuid4

from openai import APIConnectionError, APITimeoutError

logger = logging.getLogger("llm_client.reliability")


class DeadlineExceeded(TimeoutError):
    """The logical request exhausted its total budget (including queue/backoff)."""


class AttemptTimeout(TimeoutError):
    """The async attempt exceeded its wall-clock budget."""


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3  # Includes the first attempt.
    base_delay: float = 0.5
    max_delay: float = 4.0
    total_timeout: float = 20.0
    attempt_timeout: float = 8.0

    def __post_init__(self):
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int) or self.max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        for name in ("base_delay", "max_delay", "total_timeout", "attempt_timeout"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0 or ("timeout" in name and value == 0):
                raise ValueError(f"invalid {name}")
        if self.max_delay < self.base_delay:
            raise ValueError("max_delay must be >= base_delay")


def classify_error(exc: BaseException) -> tuple[str, int | None]:
    status = getattr(exc, "status_code", None)
    if status is None and isinstance(exc, DeadlineExceeded) and exc.__cause__ is not None:
        status = getattr(exc.__cause__, "status_code", None)
    if isinstance(exc, DeadlineExceeded):
        return "deadline", status
    if getattr(exc, "in_flight", False):
        return "inflight_timeout", status
    if isinstance(exc, (APITimeoutError, AttemptTimeout, TimeoutError)):
        return "timeout", status
    if isinstance(exc, APIConnectionError):
        return "connection", status
    if status is not None:
        return "http", status
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled", None
    return "business", None


def retry_after_seconds(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    raw = getattr(response, "headers", {}).get("retry-after")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


@dataclass
class RequestContext:
    model: str
    policy: RetryPolicy
    clock: Callable[[], float] = time.monotonic
    request_id: str = field(default_factory=lambda: uuid4().hex)
    attempts: int = 0  # Attempt number, including the first admission.
    history: list[dict[str, Any]] = field(default_factory=list)
    started: float = field(init=False)
    deadline: float = field(init=False)
    attempt_deadline: float | None = None
    stream_completed: bool = False
    emitted_chunks: int = 0
    partial_content: str = ""

    def __post_init__(self):
        self.started = self.clock()
        self.deadline = self.started + self.policy.total_timeout

    def remaining(self) -> float:
        return max(0.0, self.deadline - self.clock())

    def check(self):
        if self.remaining() <= 0:
            raise DeadlineExceeded("LLM request deadline exceeded")

    def begin_attempt(self):
        # Admission waits consume total budget, but do not start the I/O timer.
        self.check()
        self.attempt_deadline = min(self.deadline, self.clock() + self.policy.attempt_timeout)

    def timeout(self) -> float:
        self.check()
        remaining = self.remaining()
        if self.attempt_deadline is not None:
            remaining = min(remaining, self.attempt_deadline - self.clock())
            if remaining <= 0:
                raise AttemptTimeout("LLM attempt timeout")
        return min(self.policy.attempt_timeout, remaining)

    def emit(self, event: str, *, error: BaseException | None = None,
             wait: float = 0.0, status: str = "running", category_override=None, **fields):
        category, http_status = classify_error(error) if error is not None else (None, None)
        if category_override is not None:
            category, http_status = category_override, None
        record = dict(event=event, request_id=self.request_id, model=self.model,
                      attempt=self.attempts, error_category=category,
                      http_status=http_status, wait_seconds=wait,
                      elapsed_seconds=max(0, self.clock() - self.started),
                      remaining_seconds=self.remaining(), final_status=status, **fields)
        # No exception message, prompt, headers or response bodies in logs.
        logger.info(json.dumps(record, ensure_ascii=False))

    def annotate(self, exc: BaseException):
        # Keep the original exception/type/traceback. Context is local, never logged wholesale.
        exc.llm_context = self


class RetryExecutor:
    def __init__(self, policy: RetryPolicy | None = None, *, clock=time.monotonic,
                 sleep=time.sleep, asleep=asyncio.sleep, random_fn=random.random):
        self.policy = policy or RetryPolicy()
        self.clock, self.sleep, self.asleep, self.random = clock, sleep, asleep, random_fn

    def context(self, model: str) -> RequestContext:
        return RequestContext(model, self.policy, self.clock)

    def _delay(self, exc, context, safe_to_replay):
        category, status = classify_error(exc)
        retryable = (category in {"connection", "timeout"} and safe_to_replay) or (
            category == "http" and (status in (408, 429) or 500 <= status <= 599))
        # 409 conflicts require domain knowledge; no automatic retry here.
        if not retryable or context.attempts >= self.policy.max_attempts:
            return None
        cap = min(self.policy.max_delay, self.policy.base_delay * 2 ** (context.attempts - 1))
        jitter = self.random() * cap
        retry_after = retry_after_seconds(exc)
        return max(jitter, retry_after) if retry_after is not None else jitter

    def _failed_attempt(self, exc, context, safe_to_replay):
        category, status = classify_error(exc)
        context.history.append(dict(attempt=context.attempts, category=category, http_status=status, exception=exc))
        context.emit("attempt_failed", error=exc)
        delay = self._delay(exc, context, safe_to_replay)
        if context.remaining() <= 0 or (delay is not None and delay >= context.remaining()):
            raise DeadlineExceeded("Insufficient deadline budget for retry") from exc
        if delay is not None:
            context.emit("retry_scheduled", error=exc, wait=delay)
        return delay

    def _terminal(self, context, exc, *, category_override=None):
        context.annotate(exc)
        if isinstance(exc, DeadlineExceeded):
            context.emit("deadline_exceeded", error=exc, status="failed")
        context.emit("request_failed", error=exc, category_override=category_override,
                     status="cancelled" if isinstance(exc, asyncio.CancelledError) else "failed")

    def execute(self, operation, *, model="unknown", safe_to_replay=False, context=None, finalize=True):
        """operation(context) must enforce I/O timeout after admission.

        Sync Python calls cannot be forcibly cancelled; pass the bounded timeout
        to the transport and check the absolute deadline after each operation.
        """
        context = context or self.context(model)
        context.emit("request_started")
        try:
            while True:
                context.check()
                context.attempts += 1
                context.attempt_deadline = None
                try:
                    result = operation(context)
                    context.check()
                except Exception as exc:
                    delay = self._failed_attempt(exc, context, safe_to_replay)
                    if delay is None:
                        raise
                    self.sleep(delay)
                    continue
                if finalize:
                    context.emit("request_succeeded", status="succeeded")
                return result
        except BaseException as exc:
            self._terminal(context, exc)
            raise

    async def aexecute(self, operation, *, model="unknown", safe_to_replay=False, context=None, finalize=True):
        context = context or self.context(model)
        context.emit("request_started")
        try:
            while True:
                context.check()
                context.attempts += 1
                context.attempt_deadline = None
                try:
                    # Total wall budget includes admission and async I/O. No CancelledError catch.
                    scope = asyncio.timeout(context.remaining())
                    try:
                        async with scope:
                            result = await operation(context)
                    except TimeoutError as exc:
                        if scope.expired():
                            raise DeadlineExceeded("LLM request deadline exceeded") from exc
                        raise
                    context.check()
                except Exception as exc:
                    delay = self._failed_attempt(exc, context, safe_to_replay)
                    if delay is None:
                        raise
                    await self.asleep(delay)
                    continue
                if finalize:
                    context.emit("request_succeeded", status="succeeded")
                return result
        except BaseException as exc:
            self._terminal(context, exc)
            raise
