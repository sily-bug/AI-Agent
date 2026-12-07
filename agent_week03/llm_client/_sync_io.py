"""Bound synchronous transport work without asyncio.run or unsafe thread killing.

A timed-out Python thread cannot be killed. Its permit stays owned until the
worker actually exits I/O and closes any late stream. Such an in-flight attempt
is NEVER retried, even when safe_to_replay=True. Workers are per active request,
not per chunk, and daemon threads so a broken custom transport cannot hang exit.
Callbacks and parsing still execute in the caller's thread.
"""
from concurrent.futures import Future, TimeoutError as FutureTimeout
from queue import Queue
from threading import Thread

from .retry import DeadlineExceeded


class InFlightTimeout(TimeoutError):
    """Caller stopped waiting; transport cleanup still owns its concurrency slot."""
    in_flight = True


class SyncIO:
    def __init__(self, lease, context):
        self.lease = lease
        self.context = context
        self.response = None
        self.abandoned = False
        self._queue = Queue()
        self._thread = Thread(target=self._run, name="llm-sync-io", daemon=True)
        self._thread.start()

    def _run(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            future, operation = item
            try:
                value = operation()
            except BaseException as exc:
                future.set_exception(exc)
            else:
                future.set_result(value)

    def call(self, operation, context, *, cleanup=False):
        timeout = context.policy.attempt_timeout if cleanup else context.timeout()
        future = Future()
        self._queue.put((future, operation))
        try:
            return future.result(timeout=timeout)
        except FutureTimeout:
            # TimeoutError raised BY the operation is not a wait timeout.
            if future.done():
                return future.result()
            self.abandoned = True
            future.add_done_callback(
                lambda done: self._queue.put((Future(), lambda: self._late_cleanup(done))))
            if context.remaining() <= 0:
                raise DeadlineExceeded("Sync I/O deadline exceeded; cleanup pending") from None
            raise InFlightTimeout("Sync attempt timeout; cleanup pending") from None

    def _late_cleanup(self, _future):
        try:
            if self.response is not None and hasattr(self.response, "close"):
                self.response.close()
        except BaseException as exc:
            # Background cleanup has no caller. Never log transport error messages.
            self.context.emit("cleanup_failed", error=exc, status="failed")
        finally:
            self.lease.release()
            self._queue.put(None)

    def release(self):
        if not self.abandoned:
            self.lease.release()
            self._queue.put(None)
