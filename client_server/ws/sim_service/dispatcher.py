"""Main-thread job dispatcher for GPU/Vulkan/Isaac Sim thread-affine engines.

Isaac Sim, Kit, PhysX, and OVRTX require all simulation calls to run on the
Python main thread that initialized the graphics/physics context. Running the
WebSocket asyncio event loop on a background thread while marshaling stateful
sim calls onto the main thread via :class:`MainThreadDispatcher` guarantees:
1. Simulation code ALWAYS runs on the main thread (never ``asyncio.to_thread``).
2. WebSocket keepalive ping/pong, HTTP ``/healthz`` / ``/readyz``, and
   duplicate-request handling stay responsive even during multi-second steps
   or scene builds.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import queue
import threading
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")

_STOP_SENTINEL = object()


class MainThreadDispatcher:
    """Thread-safe FIFO work queue executed on a designated owner thread."""

    def __init__(self) -> None:
        self._queue: queue.Queue[Any] = queue.Queue()
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._stopped = False
        self._owner_thread_id: int | None = None

    @property
    def owner_thread_id(self) -> int | None:
        return self._owner_thread_id

    @property
    def is_stopped(self) -> bool:
        return self._stopped

    def is_owner_thread(self) -> bool:
        return (
            self._owner_thread_id is not None
            and threading.get_ident() == self._owner_thread_id
        )

    def assert_owner_thread(self) -> None:
        if self._owner_thread_id is not None and not self.is_owner_thread():
            raise RuntimeError(
                f"expected simulator owner thread {self._owner_thread_id}, "
                f"got {threading.get_ident()}"
            )

    def submit(
        self, fn: Callable[..., T], *args: Any, **kwargs: Any
    ) -> concurrent.futures.Future[T]:
        """Submit ``fn(*args, **kwargs)`` to execute on the owner thread."""
        fut: concurrent.futures.Future[T] = concurrent.futures.Future()
        with self._lock:
            if self._stopped:
                fut.set_exception(RuntimeError("main-thread dispatcher is stopped"))
                return fut
            self._queue.put((fn, args, kwargs, fut))
        return fut

    async def run_async(
        self, fn: Callable[..., T], *args: Any, **kwargs: Any
    ) -> T:
        """Async wrapper awaiting execution of ``fn`` on the owner thread."""
        fut = self.submit(fn, *args, **kwargs)
        return await asyncio.wrap_future(fut)

    def run_once(self, timeout_s: float = 0.1) -> bool:
        """Process at most one queued item. Returns False on stop sentinel."""
        if self._owner_thread_id is None:
            self._owner_thread_id = threading.get_ident()
        try:
            item = self._queue.get(timeout=timeout_s)
        except queue.Empty:
            return not self._stop_event.is_set()
        if item is _STOP_SENTINEL:
            return False
        fn, args, kwargs, fut = item
        if fut.set_running_or_notify_cancel():
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:
                fut.set_exception(exc)
            else:
                fut.set_result(result)
        return True

    def run_forever(self, *, poll_interval_s: float = 0.2) -> None:
        """Block the current (owner/main) thread processing jobs until ``stop()``."""
        self._owner_thread_id = threading.get_ident()
        while not self._stop_event.is_set():
            if not self.run_once(timeout_s=poll_interval_s):
                break
        self._drain_remaining_as_cancelled()

    def stop(self) -> None:
        """Signal the owner thread loop to exit and wake it immediately."""
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            self._stop_event.set()
            self._queue.put(_STOP_SENTINEL)

    def _drain_remaining_as_cancelled(self) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is _STOP_SENTINEL:
                continue
            _fn, _args, _kwargs, fut = item
            if not fut.done():
                fut.set_exception(
                    RuntimeError("main-thread dispatcher stopped before execution")
                )
