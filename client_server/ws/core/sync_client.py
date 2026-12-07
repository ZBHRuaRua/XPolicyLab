"""Background asyncio event-loop runner for synchronous WebSocket clients.

Running the asyncio loop on a dedicated daemon thread ensures WebSocket
keepalive pings are answered while the caller thread performs blocking work
(simulation stepping, GPU policy training, video encoding).
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


class SyncWsLoopRunner:
    """Runs async coroutines on a dedicated background asyncio thread."""

    def __init__(self, *, thread_name: str = "ws-sync-client") -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever,
            name=thread_name,
            daemon=True,
        )
        self._thread.start()

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        return self._loop

    @property
    def is_running(self) -> bool:
        return not self._loop.is_closed() and self._thread.is_alive()

    def run(self, coro: Coroutine[Any, Any, T]) -> T:
        """Schedule ``coro`` on the background loop and block until completion."""
        if not self.is_running:
            coro.close()
            raise RuntimeError("websocket client event loop is not running")
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def shutdown(self, *, timeout_s: float = 5.0) -> None:
        """Cancel lingering background tasks, stop the loop, and join its thread."""
        if self._loop.is_closed():
            return
        if self._thread.is_alive():
            async def _drain() -> None:
                tasks = [
                    t
                    for t in asyncio.all_tasks()
                    if t is not asyncio.current_task()
                ]
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)

            try:
                asyncio.run_coroutine_threadsafe(_drain(), self._loop).result(
                    timeout=timeout_s
                )
            except Exception:
                pass
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=timeout_s)
        if not self._thread.is_alive():
            self._loop.close()
