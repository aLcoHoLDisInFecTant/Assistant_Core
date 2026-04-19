from __future__ import annotations

import asyncio
import inspect
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from loguru import logger

from .events import BaseEvent


class TypedEventEmitter:
    def __init__(self, max_workers: int = 8):
        self._listeners: dict[str, list[Callable[[Any], Any]]] = {}
        self._sync_pool = ThreadPoolExecutor(max_workers=max_workers)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        self._running = False

    def on(self, event_key: str):
        def decorator(func: Callable[[Any], Any]):
            self._listeners.setdefault(event_key, []).append(func)
            return func

        return decorator

    def emit(self, event: BaseEvent) -> None:
        listeners = list(self._listeners.get(event.type, []))
        if not listeners:
            return

        for func in listeners:
            if inspect.iscoroutinefunction(func):
                loop = self._loop
                if loop is None:
                    logger.warning(f"Async listener ignored because emitter not started: {func.__name__}")
                    continue
                asyncio.run_coroutine_threadsafe(func(event), loop)
            else:
                self._sync_pool.submit(self._safe_call, func, event)

    def _safe_call(self, func: Callable, event: BaseEvent) -> None:
        try:
            func(event)
        except Exception:
            logger.exception(f"Listener failed: {func.__name__}")

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._loop_thread = threading.Thread(target=self._run_loop, daemon=True, name="EmitterAsyncLoop")
        self._loop_thread.start()
        logger.info("TypedEventEmitter started")

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_forever()
        finally:
            try:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass
            loop.close()

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        try:
            self._sync_pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            logger.exception("Failed to shutdown sync pool")
        loop = self._loop
        if loop is not None:
            loop.call_soon_threadsafe(loop.stop)
        if self._loop_thread is not None:
            self._loop_thread.join(timeout=2.0)
        self._loop = None
        logger.info("TypedEventEmitter stopped")


emitter = TypedEventEmitter()

