"""Retry scheduling for an OCR provider's temporary rate limit."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from utils.logger import get_logger

logger = get_logger(__name__)
RETRY_DELAYS = (5 * 60, 15 * 60, 60 * 60)
RETRY_NOTICE = (
    "Некоторые паспорта не удалось обработать из-за временного ограничения сервиса. "
    "Бот сам попробует снова через 5 минут и сообщит результат."
)
RETRY_FAILED = (
    "Не удалось обработать паспорт при повторной попытке. "
    "Пожалуйста, отправьте его ещё раз позднее."
)


async def retry_image(
    incoming: Any,
    process: Callable[[Any], Awaitable[Any]],
    notify: Callable[[Any | None], Awaitable[None]],
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Retry only rate-limited images, notifying once on completion or failure."""
    for delay in RETRY_DELAYS:
        await sleep(delay)
        try:
            result = await process(incoming)
        except Exception as exc:
            logger.error("Deferred OCR failed", error_type=type(exc).__name__)
            await notify(None)
            return
        if getattr(result, "retryable_rate_limit", False):
            continue
        await notify(result if result.success else None)
        return
    await notify(None)


class RetryQueue:
    """In-memory tasks; images and callbacks are released on completion or shutdown."""

    def __init__(self) -> None:
        self._tasks: set[asyncio.Task] = set()

    def schedule(self, incoming: Any, process: Callable, notify: Callable) -> None:
        task = asyncio.create_task(retry_image(incoming, process, notify))
        self._tasks.add(task)
        task.add_done_callback(self._finished)

    def _finished(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.error("Deferred OCR notification failed", error_type=type(exc).__name__)

    async def close(self) -> None:
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
