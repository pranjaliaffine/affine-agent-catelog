"""Small dependency-free async retry helper with exponential backoff + jitter."""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass
from typing import Awaitable, Callable, Iterable, TypeVar

T = TypeVar("T")


@dataclass(slots=True)
class RetryPolicy:
    max_attempts: int = 1
    base_delay: float = 0.5
    max_delay: float = 10.0
    jitter: float = 0.1
    retry_on: tuple[type[BaseException], ...] = (Exception,)

    def delay_for(self, attempt: int) -> float:
        raw = min(self.base_delay * (2 ** (attempt - 1)), self.max_delay)
        return raw + random.uniform(0, self.jitter)


async def retry_async(
    func: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    on_retry: Callable[[int, BaseException], None] | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Invoke ``func`` until success or attempts are exhausted.

    Re-raises the final exception. ``on_retry`` is called before each backoff
    sleep with the just-failed attempt number and the exception.
    """
    last: BaseException | None = None
    for attempt in range(1, max(1, policy.max_attempts) + 1):
        try:
            return await func()
        except policy.retry_on as exc:  # type: ignore[misc]
            last = exc
            if attempt >= policy.max_attempts:
                break
            if on_retry is not None:
                on_retry(attempt, exc)
            await sleep(policy.delay_for(attempt))
    assert last is not None
    raise last


def as_exc_tuple(excs: Iterable[type[BaseException]]) -> tuple[type[BaseException], ...]:
    return tuple(excs)


__all__ = ["RetryPolicy", "retry_async", "as_exc_tuple"]
