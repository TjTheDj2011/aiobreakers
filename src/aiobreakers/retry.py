"""
aiobreakers: Retry policy with exponential backoff and jitter.

Provides configurable retry logic for transient failures:
- Exponential backoff: delay doubles on each retry
- Full jitter: randomized delay to prevent thundering herd
- Per-exception-type filtering (only retry on specific errors)
- Max retries and max delay caps
- Async and sync support
- Composable with CircuitBreaker via decorators

Backoff strategies:
    exponential:  delay = min(base * 2^attempt, max_delay)
    full_jitter:  delay = random(0, min(base * 2^attempt, max_delay))
    equal_jitter: delay = min(base * 2^attempt, max_delay)/2 + random(0, same/2)
    decorrelated: delay = random(base, previous_delay * 3)
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


class BackoffStrategy(Enum):
    """Backoff delay calculation strategies."""

    EXPONENTIAL = "exponential"
    FULL_JITTER = "full_jitter"
    EQUAL_JITTER = "equal_jitter"
    DECORRELATED = "decorrelated"


@dataclass
class RetryConfig:
    """Retry policy configuration.

    Attributes:
        max_retries: Maximum number of retry attempts. 0 = no retries.
        base_delay: Base delay in seconds for backoff calculation.
        max_delay: Maximum delay cap in seconds.
        strategy: Backoff strategy for calculating delays.
        retryable_exceptions: Exception types to retry on. If empty, retries all.
        non_retryable_exceptions: Exception types to never retry. Takes precedence
            over retryable_exceptions.
    """

    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0
    strategy: BackoffStrategy = BackoffStrategy.FULL_JITTER
    retryable_exceptions: tuple[type[BaseException], ...] = ()
    non_retryable_exceptions: tuple[type[BaseException], ...] = ()


class RetryExhaustedError(Exception):
    """Raised when all retry attempts have been exhausted."""

    def __init__(self, attempts: int, last_exception: BaseException) -> None:
        self.attempts = attempts
        self.last_exception = last_exception
        super().__init__(
            f"Retry exhausted after {attempts} attempts. "
            f"Last error: {last_exception}"
        )


# Callback types
RetryCallback = Callable[[int, BaseException, float], Any]  # (attempt, error, delay)


class RetryPolicy:
    """Configurable retry policy with backoff and jitter.

    Wraps sync or async callables and retries them on failure with
    configurable backoff strategies.

    Example::

        retry = RetryPolicy("api-call", RetryConfig(
            max_retries=3,
            base_delay=1.0,
            strategy=BackoffStrategy.FULL_JITTER,
        ))

        # As a decorator
        @retry
        async def fetch_data():
            return await api.get("/data")

        # Programmatic call
        result = await retry.call_async(api.get, "/data")

        # With retry hooks
        retry.on_retry(lambda attempt, err, delay:
            log(f"Retry {attempt}: {err}, waiting {delay:.1f}s"))
    """

    def __init__(
        self,
        name: str = "retry",
        config: RetryConfig | None = None,
    ) -> None:
        self.name = name
        self.config = config or RetryConfig()
        self._on_retry: list[RetryCallback] = []
        self._prev_delay = self.config.base_delay  # For decorrelated strategy
        self._total_retries = 0
        self._total_exhausted = 0

    # ── Event Hooks ───────────────────────────────────────────────────

    def on_retry(self, callback: RetryCallback) -> RetryPolicy:
        """Register a callback invoked before each retry.

        Callback receives (attempt_number, exception, delay_seconds).
        """
        self._on_retry.append(callback)
        return self

    # ── Core API ──────────────────────────────────────────────────────

    async def call_async(
        self, func: Callable[..., Awaitable[Any]], *args: Any, **kwargs: Any
    ) -> Any:
        """Execute an async callable with retry logic.

        Args:
            func: Async function to call.
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            The return value of func on success.

        Raises:
            RetryExhaustedError: If all retries fail.
        """
        # No retries configured — just call directly
        if self.config.max_retries <= 0:
            return await func(*args, **kwargs)

        last_exc: BaseException | None = None

        for attempt in range(self.config.max_retries + 1):
            try:
                return await func(*args, **kwargs)
            except BaseException as exc:
                last_exc = exc

                if not self._should_retry(exc):
                    raise

                if attempt >= self.config.max_retries:
                    self._total_exhausted += 1
                    raise RetryExhaustedError(attempt + 1, exc) from exc

                delay = self._calculate_delay(attempt)
                self._total_retries += 1

                logger.debug(
                    f"[{self.name}] Attempt {attempt + 1} failed: {exc}. "
                    f"Retrying in {delay:.2f}s..."
                )

                self._fire_retry(attempt + 1, exc, delay)
                await asyncio.sleep(delay)

        # Should not reach here, but satisfy type checker
        assert last_exc is not None
        raise RetryExhaustedError(self.config.max_retries + 1, last_exc)

    def call_sync(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Execute a sync callable with retry logic.

        Args:
            func: Sync function to call.
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            The return value of func on success.

        Raises:
            RetryExhaustedError: If all retries fail.
        """
        # No retries configured — just call directly
        if self.config.max_retries <= 0:
            return func(*args, **kwargs)

        last_exc: BaseException | None = None

        for attempt in range(self.config.max_retries + 1):
            try:
                return func(*args, **kwargs)
            except BaseException as exc:
                last_exc = exc

                if not self._should_retry(exc):
                    raise

                if attempt >= self.config.max_retries:
                    self._total_exhausted += 1
                    raise RetryExhaustedError(attempt + 1, exc) from exc

                delay = self._calculate_delay(attempt)
                self._total_retries += 1

                logger.debug(
                    f"[{self.name}] Attempt {attempt + 1} failed: {exc}. "
                    f"Retrying in {delay:.2f}s..."
                )

                self._fire_retry(attempt + 1, exc, delay)
                time.sleep(delay)

        assert last_exc is not None
        raise RetryExhaustedError(self.config.max_retries + 1, last_exc)

    # ── Decorator ─────────────────────────────────────────────────────

    def __call__(self, func: F) -> F:
        """Use as a decorator for sync or async functions.

        Example::

            retry = RetryPolicy("api", RetryConfig(max_retries=3))

            @retry
            async def fetch():
                return await api.get("/data")
        """
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                return await self.call_async(func, *args, **kwargs)

            return async_wrapper  # type: ignore[return-value]
        else:

            @functools.wraps(func)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                return self.call_sync(func, *args, **kwargs)

            return sync_wrapper  # type: ignore[return-value]

    # ── Observability ─────────────────────────────────────────────────

    def get_metrics(self) -> dict[str, Any]:
        """Get retry policy metrics."""
        return {
            "name": self.name,
            "total_retries": self._total_retries,
            "total_exhausted": self._total_exhausted,
            "config": {
                "max_retries": self.config.max_retries,
                "base_delay": self.config.base_delay,
                "max_delay": self.config.max_delay,
                "strategy": self.config.strategy.value,
            },
        }

    # ── Internal ──────────────────────────────────────────────────────

    def _should_retry(self, exc: BaseException) -> bool:
        """Check if an exception is retryable."""
        if self.config.non_retryable_exceptions and isinstance(
            exc, self.config.non_retryable_exceptions
        ):
            return False

        if self.config.retryable_exceptions:
            return isinstance(exc, self.config.retryable_exceptions)

        return True

    def _calculate_delay(self, attempt: int) -> float:
        """Calculate the delay for the given attempt number."""
        base = self.config.base_delay
        max_d = self.config.max_delay
        strategy = self.config.strategy

        if strategy == BackoffStrategy.EXPONENTIAL:
            return min(base * (2**attempt), max_d)

        elif strategy == BackoffStrategy.FULL_JITTER:
            ceiling = min(base * (2**attempt), max_d)
            return random.uniform(0, ceiling)

        elif strategy == BackoffStrategy.EQUAL_JITTER:
            ceiling = min(base * (2**attempt), max_d)
            half = ceiling / 2
            return half + random.uniform(0, half)

        elif strategy == BackoffStrategy.DECORRELATED:
            delay = random.uniform(base, self._prev_delay * 3)
            delay = min(delay, max_d)
            self._prev_delay = delay
            return delay

        return min(base * (2**attempt), max_d)  # Default: exponential

    def _fire_retry(self, attempt: int, exc: BaseException, delay: float) -> None:
        """Fire on_retry callbacks."""
        for cb in self._on_retry:
            try:
                result = cb(attempt, exc, delay)
                if inspect.isawaitable(result):
                    try:
                        loop = asyncio.get_running_loop()
                        loop.create_task(result)
                    except RuntimeError:
                        pass
            except Exception as e:
                logger.warning(f"Retry callback error in '{self.name}': {e}")
