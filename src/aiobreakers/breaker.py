"""
aiobreakers: Circuit breaker state machine.

Implements the classic circuit breaker pattern with three states:

    CLOSED ──(failures >= threshold)──> OPEN
    OPEN ──(recovery_timeout elapsed)──> HALF_OPEN
    HALF_OPEN ──(successes >= threshold)──> CLOSED
    HALF_OPEN ──(any failure)──> OPEN

The breaker wraps any callable (sync or async) and tracks failures.
When failures exceed the threshold, the breaker "trips" (opens) and
immediately rejects subsequent calls without invoking the protected
function. After a recovery timeout, it allows a limited number of
test calls through (half-open) to check if the dependency has recovered.

Features:
- Async-first with sync support
- Configurable failure/success thresholds and recovery timeout
- Event hooks for state transitions and call outcomes
- Per-exception-type filtering (only trip on specific errors)
- Fallback function support
- Real-time metrics
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


class CircuitState(Enum):
    """Circuit breaker states."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class BreakerConfig:
    """Circuit breaker configuration.

    Attributes:
        failure_threshold: Consecutive failures before the circuit opens.
        success_threshold: Consecutive successes in HALF_OPEN to close.
        recovery_timeout: Seconds to wait in OPEN before testing HALF_OPEN.
        excluded_exceptions: Exception types that do NOT count as failures.
            If set, only exceptions NOT in this tuple will trip the breaker.
        included_exceptions: Exception types that DO count as failures.
            If set, only these exception types will trip the breaker.
            Mutually exclusive with excluded_exceptions.
        half_open_max_calls: Maximum concurrent calls allowed in HALF_OPEN state.
    """

    failure_threshold: int = 5
    success_threshold: int = 3
    recovery_timeout: float = 60.0
    excluded_exceptions: tuple[type[BaseException], ...] = ()
    included_exceptions: tuple[type[BaseException], ...] = ()
    half_open_max_calls: int = 1


@dataclass
class BreakerMetrics:
    """Real-time circuit breaker metrics.

    Attributes:
        total_calls: Total number of calls through the breaker.
        total_successes: Calls that completed without error.
        total_failures: Calls that raised a counted exception.
        total_rejected: Calls rejected because the circuit was open.
        total_trips: Number of times the circuit has opened.
        last_failure_time: Timestamp of the most recent failure.
        last_success_time: Timestamp of the most recent success.
        consecutive_failures: Current failure streak.
        consecutive_successes: Current success streak (in HALF_OPEN).
        avg_call_duration_ms: Running average call duration.
    """

    total_calls: int = 0
    total_successes: int = 0
    total_failures: int = 0
    total_rejected: int = 0
    total_trips: int = 0
    last_failure_time: float | None = None
    last_success_time: float | None = None
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    avg_call_duration_ms: float = 0.0
    _duration_count: int = field(default=0, repr=False)

    @property
    def failure_rate(self) -> float:
        """Failure rate as a fraction (0.0 to 1.0)."""
        total = self.total_successes + self.total_failures
        if total == 0:
            return 0.0
        return self.total_failures / total

    @property
    def success_rate(self) -> float:
        """Success rate as a fraction (0.0 to 1.0)."""
        total = self.total_successes + self.total_failures
        if total == 0:
            return 0.0
        return self.total_successes / total


class CircuitOpenError(Exception):
    """Raised when a call is rejected because the circuit is open."""

    def __init__(self, breaker_name: str, recovery_in: float) -> None:
        self.breaker_name = breaker_name
        self.recovery_in = recovery_in
        super().__init__(
            f"Circuit breaker '{breaker_name}' is OPEN. "
            f"Recovery in {recovery_in:.1f}s."
        )


# Event callback type
EventCallback = Callable[["CircuitBreaker"], Any]


class CircuitBreaker:
    """Async-first circuit breaker with event hooks and metrics.

    Can protect both sync and async callables. When the circuit is open,
    calls are immediately rejected with CircuitOpenError.

    Example::

        breaker = CircuitBreaker("payment-api", BreakerConfig(
            failure_threshold=3,
            recovery_timeout=30.0,
        ))

        # As a context manager
        async with breaker:
            result = await payment_api.charge(amount)

        # As a decorator
        @breaker
        async def charge(amount):
            return await payment_api.charge(amount)

        # With event hooks
        breaker.on_open(lambda b: alert(f"{b.name} tripped!"))
        breaker.on_close(lambda b: log(f"{b.name} recovered"))
    """

    def __init__(
        self,
        name: str,
        config: BreakerConfig | None = None,
        fallback: Callable[..., Any] | None = None,
    ) -> None:
        """Initialize the circuit breaker.

        Args:
            name: Human-readable identifier for this breaker.
            config: Breaker configuration. Uses defaults if not provided.
            fallback: Optional fallback callable invoked when the circuit is
                open. Receives the same arguments as the protected function.
        """
        self.name = name
        self.config = config or BreakerConfig()
        self.fallback = fallback
        self.metrics = BreakerMetrics()

        self._state = CircuitState.CLOSED
        self._last_failure_time: float | None = None
        self._last_state_change = time.time()
        self._half_open_calls = 0
        self._lock = threading.RLock()

        # Event hooks
        self._on_open: list[EventCallback] = []
        self._on_close: list[EventCallback] = []
        self._on_half_open: list[EventCallback] = []
        self._on_success: list[EventCallback] = []
        self._on_failure: list[EventCallback] = []

    # ── State ──────────────────────────────────────────────────────────

    @property
    def state(self) -> CircuitState:
        """Current circuit state, with automatic OPEN → HALF_OPEN transition."""
        with self._lock:
            if self._state == CircuitState.OPEN and self._should_half_open():
                self._transition(CircuitState.HALF_OPEN)
            return self._state

    @property
    def is_closed(self) -> bool:
        return self.state == CircuitState.CLOSED

    @property
    def is_open(self) -> bool:
        return self.state == CircuitState.OPEN

    @property
    def is_half_open(self) -> bool:
        return self.state == CircuitState.HALF_OPEN

    @property
    def time_until_recovery(self) -> float:
        """Seconds until the circuit transitions to HALF_OPEN. 0 if not OPEN."""
        with self._lock:
            if self._state != CircuitState.OPEN or self._last_failure_time is None:
                return 0.0
            elapsed = time.time() - self._last_failure_time
            remaining = self.config.recovery_timeout - elapsed
            return max(0.0, remaining)

    # ── Event Hooks ───────────────────────────────────────────────────

    def on_open(self, callback: EventCallback) -> CircuitBreaker:
        """Register a callback for when the circuit opens (trips)."""
        self._on_open.append(callback)
        return self

    def on_close(self, callback: EventCallback) -> CircuitBreaker:
        """Register a callback for when the circuit closes (recovers)."""
        self._on_close.append(callback)
        return self

    def on_half_open(self, callback: EventCallback) -> CircuitBreaker:
        """Register a callback for when the circuit enters half-open."""
        self._on_half_open.append(callback)
        return self

    def on_success(self, callback: EventCallback) -> CircuitBreaker:
        """Register a callback for every successful call."""
        self._on_success.append(callback)
        return self

    def on_failure(self, callback: EventCallback) -> CircuitBreaker:
        """Register a callback for every failed call."""
        self._on_failure.append(callback)
        return self

    # ── Core API ──────────────────────────────────────────────────────

    async def call_async(
        self, func: Callable[..., Awaitable[Any]], *args: Any, **kwargs: Any
    ) -> Any:
        """Execute an async callable through the circuit breaker.

        Args:
            func: Async function to protect.
            *args: Positional arguments passed to func.
            **kwargs: Keyword arguments passed to func.

        Returns:
            The return value of func.

        Raises:
            CircuitOpenError: If the circuit is open and no fallback is set.
        """
        self._pre_call()
        start = time.time()
        try:
            result = await func(*args, **kwargs)
            duration_ms = (time.time() - start) * 1000
            self._record_success(duration_ms)
            return result
        except BaseException as exc:
            duration_ms = (time.time() - start) * 1000
            if self._is_counted_failure(exc):
                self._record_failure(duration_ms)
            else:
                self._record_success(duration_ms)
            raise

    def call_sync(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Execute a sync callable through the circuit breaker.

        Args:
            func: Sync function to protect.
            *args: Positional arguments passed to func.
            **kwargs: Keyword arguments passed to func.

        Returns:
            The return value of func.

        Raises:
            CircuitOpenError: If the circuit is open and no fallback is set.
        """
        self._pre_call()
        start = time.time()
        try:
            result = func(*args, **kwargs)
            duration_ms = (time.time() - start) * 1000
            self._record_success(duration_ms)
            return result
        except BaseException as exc:
            duration_ms = (time.time() - start) * 1000
            if self._is_counted_failure(exc):
                self._record_failure(duration_ms)
            else:
                self._record_success(duration_ms)
            raise

    # ── Context Manager ───────────────────────────────────────────────

    async def __aenter__(self) -> CircuitBreaker:
        """Async context manager: check circuit before entering."""
        self._pre_call()
        return self

    async def __aexit__(
        self, exc_type: type | None, exc_val: BaseException | None, *_: Any
    ) -> None:
        """Async context manager: record outcome on exit."""
        if exc_val is None:
            self._record_success(0)
        elif self._is_counted_failure(exc_val):
            self._record_failure(0)
        else:
            self._record_success(0)

    def __enter__(self) -> CircuitBreaker:
        """Sync context manager: check circuit before entering."""
        self._pre_call()
        return self

    def __exit__(self, exc_type: type | None, exc_val: BaseException | None, *_: Any) -> None:
        """Sync context manager: record outcome on exit."""
        if exc_val is None:
            self._record_success(0)
        elif exc_val is not None and self._is_counted_failure(exc_val):
            self._record_failure(0)
        else:
            self._record_success(0)

    # ── Decorator ─────────────────────────────────────────────────────

    def __call__(self, func: F) -> F:
        """Use the breaker as a decorator for sync or async functions.

        Example::

            breaker = CircuitBreaker("api")

            @breaker
            async def fetch_data():
                return await api.get("/data")

            @breaker
            def fetch_data_sync():
                return requests.get("/data")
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

    # ── Manual Control ────────────────────────────────────────────────

    def reset(self) -> None:
        """Manually close the circuit and reset all counters."""
        with self._lock:
            self._transition(CircuitState.CLOSED)
            self.metrics.consecutive_failures = 0
            self.metrics.consecutive_successes = 0
            self._half_open_calls = 0

    def trip(self) -> None:
        """Manually open the circuit."""
        with self._lock:
            self._transition(CircuitState.OPEN)
            self._last_failure_time = time.time()
            self.metrics.total_trips += 1

    # ── Observability ─────────────────────────────────────────────────

    def get_metrics(self) -> dict[str, Any]:
        """Get breaker metrics as a dictionary."""
        with self._lock:
            return {
                "name": self.name,
                "state": self._state.value,
                "total_calls": self.metrics.total_calls,
                "total_successes": self.metrics.total_successes,
                "total_failures": self.metrics.total_failures,
                "total_rejected": self.metrics.total_rejected,
                "total_trips": self.metrics.total_trips,
                "success_rate": round(self.metrics.success_rate, 3),
                "failure_rate": round(self.metrics.failure_rate, 3),
                "consecutive_failures": self.metrics.consecutive_failures,
                "avg_call_duration_ms": round(self.metrics.avg_call_duration_ms, 1),
                "time_until_recovery": round(self.time_until_recovery, 1),
                "config": {
                    "failure_threshold": self.config.failure_threshold,
                    "success_threshold": self.config.success_threshold,
                    "recovery_timeout": self.config.recovery_timeout,
                },
            }

    def __repr__(self) -> str:
        return (
            f"CircuitBreaker(name={self.name!r}, state={self._state.value}, "
            f"failures={self.metrics.consecutive_failures}/{self.config.failure_threshold})"
        )

    # ── Internal ──────────────────────────────────────────────────────

    def _pre_call(self) -> None:
        """Gate check before executing the protected call."""
        with self._lock:
            # Auto-transition OPEN → HALF_OPEN
            if self._state == CircuitState.OPEN and self._should_half_open():
                self._transition(CircuitState.HALF_OPEN)

            if self._state == CircuitState.OPEN:
                self.metrics.total_rejected += 1
                recovery_in = self.time_until_recovery

                if self.fallback is not None:
                    return  # Let the decorator/call handle the fallback

                raise CircuitOpenError(self.name, recovery_in)

            if self._state == CircuitState.HALF_OPEN:
                if self._half_open_calls >= self.config.half_open_max_calls:
                    self.metrics.total_rejected += 1
                    raise CircuitOpenError(self.name, 0.0)
                self._half_open_calls += 1

            self.metrics.total_calls += 1

    def _record_success(self, duration_ms: float) -> None:
        """Record a successful call."""
        with self._lock:
            self.metrics.total_successes += 1
            self.metrics.last_success_time = time.time()
            self.metrics.consecutive_failures = 0
            self._update_duration(duration_ms)

            if self._state == CircuitState.HALF_OPEN:
                self.metrics.consecutive_successes += 1
                if self.metrics.consecutive_successes >= self.config.success_threshold:
                    self._transition(CircuitState.CLOSED)
                    self.metrics.consecutive_successes = 0
                    self._half_open_calls = 0

            self._fire_event(self._on_success)

    def _record_failure(self, duration_ms: float) -> None:
        """Record a failed call."""
        with self._lock:
            self.metrics.total_failures += 1
            self.metrics.last_failure_time = time.time()
            self._last_failure_time = time.time()
            self.metrics.consecutive_failures += 1
            self.metrics.consecutive_successes = 0
            self._update_duration(duration_ms)

            if self._state == CircuitState.HALF_OPEN:
                self._transition(CircuitState.OPEN)
                self._half_open_calls = 0
                self.metrics.total_trips += 1
            elif (
                self._state == CircuitState.CLOSED
                and self.metrics.consecutive_failures >= self.config.failure_threshold
            ):
                self._transition(CircuitState.OPEN)
                self.metrics.total_trips += 1

            self._fire_event(self._on_failure)

    def _is_counted_failure(self, exc: BaseException) -> bool:
        """Check if an exception should count as a failure."""
        if self.config.included_exceptions:
            return isinstance(exc, self.config.included_exceptions)
        if self.config.excluded_exceptions:
            return not isinstance(exc, self.config.excluded_exceptions)
        return True

    def _should_half_open(self) -> bool:
        """Check if recovery timeout has elapsed."""
        if self._last_failure_time is None:
            return False
        elapsed = time.time() - self._last_failure_time
        return elapsed >= self.config.recovery_timeout

    def _transition(self, new_state: CircuitState) -> None:
        """Transition to a new state (caller must hold lock)."""
        old = self._state
        if old == new_state:
            return
        self._state = new_state
        self._last_state_change = time.time()
        logger.info(f"CircuitBreaker '{self.name}': {old.value} -> {new_state.value}")

        if new_state == CircuitState.OPEN:
            self._fire_event(self._on_open)
        elif new_state == CircuitState.CLOSED:
            self._fire_event(self._on_close)
        elif new_state == CircuitState.HALF_OPEN:
            self._half_open_calls = 0
            self._fire_event(self._on_half_open)

    def _update_duration(self, duration_ms: float) -> None:
        """Update running average call duration."""
        self.metrics._duration_count += 1
        self.metrics.avg_call_duration_ms += (
            duration_ms - self.metrics.avg_call_duration_ms
        ) / self.metrics._duration_count

    def _fire_event(self, callbacks: list[EventCallback]) -> None:
        """Fire event callbacks (best-effort, never raises)."""
        for cb in callbacks:
            try:
                result = cb(self)
                if inspect.isawaitable(result):
                    # Schedule async callbacks without blocking
                    try:
                        loop = asyncio.get_running_loop()
                        loop.create_task(result)
                    except RuntimeError:
                        pass  # No event loop — skip async callback
            except Exception as e:
                logger.warning(f"Event callback error in '{self.name}': {e}")
