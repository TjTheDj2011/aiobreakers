"""
aiobreakers: Async-first circuit breakers and retry policies for Python.

Composable resilience patterns with decorators, event hooks, and real-time metrics.
Zero runtime dependencies — stdlib only.

Quick start::

    from aiobreakers import CircuitBreaker, RetryPolicy, RetryConfig

    breaker = CircuitBreaker("api")

    @breaker
    async def call_api():
        return await httpx.get("https://api.example.com/data")

    retry = RetryPolicy("api-retry", RetryConfig(max_retries=3))

    @retry
    @breaker
    async def resilient_call():
        return await httpx.get("https://api.example.com/data")
"""

from aiobreakers.breaker import (
    BreakerConfig,
    BreakerMetrics,
    CircuitBreaker,
    CircuitOpenError,
    CircuitState,
)
from aiobreakers.retry import (
    BackoffStrategy,
    RetryConfig,
    RetryExhaustedError,
    RetryPolicy,
)

__version__ = "0.1.0"

__all__ = [
    # Circuit breaker
    "CircuitBreaker",
    "CircuitState",
    "BreakerConfig",
    "BreakerMetrics",
    "CircuitOpenError",
    # Retry
    "RetryPolicy",
    "RetryConfig",
    "BackoffStrategy",
    "RetryExhaustedError",
    # Version
    "__version__",
]
