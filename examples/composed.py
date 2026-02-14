"""Composing retry + circuit breaker for full resilience."""

import asyncio

from aiobreakers import (
    BackoffStrategy,
    BreakerConfig,
    CircuitBreaker,
    CircuitOpenError,
    RetryConfig,
    RetryExhaustedError,
    RetryPolicy,
)


async def main() -> None:
    # Circuit breaker: trips after 3 failures, recovers after 10s
    breaker = CircuitBreaker(
        "external-api",
        BreakerConfig(failure_threshold=3, recovery_timeout=10.0),
    )

    # Retry: up to 2 retries with jittered backoff
    # Only retry on ConnectionError (not CircuitOpenError)
    retry = RetryPolicy(
        "external-api-retry",
        RetryConfig(
            max_retries=2,
            base_delay=0.5,
            strategy=BackoffStrategy.FULL_JITTER,
            retryable_exceptions=(ConnectionError, TimeoutError),
        ),
    )

    # Hook into events
    breaker.on_open(lambda b: print(f"  [BREAKER] {b.name} OPENED — failing fast"))
    retry.on_retry(
        lambda attempt, err, delay: print(
            f"  [RETRY]   attempt {attempt}, waiting {delay:.2f}s: {err}"
        )
    )

    # Stack decorators: retry wraps breaker wraps function
    @retry
    @breaker
    async def call_api(endpoint: str) -> str:
        return await simulated_api(endpoint)

    # Run several calls
    for i in range(8):
        try:
            result = await call_api(f"/resource/{i}")
            print(f"  Request {i}: {result}")
        except CircuitOpenError:
            print(f"  Request {i}: Circuit open — fast fail")
        except RetryExhaustedError:
            print(f"  Request {i}: All retries exhausted")
        except ConnectionError as e:
            print(f"  Request {i}: Failed — {e}")

    # Print final state
    print(f"\n  Breaker: {breaker}")
    print(f"  Breaker metrics: {breaker.get_metrics()}")
    print(f"  Retry metrics:   {retry.get_metrics()}")


_counter = 0


async def simulated_api(endpoint: str) -> str:
    """Simulates an API: fails for first 4 calls, then succeeds."""
    global _counter
    _counter += 1
    if _counter <= 4:
        raise ConnectionError(f"refused (call #{_counter})")
    return f"200 OK: {endpoint}"


if __name__ == "__main__":
    asyncio.run(main())
